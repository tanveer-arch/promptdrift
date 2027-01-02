"""JUnit XML report generation for CI test dashboards."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from promptdrift.impact import ImpactRadiusReport
from promptdrift.models import RegressionReport

_MAX_TEXT_LENGTH = 10_000


def _xml_safe_text(value: object) -> str:
    """Remove characters forbidden by XML 1.0 and limit diagnostic size."""
    text = str(value)

    valid_characters = []
    for character in text:
        codepoint = ord(character)

        if (
            codepoint in (0x09, 0x0A, 0x0D)
            or 0x20 <= codepoint <= 0xD7FF
            or 0xE000 <= codepoint <= 0xFFFD
            or 0x10000 <= codepoint <= 0x10FFFF
        ):
            valid_characters.append(character)

    safe_text = "".join(valid_characters)

    if len(safe_text) > _MAX_TEXT_LENGTH:
        safe_text = safe_text[:_MAX_TEXT_LENGTH] + " ... [truncated]"

    return safe_text


def _format_seconds(milliseconds: float) -> str:
    """Convert milliseconds into JUnit's seconds representation."""
    return f"{milliseconds / 1000:.3f}"


def write_junit_xml(
    report: RegressionReport,
    path: Path,
    impact: ImpactRadiusReport | None = None,
    missing_tests_policy: str | None = None,
) -> None:
    """Write a JUnit XML report from a PromptDrift regression report."""
    counts = report.counts
    raw_policy = missing_tests_policy or getattr(impact, "missing_tests_policy", None)
    effective_policy = raw_policy if raw_policy in ("warn", "fail") else None
    impact_scenarios = getattr(impact, "scenarios", []) if impact is not None else []
    missing_scenarios = [
        scenario
        for scenario in impact_scenarios
        if getattr(scenario, "classification", None) == "MISSING"
    ]
    failing_missing = missing_scenarios if effective_policy == "fail" else []

    suite_attributes = {
        "name": "promptdrift",
        "tests": str(len(report.tests) + len(failing_missing)),
        "failures": str(counts["FAIL"] + len(failing_missing)),
        "errors": "0",
        "skipped": "0",
        "time": _format_seconds(report.duration_ms),
        "timestamp": report.generated_at.isoformat(),
    }

    root = ET.Element("testsuites", suite_attributes)
    suite = ET.SubElement(root, "testsuite", suite_attributes)

    if impact is not None:
        properties = ET.SubElement(suite, "properties")

        impact_values = {
            "improved": impact.improved,
            "unchanged": impact.unchanged,
            "changed_but_valid": impact.changed_but_valid,
            "regressed": impact.regressed,
            "missing_scenarios": getattr(impact, "missing_scenarios", 0),
            "impact_radius_percentage": impact.impact_radius_percentage,
            "latency_pct_change": impact.latency_pct_change,
            "cost_pct_change": impact.cost_pct_change,
        }
        if effective_policy is not None:
            impact_values["missing_tests_policy"] = effective_policy
        if missing_scenarios:
            impact_values["missing_scenario_ids"] = ", ".join(
                scenario.scenario_id for scenario in missing_scenarios
            )

        for name, value in impact_values.items():
            ET.SubElement(
                properties,
                "property",
                {"name": name, "value": _xml_safe_text(value)},
            )

    for test in report.tests:
        classname = f"promptdrift.{test.provider}.{test.model}"

        testcase = ET.SubElement(
            suite,
            "testcase",
            {
                "name": _xml_safe_text(test.test_id),
                "classname": _xml_safe_text(classname),
                "time": _format_seconds(test.latency_ms),
            },
        )

        failures = [
            evaluation
            for evaluation in test.evaluations
            if not evaluation.passed and evaluation.severity == "fail"
        ]

        if test.status == "FAIL":
            if failures:
                for evaluation in failures:
                    failure = ET.SubElement(
                        testcase,
                        "failure",
                        {
                            "message": _xml_safe_text(evaluation.reason),
                            "type": _xml_safe_text(evaluation.assertion),
                        },
                    )

                    failure.text = "\n".join(
                        [
                            f"Assertion: {_xml_safe_text(evaluation.assertion)}",
                            f"Reason: {_xml_safe_text(evaluation.reason)}",
                            f"Expected: {_xml_safe_text(evaluation.expected)}",
                            f"Actual: {_xml_safe_text(evaluation.actual)}",
                        ]
                    )
            else:
                failure = ET.SubElement(
                    testcase,
                    "failure",
                    {
                        "message": "Test reported FAIL without a failed evaluation",
                        "type": "AssertionFailure",
                    },
                )
                failure.text = "The test status was FAIL, but no failing evaluation was available."

        warnings = [evaluation for evaluation in test.evaluations if evaluation.severity == "warn"]

        if warnings:
            system_out = ET.SubElement(testcase, "system-out")
            system_out.text = "\n".join(
                _xml_safe_text(evaluation.reason) for evaluation in warnings
            )

    for missing in failing_missing:
        classname = f"promptdrift.{report.provider}.{report.model}"
        reason = missing.details or "Scenario present in baseline was omitted or deleted."
        testcase = ET.SubElement(
            suite,
            "testcase",
            {
                "name": _xml_safe_text(missing.scenario_id),
                "classname": _xml_safe_text(classname),
                "time": "0.000",
            },
        )
        failure = ET.SubElement(
            testcase,
            "failure",
            {
                "message": _xml_safe_text(reason),
                "type": "missing_test",
            },
        )
        failure.text = "\n".join(
            [
                f"Scenario: {_xml_safe_text(missing.scenario_id)}",
                f"Baseline status: {_xml_safe_text(missing.baseline_status or 'unknown')}",
                f"Reason: {_xml_safe_text(reason)}",
                "Policy: missing_tests=fail",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def write_junit_report(
    report: RegressionReport,
    path: Path,
) -> None:
    """Write a JUnit XML report for CI test-result annotations."""
    total_tests = len(report.tests)
    total_failures = report.counts["FAIL"]

    total_time = report.duration_ms / 1000

    root = ET.Element(
        "testsuites",
        {
            "name": "promptdrift",
            "tests": str(total_tests),
            "failures": str(total_failures),
            "time": f"{total_time:.3f}",
        },
    )

    suite = ET.SubElement(
        root,
        "testsuite",
        {
            "name": "promptdrift",
            "tests": str(total_tests),
            "failures": str(total_failures),
        },
    )

    for test in report.tests:
        testcase = ET.SubElement(
            suite,
            "testcase",
            {
                "classname": "promptdrift",
                "name": _xml_safe_text(test.test_id),
                "time": f"{test.latency_ms / 1000:.3f}",
            },
        )

        if test.status == "FAIL":
            failed_assertions = [
                evaluation
                for evaluation in test.evaluations
                if not evaluation.passed and evaluation.severity == "fail"
            ]

            if failed_assertions:
                first_failure = failed_assertions[0]

                failure = ET.SubElement(
                    testcase,
                    "failure",
                    {
                        "message": _xml_safe_text(first_failure.reason),
                    },
                )

                failure.text = (
                    f"assertion: {_xml_safe_text(first_failure.assertion)}, "
                    f"expected: {_xml_safe_text(first_failure.expected)}"
                )
            else:
                failure = ET.SubElement(
                    testcase,
                    "failure",
                    {"message": "Test failed"},
                )
                failure.text = "Test reported FAIL without a failed assertion."

    path.parent.mkdir(parents=True, exist_ok=True)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
