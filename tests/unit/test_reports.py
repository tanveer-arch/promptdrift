"""Tests for JUnit XML report generation."""

from xml.etree import ElementTree as ET

from rich.console import Console

from promptdrift.impact import ImpactRadiusReport, ScenarioImpact
from promptdrift.models import RegressionReport, TestRun
from promptdrift.models.result import EvaluationResult
from promptdrift.reports.junit import write_junit_xml
from promptdrift.reports.terminal import print_report


def render_report(report):
    console = Console(record=True, width=100)
    print_report(report, console)
    return console.export_text()


def make_failure(
    assertion="contains",
    expected="hello",
    actual="goodbye",
    reason="Required text missing",
    severity="fail",
):
    return EvaluationResult(
        passed=False,
        assertion=assertion,
        expected=expected,
        actual=actual,
        reason=reason,
        severity=severity,
    )


def make_report(tests, duration_ms=456):
    return RegressionReport(
        provider="mock",
        model="test-model",
        tests=tests,
        duration_ms=duration_ms,
    )


def make_test_run(
    test_id="test_example",
    status="PASS",
    latency_ms=123,
    evaluations=None,
):
    return TestRun(
        test_id=test_id,
        provider="mock",
        model="test-model",
        input="test input",
        output="test output",
        latency_ms=latency_ms,
        status=status,
        evaluations=evaluations or [],
    )


class TestJUnitReport:
    def test_creates_xml_file_and_parent_directories(self, tmp_path):
        path = tmp_path / "reports" / "ci" / "junit.xml"
        report = make_report([make_test_run()])

        write_junit_xml(report, path)

        assert path.is_file()
        assert path.parent.is_dir()

        root = ET.parse(path).getroot()
        assert root.tag == "testsuites"

    def test_generates_standard_junit_structure(self, tmp_path):
        path = tmp_path / "junit.xml"

        report = make_report(
            [
                make_test_run("test_one"),
                make_test_run("test_two"),
            ]
        )

        write_junit_xml(report, path)

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")

        assert suite is not None
        assert len(suite.findall("testcase")) == 2
        assert suite.attrib["tests"] == "2"
        assert suite.attrib["failures"] == "0"
        assert suite.attrib["errors"] == "0"
        assert suite.attrib["skipped"] == "0"

    def test_reports_execution_time_in_seconds(self, tmp_path):
        path = tmp_path / "junit.xml"

        report = make_report(
            [make_test_run(latency_ms=123)],
            duration_ms=456,
        )

        write_junit_xml(report, path)

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")
        assert suite is not None

        testcase = suite.find("testcase")
        assert testcase is not None

        assert testcase.attrib["time"] == "0.123"
        assert suite.attrib["time"] == "0.456"

    def test_pass_and_warn_are_not_reported_as_failures(self, tmp_path):
        path = tmp_path / "junit.xml"

        warning = EvaluationResult(
            passed=False,
            assertion="contains",
            expected="optional phrase",
            actual="different output",
            reason="Optional phrase was not found",
            severity="warn",
        )

        report = make_report(
            [
                make_test_run("passing_test", status="PASS"),
                make_test_run(
                    "warning_test",
                    status="WARN",
                    evaluations=[warning],
                ),
            ]
        )

        write_junit_xml(report, path)

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")
        assert suite is not None

        passing_case = suite.find("./testcase[@name='passing_test']")
        warning_case = suite.find("./testcase[@name='warning_test']")

        assert passing_case is not None
        assert warning_case is not None

        assert passing_case.find("failure") is None
        assert warning_case.find("failure") is None

        system_out = warning_case.find("system-out")
        assert system_out is not None
        assert "Optional phrase was not found" in system_out.text

        assert suite.attrib["failures"] == "0"

    def test_failure_contains_diagnostic_details(self, tmp_path):
        path = tmp_path / "junit.xml"

        failure = EvaluationResult(
            passed=False,
            assertion="contains",
            expected="hello",
            actual="goodbye",
            reason="Required text missing",
            severity="fail",
        )

        report = make_report(
            [
                make_test_run(
                    "failing_test",
                    status="FAIL",
                    evaluations=[failure],
                )
            ]
        )

        write_junit_xml(report, path)

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")
        assert suite is not None

        testcase = suite.find("testcase")
        assert testcase is not None

        failure_element = testcase.find("failure")
        assert failure_element is not None

        assert failure_element.attrib["message"] == "Required text missing"
        assert failure_element.attrib["type"] == "contains"
        assert "Expected: hello" in failure_element.text
        assert "Actual: goodbye" in failure_element.text
        assert suite.attrib["failures"] == "1"

    def test_multiple_failed_assertions_are_preserved(self, tmp_path):
        path = tmp_path / "junit.xml"

        evaluations = [
            EvaluationResult(
                passed=False,
                assertion="contains",
                expected="hello",
                actual="goodbye",
                reason="Missing greeting",
                severity="fail",
            ),
            EvaluationResult(
                passed=False,
                assertion="equals",
                expected="success",
                actual="error",
                reason="Unexpected result",
                severity="fail",
            ),
        ]

        report = make_report(
            [
                make_test_run(
                    "multiple_failures",
                    status="FAIL",
                    evaluations=evaluations,
                )
            ]
        )

        write_junit_xml(report, path)

        root = ET.parse(path).getroot()
        testcase = root.find("./testsuite/testcase")

        assert testcase is not None

        failures = testcase.findall("failure")
        assert len(failures) == 2

        messages = [failure.attrib["message"] for failure in failures]

        assert "Missing greeting" in messages
        assert "Unexpected result" in messages

    def test_special_characters_and_invalid_xml_characters(self, tmp_path):
        path = tmp_path / "junit.xml"

        test_id = 'case_<tag>&"\x01'
        reason = 'Failure: expected <hello> & received "goodbye"\x01'

        failure = EvaluationResult(
            passed=False,
            assertion="equals",
            expected="<hello>",
            actual="goodbye & more",
            reason=reason,
            severity="fail",
        )

        report = make_report(
            [
                make_test_run(
                    test_id,
                    status="FAIL",
                    evaluations=[failure],
                )
            ]
        )

        write_junit_xml(report, path)

        # Parsing also verifies that the generated XML is well-formed.
        root = ET.parse(path).getroot()
        testcase = root.find("./testsuite/testcase")

        assert testcase is not None
        assert testcase.attrib["name"] == 'case_<tag>&"'

        failure_element = testcase.find("failure")
        assert failure_element is not None
        assert failure_element.attrib["message"] == (
            'Failure: expected <hello> & received "goodbye"'
        )

        assert "\x01" not in path.read_text(encoding="utf-8")

    def test_missing_scenarios_warning_policy_records_properties_without_failure(self, tmp_path):
        path = tmp_path / "junit-warn.xml"
        report = make_report([make_test_run("keep")])
        impact = ImpactRadiusReport(
            total_scenarios=2,
            regressed=0,
            improved=0,
            unchanged=1,
            changed_but_valid=0,
            new_scenarios=0,
            missing_scenarios=1,
            impact_radius_percentage=0.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="keep",
                    classification="UNCHANGED",
                    baseline_status="PASS",
                    current_status="PASS",
                    output_changed=False,
                ),
                ScenarioImpact(
                    scenario_id="deleted_case",
                    classification="MISSING",
                    baseline_status="PASS",
                    current_status="MISSING",
                    output_changed=True,
                    details="Scenario present in baseline was omitted or deleted.",
                ),
            ],
        )

        write_junit_xml(report, path, impact=impact, missing_tests_policy="warn")

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.attrib["tests"] == "1"
        assert suite.attrib["failures"] == "0"
        assert suite.find(".//failure") is None
        props = {
            p.attrib["name"]: p.attrib["value"] for p in suite.findall("./properties/property")
        }
        assert props["missing_scenarios"] == "1"
        assert props["missing_tests_policy"] == "warn"
        assert props["missing_scenario_ids"] == "deleted_case"

    def test_missing_scenarios_fail_policy_emits_failing_testcases(self, tmp_path):
        path = tmp_path / "junit-fail.xml"
        report = make_report([make_test_run("keep")])
        impact = ImpactRadiusReport(
            total_scenarios=2,
            regressed=0,
            improved=0,
            unchanged=1,
            changed_but_valid=0,
            new_scenarios=0,
            missing_scenarios=1,
            impact_radius_percentage=0.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="keep",
                    classification="UNCHANGED",
                    baseline_status="PASS",
                    current_status="PASS",
                    output_changed=False,
                ),
                ScenarioImpact(
                    scenario_id="deleted_case",
                    classification="MISSING",
                    baseline_status="PASS",
                    current_status="MISSING",
                    output_changed=True,
                    details="Scenario present in baseline was omitted or deleted.",
                ),
            ],
        )

        write_junit_xml(report, path, impact=impact, missing_tests_policy="fail")

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")
        assert suite is not None
        assert root.attrib["tests"] == "2"
        assert root.attrib["failures"] == "1"
        assert suite.attrib["tests"] == "2"
        assert suite.attrib["failures"] == "1"
        missing_case = suite.find("./testcase[@name='deleted_case']")
        assert missing_case is not None
        failure = missing_case.find("failure")
        assert failure is not None
        assert failure.attrib["type"] == "missing_test"
        assert "omitted or deleted" in failure.attrib["message"]
        assert "Policy: missing_tests=fail" in failure.text
        props = {
            p.attrib["name"]: p.attrib["value"] for p in suite.findall("./properties/property")
        }
        assert props["missing_scenarios"] == "1"
        assert props["missing_tests_policy"] == "fail"
        assert props["missing_scenario_ids"] == "deleted_case"

    def test_missing_scenarios_unknown_policy_omits_policy_property_without_failure(self, tmp_path):
        path = tmp_path / "junit-unknown.xml"
        report = make_report([make_test_run("keep")])
        impact = ImpactRadiusReport(
            total_scenarios=2,
            regressed=0,
            improved=0,
            unchanged=1,
            changed_but_valid=0,
            new_scenarios=0,
            missing_scenarios=1,
            impact_radius_percentage=0.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="keep",
                    classification="UNCHANGED",
                    baseline_status="PASS",
                    current_status="PASS",
                    output_changed=False,
                ),
                ScenarioImpact(
                    scenario_id="deleted_case",
                    classification="MISSING",
                    baseline_status="PASS",
                    current_status="MISSING",
                    output_changed=True,
                    details="Scenario present in baseline was omitted or deleted.",
                ),
            ],
        )

        write_junit_xml(report, path, impact=impact)

        root = ET.parse(path).getroot()
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.attrib["tests"] == "1"
        assert suite.attrib["failures"] == "0"
        assert suite.find(".//failure") is None
        props = {
            p.attrib["name"]: p.attrib["value"] for p in suite.findall("./properties/property")
        }
        assert props["missing_scenarios"] == "1"
        assert props["missing_scenario_ids"] == "deleted_case"
        assert "missing_tests_policy" not in props


class TestTerminalFailureDiff:
    def test_failing_exact_match_shows_expected_and_actual(self):
        report = make_report(
            [
                make_test_run(
                    "failing_test",
                    status="FAIL",
                    evaluations=[
                        make_failure(
                            assertion="exact_match",
                            expected="hello world",
                            actual="hello there",
                            reason="Output did not match exactly",
                        )
                    ],
                )
            ]
        )

        text = render_report(report)

        # Summary table stays compact and clear.
        assert "failing_test" in text
        assert "FAIL" in text
        assert "Output did not match exactly" in text
        # Failure detail block below the table.
        assert "Assertion: exact_match" in text
        assert "Expected:" in text
        assert "hello world" in text
        assert "Actual:" in text
        assert "hello there" in text

    def test_failing_multiline_contains_shows_unified_diff(self):
        report = make_report(
            [
                make_test_run(
                    "multiline_test",
                    status="FAIL",
                    evaluations=[
                        make_failure(
                            assertion="contains",
                            expected="hello\nworld\nfoo",
                            actual="hello\nthere\nfoo",
                            reason="Required text missing",
                        )
                    ],
                )
            ]
        )

        text = render_report(report)

        assert "Expected:" in text
        assert "Actual:" in text
        assert "--- expected" in text
        assert "+++ actual" in text
        assert "-world" in text
        assert "+there" in text

    def test_passing_run_shows_only_summary_table(self):
        report = make_report([make_test_run("passing_test", status="PASS")])

        text = render_report(report)

        assert "passing_test" in text
        assert "All assertions passed" in text
        assert "1 passed - 0 warnings - 0 failed" in text
        assert "Expected:" not in text
        assert "Actual:" not in text
        assert "Assertion:" not in text

    def test_long_multiline_values_are_truncated(self):
        expected = "\n".join(f"expected line {i}" for i in range(100))
        actual = "\n".join(f"actual line {i}" for i in range(100))
        report = make_report(
            [
                make_test_run(
                    "long_test",
                    status="FAIL",
                    evaluations=[
                        make_failure(
                            assertion="contains",
                            expected=expected,
                            actual=actual,
                            reason="Long output mismatch",
                        )
                    ],
                )
            ]
        )

        text = render_report(report)

        assert "truncated" in text
        assert "expected line 99" not in text
        assert "actual line 99" not in text
        # The start of the values is still shown.
        assert "expected line 0" in text
        assert "actual line 0" in text

    def test_warning_only_failure_gets_no_detail_block(self):
        report = make_report(
            [
                make_test_run(
                    "warning_test",
                    status="WARN",
                    evaluations=[
                        make_failure(
                            assertion="contains",
                            expected="optional phrase",
                            actual="different output",
                            reason="Optional phrase was not found",
                            severity="warn",
                        )
                    ],
                )
            ]
        )

        text = render_report(report)

        assert "warning_test" in text
        assert "WARN" in text
        assert "Expected:" not in text
        assert "Actual:" not in text

    def test_multiple_failed_assertions_all_get_detail_blocks(self):
        report = make_report(
            [
                make_test_run(
                    "multiple_failures",
                    status="FAIL",
                    evaluations=[
                        make_failure(
                            assertion="contains",
                            expected="hello",
                            actual="goodbye",
                            reason="Missing greeting",
                        ),
                        make_failure(
                            assertion="exact_match",
                            expected="success",
                            actual="error",
                            reason="Unexpected result",
                        ),
                    ],
                )
            ]
        )

        text = render_report(report)

        assert "Assertion: contains" in text
        assert "Assertion: exact_match" in text
        assert "Missing greeting" in text
        assert "Unexpected result" in text
        assert "hello" in text
        assert "success" in text
