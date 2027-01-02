"""Regression tests for HTML and JUnit report escaping."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree as ET

from promptdrift.impact import ImpactRadiusReport, ScenarioImpact
from promptdrift.models import RegressionReport, TestRun
from promptdrift.models.result import EvaluationResult
from promptdrift.reports.html import write_html_report
from promptdrift.reports.junit import write_junit_report


def _build_report(provider: str = "<img src=x onerror=alert(1)>") -> RegressionReport:
    return RegressionReport(
        generated_at=datetime(2026, 12, 30, 12, 0, tzinfo=UTC),
        provider=provider,
        model="gpt-4o-mini",
        duration_ms=123.0,
        tests=[
            TestRun(
                test_id="case-\x00-bad",
                provider=provider,
                model="gpt-4o-mini",
                input="prompt",
                output="ok",
                status="PASS",
                latency_ms=12.0,
                evaluations=[
                    EvaluationResult(
                        assertion="contains",
                        passed=True,
                        severity="fail",
                        expected="ok",
                        actual="ok",
                        reason="matched",
                    )
                ],
            )
        ],
    )


def test_write_html_report_escapes_provider_and_impact_metadata(tmp_path: Path) -> None:
    report = _build_report()
    impact = ImpactRadiusReport(
        total_scenarios=1,
        current_git_sha="<script>",
        current_prompt_hash="<b>hash<",
        improved=0,
        unchanged=1,
        changed_but_valid=0,
        regressed=0,
        new_scenarios=0,
        missing_scenarios=0,
        impact_radius_percentage=0.0,
        latency_pct_change=0.0,
        cost_pct_change=0.0,
        scenarios=[
            ScenarioImpact(
                scenario_id="s1",
                classification="UNCHANGED",
                current_status="PASS",
                output_changed=False,
                details="ok",
                latency_delta_ms=0.0,
            )
        ],
    )
    out = tmp_path / "report.html"
    write_html_report(report, out, impact=impact)
    content = out.read_text(encoding="utf-8")

    assert "<img src=x onerror=alert(1)>" not in content
    assert "&lt;img src=x onerror=alert(1)&gt;" in content
    assert "<script>" not in content
    assert "&lt;script&gt;" in content
    assert "<b>hash<" not in content
    assert "&lt;b&gt;hash&lt;" in content


def test_write_junit_report_strips_forbidden_xml_chars_in_test_id(tmp_path: Path) -> None:
    report = _build_report(provider="mock")
    out = tmp_path / "junit.xml"
    write_junit_report(report, out)

    parsed = ET.parse(out)
    testcase = parsed.find(".//testcase")
    assert testcase is not None
    assert testcase.attrib["name"] == "case--bad"
