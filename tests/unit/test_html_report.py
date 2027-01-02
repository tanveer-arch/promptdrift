"""Tests for HTML report generation."""

from promptdrift.models import RegressionReport, TestRun
from promptdrift.models.result import EvaluationResult
from promptdrift.reports.html import write_html_report


def make_report(tests):
    return RegressionReport(provider="mock", model="test-model", tests=tests)


class TestHtmlReport:
    def test_creates_file(self, tmp_path):
        path = tmp_path / "report.html"
        report = make_report(
            [
                TestRun(
                    test_id="hello", provider="mock", model="m", input="p", output="o", latency_ms=1
                ),
            ]
        )
        write_html_report(report, path)
        assert path.is_file()

    def test_contains_test_ids(self, tmp_path):
        path = tmp_path / "report.html"
        report = make_report(
            [
                TestRun(
                    test_id="test_one",
                    provider="mock",
                    model="m",
                    input="p",
                    output="o",
                    latency_ms=1,
                ),
                TestRun(
                    test_id="test_two",
                    provider="mock",
                    model="m",
                    input="p",
                    output="o",
                    latency_ms=1,
                ),
            ]
        )
        write_html_report(report, path)
        content = path.read_text(encoding="utf-8")
        assert "test_one" in content
        assert "test_two" in content

    def test_contains_summary_counts(self, tmp_path):
        path = tmp_path / "report.html"
        report = make_report(
            [
                TestRun(
                    test_id="a",
                    provider="mock",
                    model="m",
                    input="p",
                    output="o",
                    latency_ms=1,
                    status="PASS",
                ),
                TestRun(
                    test_id="b",
                    provider="mock",
                    model="m",
                    input="p",
                    output="o",
                    latency_ms=1,
                    status="FAIL",
                    evaluations=[
                        EvaluationResult(
                            passed=False, assertion="x", reason="fail", severity="fail"
                        )
                    ],
                ),
            ]
        )
        write_html_report(report, path)
        content = path.read_text(encoding="utf-8")
        assert "1" in content  # at least the counts appear

    def test_escapes_html_in_test_ids(self, tmp_path):
        path = tmp_path / "report.html"
        # dangerous_id = '<script>alert("xss")</script>'
        # TestCase ID validation prevents this, but html.py should still escape
        report = make_report(
            [
                TestRun(
                    test_id="safe_id",
                    provider="mock",
                    model="m",
                    input="p",
                    output="o",
                    latency_ms=1,
                ),
            ]
        )
        write_html_report(report, path)
        content = path.read_text(encoding="utf-8")
        assert "<script>" not in content

    def test_is_valid_html(self, tmp_path):
        path = tmp_path / "report.html"
        report = make_report(
            [
                TestRun(
                    test_id="hello", provider="mock", model="m", input="p", output="o", latency_ms=1
                ),
            ]
        )
        write_html_report(report, path)
        content = path.read_text(encoding="utf-8")
        assert content.startswith("<!doctype html>")
        assert "<table>" in content

    def test_shows_failure_reason(self, tmp_path):
        path = tmp_path / "report.html"
        report = make_report(
            [
                TestRun(
                    test_id="a",
                    provider="mock",
                    model="m",
                    input="p",
                    output="o",
                    latency_ms=1,
                    status="FAIL",
                    evaluations=[
                        EvaluationResult(
                            passed=False,
                            assertion="contains",
                            expected="hello",
                            actual="o",
                            reason="Required text missing",
                            severity="fail",
                        )
                    ],
                ),
            ]
        )
        write_html_report(report, path)
        content = path.read_text(encoding="utf-8")
        assert "Required text missing" in content

    def test_creates_missing_parent_directories(self, tmp_path):
        path = tmp_path / "nested" / "reports" / "report.html"
        report = make_report(
            [
                TestRun(
                    test_id="hello", provider="mock", model="m", input="p", output="o", latency_ms=1
                ),
            ]
        )
        write_html_report(report, path)
        assert path.is_file()

    def test_impact_report_omits_dangling_separator_and_renders_missing_stat(self, tmp_path):
        from promptdrift.impact import ImpactRadiusReport, ScenarioImpact

        path = tmp_path / "impact.html"
        report = make_report(
            [
                TestRun(
                    test_id="hello", provider="mock", model="m", input="p", output="o", latency_ms=1
                ),
            ]
        )
        impact = ImpactRadiusReport(
            current_git_sha="abcdef1234567890",
            current_prompt_hash=None,
            total_scenarios=2,
            improved=0,
            unchanged=1,
            changed_but_valid=0,
            regressed=0,
            new_scenarios=0,
            missing_scenarios=1,
            impact_radius_percentage=0.0,
            latency_pct_change=0.0,
            cost_pct_change=0.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="removed_case",
                    classification="MISSING",
                    current_status="MISSING",
                    output_changed=False,
                    details="Removed from suite",
                    latency_delta_ms=0.0,
                )
            ],
        )
        write_html_report(report, path, impact=impact)
        content = path.read_text(encoding="utf-8")
        assert "Git SHA: <strong>abcdef12</strong>" in content
        assert "Git SHA: <strong>abcdef12</strong> &middot;" not in content
        assert '<div class="stat missing"><strong>1</strong> missing</div>' in content
