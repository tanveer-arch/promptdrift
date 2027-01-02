"""GitHub Step Summary and de-duplicatable PR-comment markdown."""

from __future__ import annotations

import re

from promptdrift.impact import ImpactRadiusReport
from promptdrift.models import RegressionReport

MARKER = "<!-- promptdrift-report -->"


def _flatten_newlines(value: str) -> str:
    return value.replace("\r\n", "<br>").replace("\r", "<br>").replace("\n", "<br>")


def _inline_code(value: str) -> str:
    text = _flatten_newlines(value)
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
    fence = "`" * (max(runs, default=0) + 1)
    if text.startswith("`") or text.endswith("`"):
        return f"{fence} {text} {fence}"
    return f"{fence}{text}{fence}"


def _escape_table_cell(value: str) -> str:
    return _flatten_newlines(value).replace("|", "\\|")


def github_markdown(report: RegressionReport, impact: ImpactRadiusReport | None = None) -> str:
    if impact is not None:
        return github_impact_markdown(impact)

    counts = report.counts
    verdict = (
        "❌ Regression detected"
        if counts["FAIL"]
        else ("⚠️ Warnings detected" if counts["WARN"] else "✅ All contracts passed")
    )
    rows = []
    icons = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}
    for test in report.tests:
        failed = next((item for item in test.evaluations if not item.passed), None)
        reason = failed.reason if failed else "All assertions passed"
        rows.append(
            f"| {_escape_table_cell(test.test_id)} | {icons.get(test.status, '❓')} | {_escape_table_cell(reason)} |"
        )
    return "\n".join(
        [
            MARKER,
            "## PromptDrift",
            "",
            verdict,
            "",
            "| Test | Status | Reason |",
            "|---|---|---|",
            *rows,
            "",
            "### Summary",
            "",
            f"{counts['PASS']} passed · {counts['WARN']} warnings · {counts['FAIL']} failed",
            "",
        ]
    )


def github_impact_markdown(impact: ImpactRadiusReport) -> str:
    if impact.regressed > 0:
        verdict = f"⚠️ {impact.regressed} behavioral regression{'s' if impact.regressed > 1 else ''} detected"
    else:
        verdict = "✅ No behavioral regressions detected"

    table = [
        "| Metric | Total | Regressed | Improved | Latency Change | Cost Change |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Scenarios | {impact.total_scenarios} | {impact.regressed} | {impact.improved} | {impact.latency_pct_change:+.1f}% | {impact.cost_pct_change:+.1f}% |",
    ]

    regressions = [s for s in impact.scenarios if s.classification == "REGRESSED"]
    reg_section = []
    if regressions:
        reg_section.append("### Regressions")
        for s in regressions:
            reg_section.append(f"- {_inline_code(s.scenario_id)} — {_flatten_newlines(s.details)}")
        reg_section.append("")

    changed_valid = [s for s in impact.scenarios if s.classification == "CHANGED_BUT_VALID"]
    valid_section = []
    if changed_valid:
        valid_section.append("### Changed but valid")
        valid_section.append(
            f"{len(changed_valid)} scenarios changed wording but still satisfy all contracts."
        )
        valid_section.append("")

    return "\n".join(
        [
            MARKER,
            "## PromptDrift",
            "",
            verdict,
            "",
            *table,
            "",
            *reg_section,
            *valid_section,
        ]
    )
