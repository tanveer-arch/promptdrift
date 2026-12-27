"""Rich terminal presentation."""

from __future__ import annotations

import difflib

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from promptdrift.models import RegressionReport
from promptdrift.models.result import EvaluationResult

# Long values are truncated so a single failure cannot blow out the layout.
MAX_VALUE_CHARS = 2000
MAX_VALUE_LINES = 40
MAX_DIFF_LINES = 40


def _display_value(value: object) -> str:
    """Render an expected/actual value as plain text, truncated gracefully."""
    if value is None:
        return "<none>"
    text = value if isinstance(value, str) else repr(value)
    lines = text.splitlines() or [""]
    truncated = False
    if len(lines) > MAX_VALUE_LINES:
        lines = lines[:MAX_VALUE_LINES]
        truncated = True
    text = "\n".join(lines)
    if len(text) > MAX_VALUE_CHARS:
        text = text[:MAX_VALUE_CHARS]
        truncated = True
    if truncated:
        text += "\n… (truncated)"
    return text


def _failure_detail_text(evaluation: EvaluationResult) -> Text:
    """Build the detail block for one failed evaluation.

    Shows the assertion type and label, the Expected and Actual values,
    and — for multi-line strings — a unified diff. Only foreground colours
    are used, so the output stays readable on light and dark backgrounds.
    """
    text = Text()
    text.append(f"Assertion: {evaluation.assertion}\n", style="bold")
    if evaluation.reason:
        text.append(f"{evaluation.reason}\n")
    expected = _display_value(evaluation.expected)
    actual = _display_value(evaluation.actual)
    text.append("Expected:\n", style="bold red")
    text.append(expected + "\n")
    text.append("Actual:\n", style="bold green")
    text.append(actual + "\n")
    if "\n" in expected or "\n" in actual:
        diff_lines = list(
            difflib.unified_diff(
                expected.splitlines(),
                actual.splitlines(),
                fromfile="expected",
                tofile="actual",
                lineterm="",
            )
        )
        text.append("Diff (expected → actual):\n", style="bold")
        shown = diff_lines[:MAX_DIFF_LINES]
        for line in shown:
            if line.startswith("+") and not line.startswith("+++"):
                text.append(line + "\n", style="green")
            elif line.startswith("-") and not line.startswith("---"):
                text.append(line + "\n", style="red")
            else:
                text.append(line + "\n", style="dim")
        if len(diff_lines) > MAX_DIFF_LINES:
            text.append(
                f"… (truncated, {len(diff_lines) - MAX_DIFF_LINES} more diff lines)\n",
                style="dim",
            )
    return text


def print_report(report: RegressionReport, console: Console | None = None) -> None:
    console = console or Console()
    counts = report.counts
    table = Table(title="PromptDrift", show_header=True)
    table.add_column("Test")
    table.add_column("Status")
    table.add_column("Reason")
    symbols = {"PASS": "[green]PASS[/]", "WARN": "[yellow]WARN[/]", "FAIL": "[red]FAIL[/]"}
    for test in report.tests:
        failed = next((item for item in test.evaluations if not item.passed), None)
        reason = failed.reason if failed else "All assertions passed"
        table.add_row(test.test_id, symbols[test.status], reason)
    console.print(table)
    console.print(f"{counts['PASS']} passed - {counts['WARN']} warnings - {counts['FAIL']} failed")
    for test in report.tests:
        failures = [
            item for item in test.evaluations if not item.passed and item.severity == "fail"
        ]
        for evaluation in failures:
            console.print()
            console.print(
                Panel(
                    _failure_detail_text(evaluation),
                    title=f"[red]FAIL[/] {test.test_id}",
                    border_style="red",
                )
            )
