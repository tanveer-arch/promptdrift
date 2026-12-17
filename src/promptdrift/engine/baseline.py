"""Read/write deterministic, Git-friendly baselines with v1/v2 schema compatibility."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from promptdrift import __version__
from promptdrift.engine.provenance import compute_run_output_hash
from promptdrift.errors import BaselineError
from promptdrift.models import (
    Baseline,
    BaselineDistribution,
    BaselineTest,
    RegressionReport,
    TestCase,
    TestRun,
)
from promptdrift.models.result import EvaluationResult
from promptdrift.models.test import Assertion

OPERATIONAL_ASSERTIONS = frozenset({"latency_ms", "cost_usd", "max_tokens"})
MIN_CALIBRATED_BASELINE_SAMPLES = 5
MIN_CALIBRATED_MONITOR_SAMPLES = 2


def _wilson_bounds(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Return unrounded Wilson score confidence interval bounds."""
    if total <= 0:
        return 0.0, 1.0
    if confidence >= 0.99:
        z = 2.5758
    elif confidence >= 0.95:
        z = 1.95996
    else:
        z = 1.6449

    p = successes / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denominator
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def calculate_wilson_interval(
    successes: int, total: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion.

    Returns (lower_bound, upper_bound) rounded to 4 decimal places.
    """
    lower, upper = _wilson_bounds(successes, total, confidence=confidence)
    return round(lower, 4), round(upper, 4)


def calculate_newcombe_wilson_interval(
    baseline_passes: int,
    baseline_total: int,
    monitor_passes: int,
    monitor_total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Calculate Newcombe-Wilson (Method 10) CI for (p_baseline - p_monitor)."""
    if baseline_total <= 0 or monitor_total <= 0:
        return -1.0, 1.0
    l1, u1 = _wilson_bounds(baseline_passes, baseline_total, confidence=confidence)
    l2, u2 = _wilson_bounds(monitor_passes, monitor_total, confidence=confidence)
    p1 = baseline_passes / baseline_total
    p2 = monitor_passes / monitor_total
    diff = p1 - p2
    lower = max(-1.0, diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))
    upper = min(1.0, diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return round(lower, 4), round(upper, 4)


def calculate_fisher_exact_less(
    monitor_passes: int,
    monitor_total: int,
    baseline_passes: int,
    baseline_total: int,
) -> float:
    """Compute exact one-sided Fisher p-value for H1: p_monitor < p_baseline."""
    if baseline_total <= 0 or monitor_total <= 0:
        return 1.0
    total_passes = baseline_passes + monitor_passes
    total_samples = baseline_total + monitor_total
    denom = math.comb(total_samples, total_passes)
    if denom == 0:
        return 1.0
    min_i = max(0, total_passes - baseline_total)
    max_i = min(monitor_passes, total_passes)
    numer = sum(
        math.comb(baseline_total, total_passes - i) * math.comb(monitor_total, i)
        for i in range(min_i, max_i + 1)
    )
    return min(1.0, max(0.0, numer / denom))


def _base_assertion_label(ev: EvaluationResult) -> str:
    if ev.turn is not None:
        prefix = f"turn {ev.turn}: "
        if ev.assertion.startswith(prefix):
            return ev.assertion[len(prefix) :]
    return ev.assertion


def _assertion_applies(assertion: Assertion, turn_idx: int, total_turns: int) -> bool:
    return (
        assertion.turn == "all_turns"
        or assertion.turn == turn_idx
        or (assertion.turn is None and turn_idx == total_turns)
    )


def _eval_matches_assertion(
    ev: EvaluationResult, assertion: Assertion, turn_idx: int, total_turns: int
) -> bool:
    include_turn = total_turns > 1 or assertion.turn is not None
    expected_label = f"turn {turn_idx}: {assertion.label}" if include_turn else assertion.label
    expected_turn = turn_idx if include_turn else None
    return ev.assertion == expected_label and ev.turn == expected_turn


def _classify_fallback_evaluation(ev: EvaluationResult, test: TestCase, total_turns: int) -> str:
    base = _base_assertion_label(ev)
    if ev.turn is not None:
        if base == "output.format":
            return "behavioral"
        for assertion in test.assertions:
            if _assertion_applies(assertion, ev.turn, total_turns) and assertion.label == base:
                return "operational" if assertion.type in OPERATIONAL_ASSERTIONS else "behavioral"
        return "operational" if base in OPERATIONAL_ASSERTIONS else "behavioral"

    if base == "output.format":
        return "behavioral"
    unscoped_matches = [
        assertion
        for assertion in test.assertions
        if assertion.turn is None
        and _assertion_applies(assertion, total_turns, total_turns)
        and assertion.label == base
    ]
    if len(unscoped_matches) == 1:
        assertion = unscoped_matches[0]
        return "operational" if assertion.type in OPERATIONAL_ASSERTIONS else "behavioral"
    if unscoped_matches:
        kinds = {
            "operational" if a.type in OPERATIONAL_ASSERTIONS else "behavioral"
            for a in unscoped_matches
        }
        if len(kinds) == 1:
            return next(iter(kinds))
    if ev.assertion in test.thresholds:
        return "operational"
    return "operational" if base in OPERATIONAL_ASSERTIONS else "behavioral"


def _classify_test_evaluations(
    evaluations: list[EvaluationResult], test: TestCase
) -> list[tuple[EvaluationResult, str]]:
    total_turns = 1 + len(test.turns)
    classified: list[tuple[EvaluationResult, str]] = []
    pos = 0
    matched_sequence = True

    for turn_idx in range(1, total_turns + 1):
        turn_failed = False
        turn_assertions = [
            a for a in test.assertions if _assertion_applies(a, turn_idx, total_turns)
        ]
        for assertion in turn_assertions:
            if pos >= len(evaluations):
                break
            ev = evaluations[pos]
            if not _eval_matches_assertion(ev, assertion, turn_idx, total_turns):
                matched_sequence = False
                break
            kind = "operational" if assertion.type in OPERATIONAL_ASSERTIONS else "behavioral"
            classified.append((ev, kind))
            if not ev.passed and ev.severity == "fail":
                turn_failed = True
            pos += 1
        if not matched_sequence:
            break

        if turn_idx == total_turns and test.output.format == "json" and pos < len(evaluations):
            ev = evaluations[pos]
            expected_label = (
                f"turn {turn_idx}: output.format" if total_turns > 1 else "output.format"
            )
            expected_turn = turn_idx if total_turns > 1 else None
            if ev.assertion == expected_label and ev.turn == expected_turn:
                classified.append((ev, "behavioral"))
                if not ev.passed and ev.severity == "fail":
                    turn_failed = True
                pos += 1
            else:
                matched_sequence = False
                break

        if turn_failed or pos >= len(evaluations):
            break

    if matched_sequence:
        for ev in evaluations[pos:]:
            if ev.turn is None and ev.assertion in test.thresholds:
                classified.append((ev, "operational"))
            else:
                classified.append((ev, _classify_fallback_evaluation(ev, test, total_turns)))
    else:
        for ev in evaluations[pos:]:
            classified.append((ev, _classify_fallback_evaluation(ev, test, total_turns)))
    return classified


def is_behavioral_outcome_resolved(run: TestRun, test: TestCase) -> bool:
    """Return True if a behavioral failure was observed or every fail-severity behavioral check ran."""
    if has_behavioral_failure(run.evaluations, test):
        return True
    total_turns = 1 + len(test.turns)
    if not run.turns or len(run.turns) >= total_turns:
        return True
    if test.output.format == "json":
        return False
    executed_turns = len(run.turns)
    for future_turn in range(executed_turns + 1, total_turns + 1):
        for assertion in test.assertions:
            if (
                assertion.type not in OPERATIONAL_ASSERTIONS
                and assertion.severity == "fail"
                and _assertion_applies(assertion, future_turn, total_turns)
            ):
                return False
    return True


def has_behavioral_failure(
    evaluations: list[EvaluationResult], test: TestCase | None = None
) -> bool:
    """Return True if any fail-severity behavioral contract failed in a probe."""
    if test is not None:
        return any(
            kind == "behavioral" and not ev.passed and ev.severity == "fail"
            for ev, kind in _classify_test_evaluations(evaluations, test)
        )
    return any(
        not ev.passed and ev.severity == "fail" and ev.assertion not in OPERATIONAL_ASSERTIONS
        for ev in evaluations
    )


def has_operational_failure(
    evaluations: list[EvaluationResult], test: TestCase | None = None
) -> bool:
    """Return True if any fail-severity operational assertion or threshold failed."""
    if test is not None:
        return any(
            kind == "operational" and not ev.passed and ev.severity == "fail"
            for ev, kind in _classify_test_evaluations(evaluations, test)
        )
    return any(
        not ev.passed and ev.severity == "fail" and ev.assertion in OPERATIONAL_ASSERTIONS
        for ev in evaluations
    )


def validate_distribution_integrity(dist: BaselineDistribution) -> str | None:
    """Validate structural and numerical consistency of a BaselineDistribution."""
    if dist.samples < 1:
        return "baseline samples must be positive"
    if (dist.behavioral_passes is None) != (dist.behavioral_samples is None):
        return "behavioral_passes and behavioral_samples must both be set or omitted"
    if dist.behavioral_samples is not None and dist.behavioral_passes is not None:
        if dist.behavioral_samples < 1 or dist.behavioral_samples > dist.samples:
            return "behavioral_samples is out of range for baseline sample count"
        if dist.behavioral_passes < 0 or dist.behavioral_passes > dist.behavioral_samples:
            return "behavioral_passes is out of range for behavioral_samples"
    for name, counts in dist.assertion_counts.items():
        if not isinstance(counts, dict):
            return f"invalid assertion counts shape for '{name}'"
        passed = counts.get("pass")
        failed = counts.get("fail")
        if (
            type(passed) is not int
            or type(failed) is not int
            or passed < 0
            or failed < 0
            or (passed + failed) <= 0
        ):
            return f"invalid assertion counts for '{name}'"
    for name, rate in dist.pass_rates.items():
        if not math.isfinite(rate) or not (0.0 <= rate <= 1.0):
            return f"invalid pass rate for '{name}'"
    return None


def resolve_calibrated_probe_stats(
    dist: BaselineDistribution,
    behavioral_assertion_names: set[str] | None = None,
    operational_assertion_names: set[str] | None = None,
    warn_assertion_names: set[str] | None = None,
    legacy_behavioral_aliases: set[str] | None = None,
    ambiguous_assertion_names: set[str] | None = None,
    strict_identifier_mapping: bool = False,
) -> tuple[int | None, int | None, str | None]:
    """Extract probe-level (behavioral_passes, behavioral_samples) from a distribution.

    Returns (passes, total, issue_reason).

    Legacy compatibility note:
        ``dist.assertion_counts`` is keyed by ``EvaluationResult.assertion``, which is
        not guaranteed to equal ``Assertion.label`` (for example, threshold metrics,
        custom evaluators, or older baselines). When ``behavioral_passes`` and
        ``behavioral_samples`` are absent, reconstruction can succeed only when:
        1. Each evaluation identifier in ``dist.assertion_counts`` maps unambiguously
           to known behavioral fail-severity, operational, or warning assertions
           from static contract metadata (when ``strict_identifier_mapping=True``).
        2. Each behavioral fail-severity identifier was evaluated once per sample
           (``pass + fail == dist.samples``).
        3. At most one behavioral fail-severity identifier experienced failures, so
           the joint probe pass count is uniquely determined.

        Any unmapped, colliding, or multi-failing legacy identifier returns an issue
        so monitoring falls back conservatively to ``insufficient_evidence``.
    """
    issue = validate_distribution_integrity(dist)
    if issue is not None:
        return None, None, issue
    if dist.behavioral_passes is not None and dist.behavioral_samples is not None:
        return dist.behavioral_passes, dist.behavioral_samples, None

    behavioral_ids = set(behavioral_assertion_names or set()) | set(
        legacy_behavioral_aliases or set()
    )
    declared_operational_ids = set(operational_assertion_names or set())
    warn_ids = set(warn_assertion_names or set())

    colliding_ids = (
        set(ambiguous_assertion_names or set())
        | (behavioral_ids & declared_operational_ids)
        | (behavioral_ids & warn_ids)
    )
    if colliding_ids:
        colliding = set(dist.assertion_counts) & colliding_ids
        if colliding:
            names = ", ".join(sorted(colliding))
            return (
                None,
                None,
                f"legacy assertion_counts contains colliding identifier(s): {names}",
            )

    default_operational_ids = set(OPERATIONAL_ASSERTIONS) - behavioral_ids
    operational_ids = declared_operational_ids | default_operational_ids

    if strict_identifier_mapping:
        known_ids = behavioral_ids | operational_ids | warn_ids
        unmapped = sorted(k for k in dist.assertion_counts if k not in known_ids)
        if unmapped:
            names = ", ".join(unmapped)
            return (
                None,
                None,
                f"legacy assertion_counts contains unmapped identifier(s): {names}",
            )

    excluded = operational_ids | warn_ids
    behavioral_counts = {k: v for k, v in dist.assertion_counts.items() if k not in excluded}
    if not behavioral_counts:
        return None, None, "no behavioral assertion counts recorded in baseline distribution"

    for counts in behavioral_counts.values():
        if counts["pass"] + counts["fail"] != dist.samples:
            return None, None, "legacy assertion_counts totals do not match baseline sample count"

    failing_counts = [counts["fail"] for counts in behavioral_counts.values() if counts["fail"] > 0]
    if not failing_counts:
        return dist.samples, dist.samples, None
    if len(failing_counts) == 1:
        return dist.samples - failing_counts[0], dist.samples, None
    return (
        None,
        None,
        "legacy assertion_counts with multiple failing assertions cannot reconstruct joint probe pass rate",
    )


def build_distribution(runs: list[TestRun], test: TestCase | None = None) -> BaselineDistribution:
    """Build empirical BaselineDistribution from multiple calibration test runs."""
    samples = len(runs)
    if not runs:
        return BaselineDistribution(samples=1)

    assertion_counts: dict[str, dict[str, int]] = {}
    output_hashes: list[str] = []
    latencies: list[float] = []
    total_tokens: list[int] = []
    behavioral_passes = 0
    behavioral_samples = 0

    for run in runs:
        output_hashes.append(compute_run_output_hash(run))
        if run.latency_ms is not None:
            latencies.append(run.latency_ms)
        tokens = 0
        has_tokens = False
        if run.input_tokens is not None:
            tokens += run.input_tokens
            has_tokens = True
        if run.output_tokens is not None:
            tokens += run.output_tokens
            has_tokens = True
        if has_tokens:
            total_tokens.append(tokens)

        if has_behavioral_failure(run.evaluations, test):
            behavioral_samples += 1
        elif test is None or is_behavioral_outcome_resolved(run, test):
            behavioral_passes += 1
            behavioral_samples += 1

        for ev in run.evaluations:
            counts = assertion_counts.setdefault(ev.assertion, {"pass": 0, "fail": 0})
            if ev.passed:
                counts["pass"] += 1
            else:
                counts["fail"] += 1

    pass_rates: dict[str, float] = {}
    for assertion_name, counts in sorted(assertion_counts.items()):
        total_evals = counts["pass"] + counts["fail"]
        pass_rates[assertion_name] = (
            round(counts["pass"] / total_evals, 4) if total_evals > 0 else 0.0
        )

    latencies.sort()
    latency_p50 = None
    latency_p95 = None
    if latencies:
        p50_idx = int(0.5 * len(latencies))
        p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))
        latency_p50 = round(latencies[p50_idx], 2)
        latency_p95 = round(latencies[p95_idx], 2)

    token_avg = round(sum(total_tokens) / len(total_tokens), 2) if total_tokens else None
    unique_hashes = list(dict.fromkeys(output_hashes))

    return BaselineDistribution(
        samples=samples,
        pass_rates=pass_rates,
        assertion_counts=assertion_counts,
        behavioral_passes=behavioral_passes if behavioral_samples > 0 else None,
        behavioral_samples=behavioral_samples if behavioral_samples > 0 else None,
        output_hashes=unique_hashes,
        latency_p50_ms=latency_p50,
        latency_p95_ms=latency_p95,
        token_usage_avg=token_avg,
    )


def baseline_from_report(
    report: RegressionReport,
    prompt_revision: str | None = None,
    git_sha: str | None = None,
    prompt_hash: str | None = None,
    runs_by_test: dict[str, list[TestRun]] | None = None,
    tests_by_id: dict[str, TestCase] | None = None,
) -> Baseline:
    tests: dict[str, BaselineTest] = {}
    for run in report.tests:
        dist: BaselineDistribution | None = None
        if runs_by_test and run.test_id in runs_by_test and len(runs_by_test[run.test_id]) > 1:
            test_case = tests_by_id.get(run.test_id) if tests_by_id else None
            dist = build_distribution(runs_by_test[run.test_id], test=test_case)

        tests[run.test_id] = BaselineTest(
            output_hash=compute_run_output_hash(run),
            turn_output_hashes=[turn.output_hash for turn in run.turns],
            provenance=run.provenance,
            status=run.status,
            assertions={evaluation.assertion: evaluation.passed for evaluation in run.evaluations},
            metrics={
                "latency_ms": run.latency_ms,
                "input_tokens": run.input_tokens,
                "output_tokens": run.output_tokens,
                "estimated_cost_usd": run.estimated_cost_usd,
            },
            evaluator_scores={},
            metadata={},
            distribution=dist,
        )

    return Baseline(
        schema_version=3,
        promptdrift_version=__version__,
        generated_at=datetime.now(UTC),
        provider={"type": report.provider, "model": report.model},
        prompt_revision=prompt_revision,
        git_sha=git_sha,
        prompt_hash=prompt_hash,
        tests=tests,
    )


def write_baseline(
    path: Path,
    report: RegressionReport,
    *,
    force: bool = False,
    prompt_revision: str | None = None,
    git_sha: str | None = None,
    prompt_hash: str | None = None,
    runs_by_test: dict[str, list[TestRun]] | None = None,
    tests_by_id: dict[str, TestCase] | None = None,
) -> None:
    if path.exists() and not force:
        raise BaselineError(f"Baseline already exists: {path}. Use --force to replace it.")

    if path.is_file():
        from promptdrift.engine.baseline_history import archive_baseline

        archive_baseline(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    baseline_obj = baseline_from_report(
        report,
        prompt_revision=prompt_revision,
        git_sha=git_sha,
        prompt_hash=prompt_hash,
        runs_by_test=runs_by_test,
        tests_by_id=tests_by_id,
    )
    content = baseline_obj.model_dump_json(indent=2) + "\n"
    atomic_write(path, content)


def load_baseline(path: Path) -> Baseline:
    if not path.is_file():
        raise BaselineError(f"Baseline file not found: {path}. Run 'promptdrift baseline' first.")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data: dict[str, Any] = json.loads(raw_text)
        # Migrate schema_version 1 to schema_version 2 dynamically
        if data.get("schema_version") == 1:
            data["schema_version"] = 2
            for test_data in data.get("tests", {}).values():
                if "evaluator_scores" not in test_data:
                    test_data["evaluator_scores"] = {}
                if "metadata" not in test_data:
                    test_data["metadata"] = {}
        return Baseline.model_validate(data)
    except (ValidationError, json.JSONDecodeError, AttributeError, TypeError, OSError) as exc:
        raise BaselineError(
            f"Invalid baseline {path.name} or unreadable file ({type(exc).__name__})."
        ) from exc


def atomic_write(path: Path, content: str) -> None:
    """Keep the previous canonical file intact if serialization/writing is interrupted."""
    import os
    import tempfile

    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        raise BaselineError(
            f"Unable to write baseline {path.name} ({type(exc).__name__})."
        ) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
