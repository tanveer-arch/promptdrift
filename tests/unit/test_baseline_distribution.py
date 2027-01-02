"""Unit tests for sampled reference distributions and statistical drift calibration."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from promptdrift.cli import app
from promptdrift.engine.baseline import build_distribution, calculate_wilson_interval
from promptdrift.engine.monitor import _diagnose
from promptdrift.models import (
    Baseline,
    BaselineDistribution,
    BaselineTest,
    EvaluationResult,
    TestRun,
)
from promptdrift.models.provenance import Provenance

runner = CliRunner()


def test_wilson_interval_boundaries():
    """Verify Wilson score confidence interval mathematical properties."""
    # Zero total returns [0.0, 1.0]
    assert calculate_wilson_interval(0, 0) == (0.0, 1.0)

    # 10/10 successes has high lower bound but not 1.0
    lower, upper = calculate_wilson_interval(10, 10, confidence=0.95)
    assert lower > 0.70
    assert upper == 1.0

    # 0/10 successes has low upper bound but not 0.0
    lower, upper = calculate_wilson_interval(0, 10, confidence=0.95)
    assert lower == 0.0
    assert upper < 0.30

    # 5/10 successes is centered at 0.5
    lower, upper = calculate_wilson_interval(5, 10, confidence=0.95)
    assert 0.20 < lower < 0.50
    assert 0.50 < upper < 0.80

    # Higher confidence widens the interval
    l90, u90 = calculate_wilson_interval(5, 10, confidence=0.90)
    l99, u99 = calculate_wilson_interval(5, 10, confidence=0.99)
    assert l99 < l90
    assert u99 > u90


def test_baseline_distribution_pydantic_schema():
    """Verify BaselineDistribution model serialization, validation and extra-forbid."""
    dist = BaselineDistribution(
        samples=5,
        pass_rates={"contains": 1.0, "max_length": 0.8},
        assertion_counts={
            "contains": {"pass": 5, "fail": 0},
            "max_length": {"pass": 4, "fail": 1},
        },
        output_hashes=["hash1", "hash2"],
        latency_p50_ms=120.5,
        latency_p95_ms=180.2,
        token_usage_avg=245.0,
    )

    data = dist.model_dump()
    assert data["samples"] == 5
    assert data["pass_rates"]["contains"] == 1.0
    assert len(data["output_hashes"]) == 2

    # Extra field is forbidden
    with pytest.raises(Exception):
        BaselineDistribution.model_validate({**data, "unexpected_extra": 123})

    # Backward compatibility: BaselineTest without distribution defaults to None
    test_obj = BaselineTest(
        output_hash="abc",
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
    )
    assert test_obj.distribution is None

    # Serialization roundtrip preserves distribution
    test_with_dist = BaselineTest(
        output_hash="abc",
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=dist,
    )
    serialized = test_with_dist.model_dump_json()
    deserialized = BaselineTest.model_validate_json(serialized)
    assert deserialized.distribution is not None
    assert deserialized.distribution.samples == 5


def test_build_distribution_from_test_runs():
    """Verify empirical distribution aggregation across multi-sample test runs."""
    runs = [
        TestRun(
            test_id="test-1",
            provider="mock",
            model="local-echo",
            input="prompt 1",
            status="PASS",
            output="Refund within 30 days.",
            evaluations=[
                EvaluationResult(
                    passed=True,
                    assertion="contains",
                    expected="30 days",
                    actual="Refund within 30 days.",
                    reason="Required text found.",
                ),
                EvaluationResult(
                    passed=True,
                    assertion="max_length",
                    expected=100,
                    actual=24,
                    reason="Length within limit.",
                ),
            ],
            latency_ms=100.0,
            input_tokens=10,
            output_tokens=5,
        ),
        TestRun(
            test_id="test-1",
            provider="mock",
            model="local-echo",
            input="prompt 1",
            status="WARN",
            output="Returns accepted in 30 days guaranteed.",
            evaluations=[
                EvaluationResult(
                    passed=True,
                    assertion="contains",
                    expected="30 days",
                    actual="Returns accepted in 30 days guaranteed.",
                    reason="Required text found.",
                ),
                EvaluationResult(
                    passed=False,
                    assertion="max_length",
                    expected=30,
                    actual=40,
                    reason="Length exceeded limit.",
                ),
            ],
            latency_ms=200.0,
            input_tokens=12,
            output_tokens=8,
        ),
    ]

    dist = build_distribution(runs)
    assert dist.samples == 2
    assert dist.pass_rates["contains"] == 1.0
    assert dist.pass_rates["max_length"] == 0.5
    assert dist.assertion_counts["contains"] == {"pass": 2, "fail": 0}
    assert dist.assertion_counts["max_length"] == {"pass": 1, "fail": 1}
    assert len(dist.output_hashes) == 2
    assert dist.latency_p50_ms == 200.0
    assert dist.token_usage_avg == 17.5


def test_diagnose_with_calibrated_distribution_stationary():
    """A monitor probe within baseline Wilson CI variance should triage as stable."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    dist = BaselineDistribution(
        samples=10,
        pass_rates={"contains": 0.8},
        assertion_counts={"contains": {"pass": 8, "fail": 2}},
        output_hashes=["hash1", "hash2"],
    )
    old = BaselineTest(
        output_hash="hash1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=dist,
    )

    # 1 failure out of 3 samples = 66.7% pass rate.
    # 8/10 baseline pass rate gives Wilson 95% CI of ~[0.49, 0.94].
    # Since 66.7% is >= 49%, this is expected variance -> stable!
    diag, summary, evidence = _diagnose(
        old,
        prov,
        samples=3,
        failures=1,
        behavioral_failures=1,
        errors=0,
        changes=0,
        warnings=0,
        response_signals=set(),
    )
    assert diag == "stable"
    assert "within expected variance" in summary.lower()
    assert any("Calibrated reference distribution" in item for item in evidence)


def test_diagnose_with_calibrated_distribution_drift():
    """A monitor probe dropping below baseline Wilson CI lower bound should triage as drift."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    dist = BaselineDistribution(
        samples=10,
        pass_rates={"contains": 1.0},
        assertion_counts={"contains": {"pass": 10, "fail": 0}},
        output_hashes=["hash1"],
    )
    old = BaselineTest(
        output_hash="hash1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=dist,
    )

    # 3 failures out of 3 samples = 0.0% pass rate.
    # 10/10 baseline has lower bound > 70%. Probe pass rate (0%) < 70% -> observed_model_drift!
    diag, summary, evidence = _diagnose(
        old,
        prov,
        samples=3,
        failures=3,
        behavioral_failures=3,
        errors=0,
        changes=1,
        warnings=0,
        response_signals=set(),
    )
    assert diag == "observed_model_drift"
    assert any("dropped significantly below" in item.lower() for item in [summary] + evidence)


def test_diagnose_fallback_without_distribution():
    """When baseline lacks distribution (legacy), fall back to standard heuristic."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    old = BaselineTest(
        output_hash="hash1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=None,
    )

    # Without distribution, mixed pass/fail is stochastic_behavior
    diag, summary, _ = _diagnose(
        old,
        prov,
        samples=3,
        failures=1,
        behavioral_failures=1,
        errors=0,
        changes=0,
        warnings=0,
        response_signals=set(),
    )
    assert diag == "stochastic_behavior"


def test_cli_baseline_samples_flag(tmp_path: Path):
    """Verify promptdrift baseline --samples N generates calibrated distribution."""
    config_file = tmp_path / "promptdrift.yaml"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Hello world")

    config_content = f"""
version: 2
provider:
  type: mock
  model: local-echo
baseline:
  path: baseline.json
tests:
  - id: test-echo
    prompt: {prompt_file.name}
    assertions:
      - type: contains
        value: Hello
"""
    config_file.write_text(config_content)

    result = runner.invoke(
        app,
        ["baseline", "--config", str(config_file), "--samples", "3"],
    )
    assert result.exit_code == 0
    assert "Calibrated baseline written (3 samples)" in result.stdout

    baseline_path = tmp_path / "baseline.json"
    assert baseline_path.exists()
    baseline = Baseline.model_validate_json(baseline_path.read_text())
    assert baseline.tests["test-echo"].distribution is not None
    assert baseline.tests["test-echo"].distribution.samples == 3
    assert baseline.tests["test-echo"].distribution.pass_rates["contains"] == 1.0


def _write_sample_test_config(tmp_path: Path) -> Path:
    config_file = tmp_path / "promptdrift.yaml"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Hello world")
    config_file.write_text(
        f"""version: 2
provider:
  type: mock
  model: local-echo
baseline:
  path: baseline.json
tests:
  - id: test-echo
    prompt: {prompt_file.name}
    assertions:
      - type: contains
        value: ok
""",
        encoding="utf-8",
    )
    return config_file


def _mock_sequence_provider(monkeypatch, outputs: list[str]) -> None:
    from promptdrift.models.result import ModelResponse

    remaining = list(outputs)

    class SequenceProvider:
        def complete(self, prompt: str, *, temperature: float, max_output_tokens: int):
            text = remaining.pop(0)
            return ModelResponse(
                output=text,
                latency_ms=5.0,
                model="local-echo",
                provider="mock",
                estimated_cost_usd=0.0,
            )

    monkeypatch.setattr(
        "promptdrift.engine.runner.create_provider", lambda _cfg: SequenceProvider()
    )


def test_baseline_samples_rejects_failure_after_first_sample(tmp_path: Path, monkeypatch):
    """If sample 1 passes and sample 2 fails, baseline must fail without --accept-regressions."""
    config_file = _write_sample_test_config(tmp_path)
    _mock_sequence_provider(monkeypatch, ["ok", "bad"])

    result = runner.invoke(
        app,
        ["baseline", "--config", str(config_file), "--samples", "2"],
    )
    assert result.exit_code == 2
    assert not (tmp_path / "baseline.json").exists()


def test_baseline_samples_rejects_failure_in_final_sample(tmp_path: Path, monkeypatch):
    """If earlier samples pass and the final sample fails, baseline must fail."""
    config_file = _write_sample_test_config(tmp_path)
    _mock_sequence_provider(monkeypatch, ["ok", "ok", "bad"])

    result = runner.invoke(
        app,
        ["baseline", "--config", str(config_file), "--samples", "3"],
    )
    assert result.exit_code == 2
    assert not (tmp_path / "baseline.json").exists()


def test_baseline_samples_rejects_multiple_failures_after_first_sample(tmp_path: Path, monkeypatch):
    """Multiple failures after sample 1 must not be silently discarded."""
    config_file = _write_sample_test_config(tmp_path)
    _mock_sequence_provider(monkeypatch, ["ok", "bad", "bad"])

    result = runner.invoke(
        app,
        ["baseline", "--config", str(config_file), "--samples", "3"],
    )
    assert result.exit_code == 2
    assert not (tmp_path / "baseline.json").exists()


def test_baseline_samples_allows_later_failure_with_accept_regressions(tmp_path: Path, monkeypatch):
    """With --accept-regressions, later sample failures are recorded in distribution."""
    config_file = _write_sample_test_config(tmp_path)
    _mock_sequence_provider(monkeypatch, ["ok", "bad"])

    result = runner.invoke(
        app,
        ["baseline", "--config", str(config_file), "--samples", "2", "--accept-regressions"],
    )
    assert result.exit_code == 0, result.output
    baseline_path = tmp_path / "baseline.json"
    assert baseline_path.exists()
    baseline = Baseline.model_validate_json(baseline_path.read_text())
    dist = baseline.tests["test-echo"].distribution
    assert dist is not None
    assert dist.samples == 2
    assert dist.assertion_counts["contains"] == {"pass": 1, "fail": 1}
    assert dist.pass_rates["contains"] == 0.5
    assert dist.behavioral_passes == 1
    assert dist.behavioral_samples == 2


def test_build_distribution_excludes_operational_and_warn_from_behavioral_passes():
    """Probe-level behavioral passes exclude operational limits and warn-severity assertions."""
    from promptdrift.models.test import Assertion, TestCase

    test_case = TestCase(
        id="t1",
        prompt="p.txt",
        assertions=[
            Assertion(type="contains", value="ok", severity="fail"),
            Assertion(type="not_contains", value="style", severity="warn"),
            Assertion(type="latency_ms", name="lat_budget", value=50, severity="fail"),
        ],
    )
    runs = [
        TestRun(
            test_id="t1",
            provider="mock",
            model="m",
            input="p",
            output="ok",
            status="FAIL",
            latency_ms=100.0,
            evaluations=[
                EvaluationResult(passed=True, assertion="contains", reason="ok", severity="fail"),
                EvaluationResult(
                    passed=False, assertion="not_contains", reason="warn", severity="warn"
                ),
                EvaluationResult(
                    passed=False, assertion="lat_budget", reason="slow", severity="fail"
                ),
            ],
        ),
        TestRun(
            test_id="t1",
            provider="mock",
            model="m",
            input="p",
            output="bad",
            status="FAIL",
            latency_ms=10.0,
            evaluations=[
                EvaluationResult(passed=False, assertion="contains", reason="no", severity="fail"),
                EvaluationResult(
                    passed=True, assertion="not_contains", reason="ok", severity="warn"
                ),
                EvaluationResult(
                    passed=True, assertion="lat_budget", reason="fast", severity="fail"
                ),
            ],
        ),
    ]

    dist = build_distribution(runs, test=test_case)
    assert dist.samples == 2
    assert dist.behavioral_samples == 2
    # Run 1 passed its only behavioral fail-severity contract; run 2 failed it.
    assert dist.behavioral_passes == 1


def test_confidence_and_uncertainty_helpers_consistency():
    """Verify Newcombe-Wilson CI and Fisher exact test mathematical properties."""
    from promptdrift.engine.baseline import (
        calculate_fisher_exact_less,
        calculate_newcombe_wilson_interval,
    )

    assert calculate_newcombe_wilson_interval(0, 0, 0, 0) == (-1.0, 1.0)
    assert calculate_fisher_exact_less(0, 0, 10, 10) == 1.0

    # Identical proportions span zero in Newcombe-Wilson CI and have high p-value
    lo, hi = calculate_newcombe_wilson_interval(8, 10, 8, 10, confidence=0.95)
    assert lo < 0 < hi
    assert calculate_fisher_exact_less(8, 10, 8, 10) > 0.5

    # One-sided Fisher p-value decreases monotonically as monitor passes decrease
    p_3 = calculate_fisher_exact_less(3, 3, 10, 10)
    p_2 = calculate_fisher_exact_less(2, 3, 10, 10)
    p_1 = calculate_fisher_exact_less(1, 3, 10, 10)
    p_0 = calculate_fisher_exact_less(0, 3, 10, 10)
    assert p_3 > p_2 > p_1 > p_0
    assert p_2 > 0.025
    assert p_0 <= 0.025


def test_stable_assertions_with_one_flaky_assertion_not_false_drift(tmp_path: Path, monkeypatch):
    """Multi-assertion case with one 80% flaky assertion must not inflate baseline CI."""
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.models import Config
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "multi",
                    "prompt": "p.txt",
                    "assertions": [
                        {"type": "contains", "name": "a1", "value": "core"},
                        {"type": "contains", "name": "a2", "value": "core"},
                        {"type": "not_contains", "name": "a3", "value": "forbidden"},
                        {"type": "min_length", "name": "a4", "value": 4},
                        {"type": "max_length", "name": "flaky", "value": 10},
                    ],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    # Baseline: 10 samples where 4 assertions pass 10/10 and "flaky" passes 8/10.
    # Previously, aggregate assertion rate was 48/50 (96%, lower CI ~86.5%) vs
    # 8/10 probe pass rate (80%) -> guaranteed false drift alarm!
    baseline_outputs = ["core ok"] * 8 + ["core too long output"] * 2
    # Monitor: exact same stationary behavior (8/10 pass, 2/10 fail "flaky").
    monitor_outputs = ["core ok"] * 8 + ["core too long output"] * 2
    it = iter(baseline_outputs + monitor_outputs)

    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output=next(it), latency_ms=5.0, model="echo", provider="mock"
        ),
    )

    runs = [run_suite(config, cfg_path).tests[0] for _ in range(10)]
    from promptdrift.models import RegressionReport

    primary_rep = RegressionReport(provider="mock", model="echo", tests=[runs[0]])
    write_baseline(
        tmp_path / config.baseline.path,
        primary_rep,
        runs_by_test={"multi": runs},
        tests_by_id={"multi": config.tests[0]},
    )

    report = monitor_suite(config, cfg_path, samples=10, persist_snapshot=False)
    assert report.tests[0].diagnosis == "stable"
    assert report.tests[0].status == "PASS"
    assert report.exit_code == 0
    assert "8/10 (80.0%)" in " ".join(report.tests[0].evidence)


def test_stationary_perfect_baseline_tolerates_single_intermittent_failure(
    tmp_path: Path, monkeypatch
):
    """A 10/10 calibrated baseline must not treat 1 intermittent failure in 3 probes as drift."""
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.models import Config
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "policy",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    outputs = iter(["30 days"] * 10 + ["30 days", "30 days", "no refund"])
    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output=next(outputs), latency_ms=5.0, model="echo", provider="mock"
        ),
    )

    from promptdrift.models import RegressionReport

    runs = [run_suite(config, cfg_path).tests[0] for _ in range(10)]
    primary = RegressionReport(provider="mock", model="echo", tests=[runs[0]])
    write_baseline(
        tmp_path / config.baseline.path,
        primary,
        runs_by_test={"policy": runs},
        tests_by_id={"policy": config.tests[0]},
    )

    report = monitor_suite(config, cfg_path, samples=3, persist_snapshot=False)
    assert report.tests[0].diagnosis == "stable"
    assert report.tests[0].status == "PASS"
    assert report.exit_code == 0


def test_repeated_unchanged_observations_remain_stable(tmp_path: Path, monkeypatch):
    """Repeated monitoring runs on an unchanged provider remain stable."""
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.models import Config
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "policy",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output="30 days", latency_ms=5.0, model="echo", provider="mock"
        ),
    )
    runs = [run_suite(config, cfg_path).tests[0] for _ in range(6)]
    primary = run_suite(config, cfg_path)
    write_baseline(
        tmp_path / config.baseline.path,
        primary,
        runs_by_test={"policy": runs},
        tests_by_id={"policy": config.tests[0]},
    )

    for _ in range(3):
        report = monitor_suite(config, cfg_path, samples=3, persist_snapshot=False)
        assert report.tests[0].diagnosis == "stable"
        assert report.tests[0].status == "PASS"


def test_small_sample_sizes_produce_insufficient_evidence():
    """Very small calibration or monitoring samples must not confirm drift."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    # 1) Too few calibration samples (3 < 5), even when all 3 monitor probes fail
    small_dist = BaselineDistribution(
        samples=3,
        pass_rates={"contains": 1.0},
        assertion_counts={"contains": {"pass": 3, "fail": 0}},
        behavioral_passes=3,
        behavioral_samples=3,
        output_hashes=["h1"],
    )
    old_small = BaselineTest(
        output_hash="h1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=small_dist,
    )
    diag, summary, evidence = _diagnose(
        old_small,
        prov,
        samples=3,
        failures=3,
        behavioral_failures=3,
        errors=0,
        changes=1,
        warnings=0,
        response_signals=set(),
    )
    assert diag == "insufficient_evidence"
    assert "too small" in summary.lower()

    # 2) Sufficient calibration samples (10) but single monitoring sample (1 < 2)
    large_dist = BaselineDistribution(
        samples=10,
        pass_rates={"contains": 1.0},
        assertion_counts={"contains": {"pass": 10, "fail": 0}},
        behavioral_passes=10,
        behavioral_samples=10,
        output_hashes=["h1"],
    )
    old_large = BaselineTest(
        output_hash="h1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=large_dist,
    )
    diag_one, _, _ = _diagnose(
        old_large,
        prov,
        samples=1,
        failures=1,
        behavioral_failures=1,
        errors=0,
        changes=1,
        warnings=0,
        response_signals=set(),
    )
    assert diag_one == "insufficient_evidence"


def test_sustained_failure_rate_shift_detected():
    """Sustained degradation relative to noisy calibrated baseline triggers drift."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    dist = BaselineDistribution(
        samples=10,
        pass_rates={"contains": 0.8},
        assertion_counts={"contains": {"pass": 8, "fail": 2}},
        behavioral_passes=8,
        behavioral_samples=10,
        output_hashes=["h1"],
    )
    old = BaselineTest(
        output_hash="h1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=dist,
    )
    # Shift from 80% (8/10) to 20% (2/10) -> statistically significant drift
    diag, _, evidence = _diagnose(
        old,
        prov,
        samples=10,
        failures=8,
        behavioral_failures=8,
        errors=0,
        changes=0,
        warnings=0,
        response_signals=set(),
    )
    assert diag == "observed_model_drift"
    assert any("Fisher one-sided" in item for item in evidence)


def test_operational_failures_separate_from_calibrated_behavioral_drift():
    """Operational failures must not be reported as model drift or masked as stable."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    dist = BaselineDistribution(
        samples=10,
        pass_rates={"contains": 0.8},
        assertion_counts={"contains": {"pass": 8, "fail": 2}},
        behavioral_passes=8,
        behavioral_samples=10,
        output_hashes=["h1"],
    )
    old = BaselineTest(
        output_hash="h1",
        provenance=prov,
        status="PASS",
        assertions={"contains": True},
        metrics={"latency_ms": 100},
        distribution=dist,
    )
    diag, _, _ = _diagnose(
        old,
        prov,
        samples=3,
        failures=2,
        behavioral_failures=1,
        operational_failures=1,
        errors=0,
        changes=0,
        warnings=0,
        response_signals=set(),
    )
    assert diag == "insufficient_evidence"


def test_incomplete_or_incompatible_calibration_data_handled_safely():
    """Corrupt, empty, or ambiguous calibration data falls back safely without crashing."""
    prov = Provenance(
        input_hash="h_in",
        configuration_hash="h_conf",
        contract_hash="h_cont",
        provider_hash="h_prov",
        engine_version="0.4.0",
    )
    bad_dists = [
        # Empty assertion counts and no behavioral_passes
        BaselineDistribution(samples=10, assertion_counts={}),
        # Out-of-bounds behavioral_passes > behavioral_samples
        BaselineDistribution(
            samples=10,
            assertion_counts={"contains": {"pass": 10, "fail": 0}},
            behavioral_passes=12,
            behavioral_samples=10,
        ),
        # Partial behavioral_passes without behavioral_samples
        BaselineDistribution(
            samples=10,
            assertion_counts={"contains": {"pass": 10, "fail": 0}},
            behavioral_passes=10,
            behavioral_samples=None,
        ),
        # Legacy multi-assertion distribution where 2 assertions failed (joint rate unidentifiable)
        BaselineDistribution(
            samples=10,
            assertion_counts={
                "a1": {"pass": 8, "fail": 2},
                "a2": {"pass": 7, "fail": 3},
            },
        ),
    ]
    for bad_dist in bad_dists:
        old = BaselineTest(
            output_hash="h1",
            provenance=prov,
            status="PASS",
            assertions={"contains": True},
            metrics={"latency_ms": 100},
            distribution=bad_dist,
        )
        diag, _, evidence = _diagnose(
            old,
            prov,
            samples=3,
            failures=2,
            behavioral_failures=2,
            errors=0,
            changes=0,
            warnings=0,
            response_signals=set(),
        )
        assert diag == "insufficient_evidence"
        assert any("incomplete or incompatible" in item.lower() for item in evidence)


def test_controlled_simulation_stationary_noisy_and_shifted_providers(tmp_path: Path, monkeypatch):
    """Seeded simulation comparing stationary, stochastic, and drifted multi-assertion suites."""
    import json
    import random

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.models import Config
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "sim",
                    "prompt": "p.txt",
                    "assertions": [
                        {"type": "contains", "name": "a1", "value": "ok"},
                        {"type": "not_contains", "name": "a2", "value": "error"},
                        {"type": "min_length", "name": "a3", "value": 2},
                        {"type": "max_length", "name": "flaky", "value": 10},
                    ],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    from promptdrift.models import RegressionReport

    rng = random.Random(2026)

    def run_scenario(p_base: float, p_mon: float, trials: int = 30) -> dict[str, int]:
        counts: dict[str, int] = {}
        for _ in range(trials):
            base_outs = ["ok" if rng.random() < p_base else "ok toolongoutput" for _ in range(10)]
            # Ensure sample 0 is passing so baseline reflects a healthy accepted case
            base_outs[0] = "ok"
            mon_outs = ["ok" if rng.random() < p_mon else "ok toolongoutput" for _ in range(10)]
            it = iter(base_outs + mon_outs)
            monkeypatch.setattr(
                MockProvider,
                "complete",
                lambda self, prompt, **kwargs: ModelResponse(
                    output=next(it), latency_ms=1.0, model="echo", provider="mock"
                ),
            )
            runs = [run_suite(config, cfg_path).tests[0] for _ in range(10)]
            primary = RegressionReport(provider="mock", model="echo", tests=[runs[0]])
            write_baseline(
                tmp_path / config.baseline.path,
                primary,
                force=True,
                runs_by_test={"sim": runs},
                tests_by_id={"sim": config.tests[0]},
            )
            report = monitor_suite(config, cfg_path, samples=10, persist_snapshot=False)
            diag = report.tests[0].diagnosis
            counts[diag] = counts.get(diag, 0) + 1
        return counts

    stationary_counts = run_scenario(1.0, 1.0, trials=10)
    assert stationary_counts == {"stable": 10}

    noisy_counts = run_scenario(0.85, 0.85, trials=30)
    assert noisy_counts.get("observed_model_drift", 0) <= 2

    shifted_counts = run_scenario(0.90, 0.15, trials=30)
    assert shifted_counts.get("observed_model_drift", 0) >= 24


def test_legacy_baseline_reconstruction_identifier_semantics(tmp_path: Path, monkeypatch):
    """Legacy reconstruction must not assume EvaluationResult.assertion == Assertion.label."""
    import hashlib
    import json

    from promptdrift.engine.baseline import load_baseline, resolve_calibrated_probe_stats
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.provenance import fingerprint
    from promptdrift.models import Config
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "legacy-id-semantics",
                    "prompt": "p.txt",
                    "assertions": [
                        {"type": "contains", "name": "refund_policy_label", "value": "30 days"},
                        {"type": "latency_ms", "name": "sla_budget", "value": 500},
                    ],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    # Legacy v3 baseline where assertion_counts uses EvaluationResult.assertion ("contains",
    # distinct from Assertion.label "refund_policy_label") and a custom-named operational
    # assertion ("sla_budget"), with behavioral_passes/behavioral_samples absent (None).
    prov = fingerprint(config, config.tests[0], "prompt")
    legacy_dist = BaselineDistribution(
        samples=10,
        pass_rates={"contains": 0.8, "sla_budget": 0.5},
        assertion_counts={
            "contains": {"pass": 8, "fail": 2},
            "sla_budget": {"pass": 5, "fail": 5},
        },
        output_hashes=[hashlib.sha256(b"30 days").hexdigest()],
    )
    baseline = Baseline(
        schema_version=3,
        promptdrift_version="0.4.0",
        generated_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
        provider={"type": "mock", "model": "echo"},
        tests={
            "legacy-id-semantics": BaselineTest(
                output_hash=hashlib.sha256(b"30 days").hexdigest(),
                provenance=prov,
                status="PASS",
                assertions={"contains": True, "sla_budget": True},
                metrics={"latency_ms": 10.0},
                distribution=legacy_dist,
            )
        },
    )
    baseline_path = tmp_path / config.baseline.path
    baseline_path.write_text(baseline.model_dump_json(indent=2), encoding="utf-8")
    assert load_baseline(baseline_path).tests["legacy-id-semantics"].distribution is not None

    # Also verify resolve_calibrated_probe_stats directly: an explicitly behavioral
    # assertion named "latency_ms" is preserved when no operational assertion declares it,
    # while an explicit collision is rejected conservatively.
    passes, total, issue = resolve_calibrated_probe_stats(
        BaselineDistribution(
            samples=10,
            assertion_counts={"latency_ms": {"pass": 8, "fail": 2}},
        ),
        behavioral_assertion_names={"latency_ms"},
        operational_assertion_names=set(),
    )
    assert (passes, total, issue) == (8, 10, None)

    c_passes, c_total, c_issue = resolve_calibrated_probe_stats(
        BaselineDistribution(
            samples=10,
            assertion_counts={"latency_ms": {"pass": 8, "fail": 2}},
        ),
        behavioral_assertion_names={"latency_ms"},
        operational_assertion_names={"latency_ms"},
    )
    assert c_passes is None and c_total is None and c_issue is not None and "colliding" in c_issue

    # Stationary monitoring (8/10 behavioral pass, fast latency) must reconstruct 8/10
    # from "contains" while excluding "sla_budget", and triage as stable.
    mon_outs = iter(["30 days"] * 8 + ["denied"] * 2)
    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output=next(mon_outs), latency_ms=10.0, model="echo", provider="mock"
        ),
    )
    report = monitor_suite(config, cfg_path, samples=10, persist_snapshot=False)
    case = report.tests[0]
    assert case.diagnosis == "stable"
    assert case.status == "PASS"
    assert "8/10 (80.0%)" in " ".join(case.evidence)


def test_provider_errors_all_failed_handled_conservatively(tmp_path: Path, monkeypatch):
    """When all monitoring probes raise ProviderError, completed_samples == 0 is safe."""
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.errors import ProviderError
    from promptdrift.models import Config, RegressionReport
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "policy",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output="30 days", latency_ms=1.0, model="echo", provider="mock"
        ),
    )
    runs = [run_suite(config, cfg_path).tests[0] for _ in range(6)]
    primary = RegressionReport(provider="mock", model="echo", tests=[runs[0]])
    write_baseline(
        tmp_path / config.baseline.path,
        primary,
        runs_by_test={"policy": runs},
        tests_by_id={"policy": config.tests[0]},
    )

    def fail_provider(self, prompt, **kwargs):
        raise ProviderError("upstream outage")

    monkeypatch.setattr(MockProvider, "complete", fail_provider)
    report = monitor_suite(config, cfg_path, samples=4, persist_snapshot=False)
    case = report.tests[0]
    assert case.diagnosis == "provider_error"
    assert case.status == "ERROR"
    assert report.exit_code == 3
    assert case.provider_errors == 4
    assert case.failures == 0
    assert "0/4 probes completed" in case.evidence[0]
    assert any("0 completed probes available" in item for item in case.evidence)

    # Zero completed samples in _diagnose even without errors must not divide by zero
    diag_zero, _, _ = _diagnose(
        None,
        primary.tests[0].provenance,
        samples=0,
        failures=0,
        behavioral_failures=0,
        errors=0,
        changes=0,
        warnings=0,
        response_signals=set(),
    )
    assert diag_zero == "insufficient_evidence"


def test_provider_errors_mixed_with_probes_do_not_inflate_pass_rate_or_drift(
    tmp_path: Path, monkeypatch
):
    """Provider errors must use completed_samples denominator and never trigger false drift."""
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.errors import ProviderError
    from promptdrift.models import Config, RegressionReport
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "policy",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output="30 days", latency_ms=1.0, model="echo", provider="mock"
        ),
    )
    runs = [run_suite(config, cfg_path).tests[0] for _ in range(10)]
    primary = RegressionReport(provider="mock", model="echo", tests=[runs[0]])
    write_baseline(
        tmp_path / config.baseline.path,
        primary,
        runs_by_test={"policy": runs},
        tests_by_id={"policy": config.tests[0]},
    )

    def bind_sequence(items):
        it = iter(items)

        def complete(self, prompt, **kwargs):
            val = next(it)
            if isinstance(val, Exception):
                raise val
            return ModelResponse(output=val, latency_ms=1.0, model="echo", provider="mock")

        monkeypatch.setattr(MockProvider, "complete", complete)

    # 1) Mixture of provider errors and successful probes: 3/3 completed (100.0%), not 3/5
    bind_sequence(["30 days", ProviderError("err1"), "30 days", ProviderError("err2"), "30 days"])
    r_ok = monitor_suite(config, cfg_path, samples=5, persist_snapshot=False)
    c_ok = r_ok.tests[0]
    assert c_ok.diagnosis == "provider_error"
    assert c_ok.status == "ERROR"
    assert c_ok.provider_errors == 2
    assert "3/5 probes completed" in c_ok.evidence[0]
    assert any("3/3 (100.0%)" in item for item in c_ok.evidence)

    # 2) Errors + 1 pass + 1 fail: pass rate is 1/2 (50.0%), NOT inflated to 4/5 (80.0%),
    # and errors do not cause false observed_model_drift.
    bind_sequence(
        ["30 days", ProviderError("e1"), "denied", ProviderError("e2"), ProviderError("e3")]
    )
    r_mix = monitor_suite(config, cfg_path, samples=5, persist_snapshot=False)
    c_mix = r_mix.tests[0]
    assert c_mix.diagnosis == "provider_error"
    assert c_mix.diagnosis != "observed_model_drift"
    assert c_mix.provider_errors == 3
    assert c_mix.failures == 1
    assert any("1/2 (50.0%)" in item for item in c_mix.evidence)

    # 3) Insufficient completed samples due to provider errors (1 completed < 2 minimum)
    bind_sequence([ProviderError("e1"), ProviderError("e2"), "30 days"])
    r_low = monitor_suite(config, cfg_path, samples=3, persist_snapshot=False)
    c_low = r_low.tests[0]
    assert c_low.diagnosis == "provider_error"
    assert any("below minimum" in item.lower() for item in c_low.evidence)

    # 4) Genuine behavioral drift remains functional when probes complete cleanly
    bind_sequence(["denied", "denied", "denied"])
    r_drift = monitor_suite(config, cfg_path, samples=3, persist_snapshot=False)
    assert r_drift.tests[0].diagnosis == "observed_model_drift"
    assert r_drift.tests[0].status == "FAIL"
    assert r_drift.exit_code == 1


def test_provider_errors_do_not_mask_statistically_significant_drift(tmp_path: Path, monkeypatch):
    """Statistically significant drift across completed probes must surface despite errors."""
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.errors import ProviderError
    from promptdrift.models import Config, RegressionReport
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "policy",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output="30 days", latency_ms=1.0, model="echo", provider="mock"
        ),
    )
    runs = [run_suite(config, cfg_path).tests[0] for _ in range(10)]
    primary = RegressionReport(provider="mock", model="echo", tests=[runs[0]])
    write_baseline(
        tmp_path / config.baseline.path,
        primary,
        runs_by_test={"policy": runs},
        tests_by_id={"policy": config.tests[0]},
    )

    def bind_sequence(items):
        it = iter(items)

        def complete(self, prompt, **kwargs):
            val = next(it)
            if isinstance(val, Exception):
                raise val
            return ModelResponse(output=val, latency_ms=1.0, model="echo", provider="mock")

        monkeypatch.setattr(MockProvider, "complete", complete)

    # 10 requested: 2 provider errors, 8 completed, 6 behavioral failures (2/8 pass rate).
    # Fisher one-sided p vs 10/10 baseline is ~0.0020 <= 0.025 -> observed_model_drift.
    bind_sequence(["denied"] * 6 + ["30 days"] * 2 + [ProviderError("err1"), ProviderError("err2")])
    drift_report = monitor_suite(config, cfg_path, samples=10, persist_snapshot=False)
    drift_case = drift_report.tests[0]
    assert drift_case.diagnosis == "observed_model_drift"
    assert drift_case.status == "ERROR"
    assert drift_report.exit_code == 3
    assert drift_case.samples == 10
    assert drift_case.provider_errors == 2
    assert drift_case.failures == 6
    joined = " ".join(drift_case.evidence)
    assert "8/10 probes completed" in drift_case.evidence[0]
    assert "2/8 (25.0%)" in joined
    assert "Fisher one-sided p=" in joined
    assert "2/10 probes had provider errors" in joined

    # 10 requested: 2 provider errors, 8 completed, 1 behavioral failure (7/8 pass rate).
    # Not statistically significant -> preserve provider_error with completed stats in evidence.
    bind_sequence(["30 days"] * 7 + ["denied"] + [ProviderError("err1"), ProviderError("err2")])
    non_drift_report = monitor_suite(config, cfg_path, samples=10, persist_snapshot=False)
    non_drift_case = non_drift_report.tests[0]
    assert non_drift_case.diagnosis == "provider_error"
    assert non_drift_case.status == "ERROR"
    assert non_drift_report.exit_code == 3
    assert "7/8 (87.5%)" in " ".join(non_drift_case.evidence)

    # 10 requested: 9 provider errors, 1 completed failing probe -> insufficient completed samples.
    bind_sequence(["denied"] + [ProviderError("err")] * 9)
    low_report = monitor_suite(config, cfg_path, samples=10, persist_snapshot=False)
    low_case = low_report.tests[0]
    assert low_case.diagnosis == "provider_error"
    assert low_case.status == "ERROR"
    assert low_report.exit_code == 3
    assert any("below minimum" in item.lower() for item in low_case.evidence)


def test_legacy_custom_warning_operational_overlap_and_ambiguous_identifiers(
    tmp_path: Path, monkeypatch
):
    """Legacy reconstruction excludes custom warnings/operational and rejects ambiguous keys."""
    import hashlib
    import json

    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.provenance import fingerprint
    from promptdrift.models import Config
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    def make_env(assertions_cfg, dist_counts, test_assertions_map, thresholds=None):
        cfg = Config.model_validate(
            {
                "provider": {"type": "mock", "model": "echo"},
                "tests": [
                    {
                        "id": "case",
                        "prompt": "p.txt",
                        "assertions": assertions_cfg,
                        **({"thresholds": thresholds} if thresholds else {}),
                    }
                ],
            }
        )
        (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
        cfg_path = tmp_path / "promptdrift.yaml"
        cfg_path.write_text(json.dumps(cfg.model_dump(mode="json")), encoding="utf-8")
        prov = fingerprint(cfg, cfg.tests[0], "prompt")
        legacy_dist = BaselineDistribution(
            samples=10,
            assertion_counts=dist_counts,
            output_hashes=[hashlib.sha256(b"30 days").hexdigest()],
        )
        baseline = Baseline(
            schema_version=3,
            promptdrift_version="0.4.0",
            generated_at="2026-01-01T00:00:00Z",  # type: ignore[arg-type]
            provider={"type": "mock", "model": "echo"},
            tests={
                "case": BaselineTest(
                    output_hash=hashlib.sha256(b"30 days").hexdigest(),
                    provenance=prov,
                    status="PASS",
                    assertions=test_assertions_map,
                    metrics={"latency_ms": 10.0},
                    distribution=legacy_dist,
                )
            },
        )
        (tmp_path / cfg.baseline.path).write_text(
            baseline.model_dump_json(indent=2), encoding="utf-8"
        )
        return cfg, cfg_path

    def bind_outputs(outs):
        it = iter(outs)
        monkeypatch.setattr(
            MockProvider,
            "complete",
            lambda self, prompt, **kwargs: ModelResponse(
                output=next(it), latency_ms=10.0, model="echo", provider="mock"
            ),
        )

    # 1) Custom-named warning + custom-named operational excluded cleanly; 8/10 stationary -> stable
    cfg1, p1 = make_env(
        [
            {"type": "contains", "value": "30 days"},
            {"type": "not_contains", "name": "tone_warning", "value": "sorry", "severity": "warn"},
            {"type": "latency_ms", "name": "sla_budget", "value": 500},
        ],
        {
            "contains": {"pass": 8, "fail": 2},
            "tone_warning": {"pass": 3, "fail": 7},
            "sla_budget": {"pass": 4, "fail": 6},
        },
        {"contains": True, "tone_warning": True, "sla_budget": True},
    )
    bind_outputs(["30 days"] * 8 + ["denied"] * 2)
    r1 = monitor_suite(cfg1, p1, samples=10, persist_snapshot=False)
    assert r1.tests[0].diagnosis == "stable"
    assert r1.tests[0].status == "PASS"

    # 2) Behavioral assertion named "latency_ms" (no operational latency assertion/threshold)
    # is preserved as behavioral, not discarded as operational.
    cfg2, p2 = make_env(
        [{"type": "contains", "name": "latency_ms", "value": "30 days"}],
        {"latency_ms": {"pass": 8, "fail": 2}},
        {"latency_ms": True},
    )
    bind_outputs(["30 days"] * 8 + ["denied"] * 2)
    r2 = monitor_suite(cfg2, p2, samples=10, persist_snapshot=False)
    assert r2.tests[0].diagnosis == "stable"
    assert "8/10 (80.0%)" in " ".join(r2.tests[0].evidence)

    # 3) Unmapped legacy identifier cannot be confidently classified -> insufficient_evidence
    cfg3, p3 = make_env(
        [{"type": "contains", "value": "30 days"}],
        {
            "contains": {"pass": 10, "fail": 0},
            "mystery_legacy_eval": {"pass": 6, "fail": 4},
        },
        {"contains": True},
    )
    bind_outputs(["denied"] * 3)
    r3 = monitor_suite(cfg3, p3, samples=3, persist_snapshot=False)
    assert r3.tests[0].diagnosis == "insufficient_evidence"
    assert any("unmapped identifier" in item.lower() for item in r3.tests[0].evidence)

    # 4) Colliding behavioral & threshold identifier ("latency_ms") -> insufficient_evidence
    cfg4, p4 = make_env(
        [{"type": "contains", "name": "latency_ms", "value": "30 days"}],
        {"latency_ms": {"pass": 8, "fail": 2}},
        {"latency_ms": True},
        thresholds={"latency_ms": 500},
    )
    bind_outputs(["denied"] * 3)
    r4 = monitor_suite(cfg4, p4, samples=3, persist_snapshot=False)
    assert r4.tests[0].diagnosis == "insufficient_evidence"
    assert any("colliding identifier" in item.lower() for item in r4.tests[0].evidence)

    # 5) Type shared across fail & warn assertions with legacy type key -> insufficient_evidence
    cfg5, p5 = make_env(
        [
            {"type": "contains", "name": "required_fail", "value": "30 days", "severity": "fail"},
            {"type": "contains", "name": "advisory_warn", "value": "please", "severity": "warn"},
        ],
        {"contains": {"pass": 8, "fail": 2}},
        {"contains": True},
    )
    bind_outputs(["denied"] * 3)
    r5 = monitor_suite(cfg5, p5, samples=3, persist_snapshot=False)
    assert r5.tests[0].diagnosis == "insufficient_evidence"

    # 6) Same custom label shared across fail & warn assertions -> insufficient_evidence
    cfg6, p6 = make_env(
        [
            {"type": "contains", "name": "shared_check", "value": "30 days", "severity": "fail"},
            {"type": "not_contains", "name": "shared_check", "value": "bad", "severity": "warn"},
        ],
        {"shared_check": {"pass": 8, "fail": 2}},
        {"shared_check": True},
    )
    bind_outputs(["denied"] * 3)
    r6 = monitor_suite(cfg6, p6, samples=3, persist_snapshot=False)
    assert r6.tests[0].diagnosis == "insufficient_evidence"
    assert any("colliding identifier" in item.lower() for item in r6.tests[0].evidence)

    # 7) Legacy assertion_counts containing both custom label and type alias -> insufficient_evidence
    cfg7, p7 = make_env(
        [{"type": "contains", "name": "refund_label", "value": "30 days", "severity": "fail"}],
        {"refund_label": {"pass": 10, "fail": 0}, "contains": {"pass": 8, "fail": 2}},
        {"refund_label": True},
    )
    bind_outputs(["denied"] * 3)
    r7 = monitor_suite(cfg7, p7, samples=3, persist_snapshot=False)
    assert r7.tests[0].diagnosis == "insufficient_evidence"
    assert any("colliding identifier" in item.lower() for item in r7.tests[0].evidence)


def test_uncalibrated_heuristic_and_exit_code_status_coherence(tmp_path: Path, monkeypatch):
    """Verify uncalibrated heuristic cases and Action/CLI status & exit-code coherence."""
    import importlib.util
    import json

    from promptdrift.engine.baseline import write_baseline
    from promptdrift.engine.monitor import monitor_suite
    from promptdrift.engine.runner import run_suite
    from promptdrift.errors import ProviderError
    from promptdrift.models import Config, RegressionReport
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.mock import MockProvider

    config = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "policy",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                }
            ],
        }
    )
    (tmp_path / "p.txt").write_text("prompt", encoding="utf-8")
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output="30 days", latency_ms=1.0, model="echo", provider="mock"
        ),
    )
    write_baseline(tmp_path / config.baseline.path, run_suite(config, cfg_path))

    def bind_sequence(items):
        it = iter(items)

        def complete(self, prompt, **kwargs):
            val = next(it)
            if isinstance(val, Exception):
                raise val
            return ModelResponse(output=val, latency_ms=1.0, model="echo", provider="mock")

        monkeypatch.setattr(MockProvider, "complete", complete)

    # 1) Two completed probes, both failing, without calibration -> uncalibrated heuristic drift
    bind_sequence(["denied", "denied"])
    r_two = monitor_suite(config, cfg_path, samples=2, persist_snapshot=False)
    assert r_two.tests[0].diagnosis == "observed_model_drift"
    assert r_two.tests[0].status == "FAIL"
    assert r_two.exit_code == 1

    # 2) More completed probes with mixed outcomes (3 fail, 1 pass), without calibration -> stochastic_behavior
    bind_sequence(["denied", "30 days", "denied", "denied"])
    r_mixed = monitor_suite(config, cfg_path, samples=4, persist_snapshot=False)
    assert r_mixed.tests[0].diagnosis == "stochastic_behavior"
    assert r_mixed.tests[0].status == "FAIL"
    assert r_mixed.exit_code == 1

    # 3) Provider errors alongside all completed probes failing (>=2 completed) -> drift diagnosis + ERROR status
    bind_sequence(["denied", ProviderError("timeout"), "denied"])
    r_err_fail = monitor_suite(config, cfg_path, samples=3, persist_snapshot=False)
    assert r_err_fail.tests[0].diagnosis == "observed_model_drift"
    assert r_err_fail.tests[0].status == "ERROR"
    assert r_err_fail.exit_code == 3
    assert "2/3 probes completed" in r_err_fail.tests[0].evidence[0]

    # 4) Multi-case report with calibrated drift+errors, operational failure, and stable case
    # remains coherent across MonitorReport, CLI exit code, and Action validate_report().
    multi_cfg = Config.model_validate(
        {
            "provider": {"type": "mock", "model": "echo"},
            "tests": [
                {
                    "id": "stable_case",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                },
                {
                    "id": "drift_with_err",
                    "prompt": "p.txt",
                    "assertions": [{"type": "contains", "value": "30 days"}],
                },
                {
                    "id": "op_fail",
                    "prompt": "p.txt",
                    "assertions": [
                        {"type": "contains", "value": "30 days"},
                        {"type": "latency_ms", "value": 5.0},
                    ],
                },
            ],
        }
    )
    cfg_path.write_text(json.dumps(multi_cfg.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(
        MockProvider,
        "complete",
        lambda self, prompt, **kwargs: ModelResponse(
            output="30 days", latency_ms=1.0, model="echo", provider="mock"
        ),
    )
    runs_by_test = {t.id: [] for t in multi_cfg.tests}
    for _ in range(10):
        rep = run_suite(multi_cfg, cfg_path)
        for tr in rep.tests:
            runs_by_test[tr.test_id].append(tr)
    primary = RegressionReport(
        provider="mock",
        model="echo",
        tests=[runs_by_test[t.id][0] for t in multi_cfg.tests],
    )
    write_baseline(
        tmp_path / multi_cfg.baseline.path,
        primary,
        force=True,
        runs_by_test=runs_by_test,
        tests_by_id={t.id: t for t in multi_cfg.tests},
    )

    # Sequence per case (samples=8):
    # - stable_case: 8 passes (latency 1ms)
    # - drift_with_err: 2 provider errors + 6 behavioral failures (p < 0.025)
    # - op_fail: 8 behavioral passes with latency 50ms (> 5ms operational limit)
    seq = iter(
        [("30 days", 1.0)] * 8
        + [ProviderError("e1"), ProviderError("e2")]
        + [("denied", 1.0)] * 6
        + [("30 days", 50.0)] * 8
    )

    def complete_multi(self, prompt, **kwargs):
        val = next(seq)
        if isinstance(val, Exception):
            raise val
        text, lat = val
        return ModelResponse(output=text, latency_ms=lat, model="echo", provider="mock")

    monkeypatch.setattr(MockProvider, "complete", complete_multi)
    cli_res = runner.invoke(app, ["monitor", "-c", str(cfg_path), "--samples", "8", "--json"])
    assert cli_res.exit_code == 3
    payload = json.loads(cli_res.output)
    assert payload["counts"] == {"PASS": 1, "WARN": 0, "FAIL": 1, "ERROR": 1}
    assert payload["diagnosis_counts"] == {
        "stable": 1,
        "observed_model_drift": 1,
        "insufficient_evidence": 1,
    }

    action_spec = importlib.util.spec_from_file_location(
        "action_runner", Path(__file__).resolve().parents[2] / "action" / "run.py"
    )
    action_mod = importlib.util.module_from_spec(action_spec)
    assert action_spec is not None and action_spec.loader is not None
    action_spec.loader.exec_module(action_mod)
    validated = action_mod.validate_report(payload, "monitor", cli_res.exit_code, 8)
    assert validated["counts"] == {"PASS": 1, "WARN": 0, "FAIL": 1, "ERROR": 1}
    assert validated["diagnosis_counts"]["observed_model_drift"] == 1


@pytest.fixture
def calibrated_suite(tmp_path: Path):
    fixture = Path(__file__).parents[1] / "fixtures" / "selective_accept.yaml"
    config = tmp_path / "promptdrift.yaml"
    config.write_bytes(fixture.read_bytes())
    (tmp_path / "prompt.txt").write_text("ok")
    args = ["--config", str(config)]
    result = runner.invoke(app, ["baseline", *args, "--samples", "3"])
    assert result.exit_code == 0, result.output
    return config, tmp_path / "baseline.json"


def test_accept_new_failure_requires_override(calibrated_suite):
    config, path = calibrated_suite
    before = path.read_bytes()
    with config.open("a") as suite:
        suite.write("""
  - id: new-failure
    prompt: prompt.txt
    assertions:
      - type: contains
        value: missing
""")

    args = ["accept", "--force", "--config", str(config)]
    blocked = runner.invoke(app, args)
    assert blocked.exit_code != 0
    assert "--accept-regressions" in blocked.output
    assert "new-failure" in blocked.output
    assert path.read_bytes() == before

    selected = runner.invoke(app, [*args, "--scenario", "test-echo"])
    assert selected.exit_code == 0, selected.output
    assert "new-failure" not in Baseline.model_validate_json(path.read_bytes()).tests

    accepted = runner.invoke(app, [*args, "--accept-regressions"])
    assert accepted.exit_code == 0, accepted.output
    assert Baseline.model_validate_json(path.read_bytes()).tests["new-failure"].status == "FAIL"


def test_accept_preserves_unchanged_calibration(calibrated_suite):
    config, path = calibrated_suite
    original = Baseline.model_validate_json(path.read_bytes()).tests["test-echo"]
    assert original.distribution.samples == 3
    result = runner.invoke(app, ["accept", "--force", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert Baseline.model_validate_json(path.read_bytes()).tests["test-echo"] == original


def test_accept_changed_calibration_requires_resampling(calibrated_suite):
    config, path = calibrated_suite
    before = path.read_bytes()
    (config.parent / "prompt.txt").write_text("still ok")
    result = runner.invoke(app, ["accept", "--force", "--config", str(config), "--changed"])
    assert result.exit_code != 0
    assert "--samples" in result.output
    assert "test-echo" in result.output
    assert path.read_bytes() == before
