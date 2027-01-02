"""Execute paired contracts without modifying baselines or retaining raw content."""

from __future__ import annotations

from pathlib import Path

from promptdrift.engine.provenance import digest, fingerprint, strip_credentials, with_response
from promptdrift.engine.runner import evaluate_response
from promptdrift.errors import (
    ConfigError,
    EvaluationError,
    ProviderBudgetExceededError,
    ProviderError,
)
from promptdrift.models import Config, TestCase
from promptdrift.models.experiment import (
    ArmResult,
    ArmSettings,
    AssertionChange,
    AssertionOutcome,
    AssertionStatus,
    ExperimentArm,
    ExperimentConfig,
    ExperimentReport,
    MetricDeltas,
    PairResult,
)
from promptdrift.models.provenance import Provenance
from promptdrift.models.result import EvaluationResult, ModelResponse
from promptdrift.providers import RequestBudget, create_provider
from promptdrift.templates import render_prompt, render_prompt_text


def _arm_config(suite: Config, arm: ExperimentArm) -> Config:
    return suite.model_copy(
        deep=True,
        update={
            "provider": arm.provider.model_copy(deep=True),
            "defaults": (arm.defaults or suite.defaults).model_copy(deep=True),
        },
    )


def _settings(config: Config) -> ArmSettings:
    provider = config.provider
    return ArmSettings(
        provider=provider.type,
        model=strip_credentials(provider.model),
        endpoint_hash=digest(provider.base_url) if provider.base_url is not None else None,
        system_hash=digest(provider.system) if provider.system is not None else None,
        credential_env_hash=digest(provider.api_key_env) if provider.api_key_env else None,
        defaults=config.defaults,
        resilience=provider.resilience,
    )


def _outcome(result: EvaluationResult) -> AssertionStatus:
    if result.passed:
        return "PASS"
    return "WARN" if result.severity == "warn" else "FAIL"


def _explicit_ids(test: TestCase) -> list[str]:
    # Explicit assertions retain their contract order (even duplicate names/types).
    ids = [f"assertion:{index}:{item.type}" for index, item in enumerate(test.assertions)]
    if test.output.format == "json":
        ids.append("output:json_valid")
    return ids


def _assertion_outcomes(
    test: TestCase, evaluations: list[EvaluationResult]
) -> list[AssertionOutcome]:
    ids = _explicit_ids(test)
    outcomes = [
        AssertionOutcome(assertion_id=key, status=_outcome(result))
        for key, result in zip(ids, evaluations[: len(ids)], strict=True)
    ]
    # The shared evaluator emits threshold results only for violations.
    violations = {item.assertion: _outcome(item) for item in evaluations[len(ids) :]}
    outcomes.extend(
        AssertionOutcome(assertion_id=f"threshold:{metric}", status=violations.get(metric, "PASS"))
        for metric in sorted(test.thresholds)
    )
    return outcomes


def _execute_arm(
    config: Config, provider, test: TestCase, prompt: str, budget: RequestBudget
) -> ArmResult:
    provenance = fingerprint(config, test, prompt)
    before = budget.used
    try:
        budget.ensure_available()
        response = provider.complete(
            prompt,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
        if not isinstance(response, ModelResponse):
            return ArmResult(
                status="failed",
                provenance=provenance,
                attempts=budget.used - before,
                error_code="missing_or_invalid_response",
            )
        if (response.provider, response.model) != (config.provider.type, config.provider.model):
            return ArmResult(
                status="incomparable",
                provenance=with_response(provenance, response),
                attempts=budget.used - before,
                error_code="response_provider_mismatch",
            )
        evaluations = evaluate_response(test, response)
    except ProviderBudgetExceededError:
        return ArmResult(
            status="budget_exhausted",
            provenance=provenance,
            attempts=budget.used - before,
            error_code="request_budget_exhausted",
        )
    except (ProviderError, EvaluationError) as exc:
        # Never persist exception text, response bodies, prompts or assertion operands.
        return ArmResult(
            status="failed",
            provenance=provenance,
            attempts=budget.used - before,
            error_code=type(exc).__name__,
        )
    return ArmResult(
        status="ok",
        provenance=with_response(provenance, response),
        attempts=budget.used - before,
        assertions=_assertion_outcomes(test, evaluations),
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=response.estimated_cost_usd,
    )


def _matching_provenance(actual: Provenance, expected: Provenance) -> bool:
    exclude = {"response_model_hash", "system_fingerprint_hash"}
    return actual.model_dump(exclude=exclude) == expected.model_dump(exclude=exclude)


def _delta(control, candidate):
    return candidate - control if control is not None and candidate is not None else None


def compare_pair(
    scenario_id: str,
    pair_id: str,
    control: ArmResult,
    candidate: ArmResult,
    expected_control: Provenance,
    expected_candidate: Provenance,
    expected_assertion_ids: list[str],
) -> PairResult:
    """Compare only complete, correctly attributed arms; settings may intentionally differ."""
    result = PairResult(
        scenario_id=scenario_id,
        pair_id=pair_id,
        control=control,
        candidate=candidate,
        status="incomparable",
    )
    if any(arm.status in ("failed", "budget_exhausted") for arm in (control, candidate)):
        result.status = "failed"
        result.reason = "arm_execution_failed"
        return result
    if control.status != "ok" or candidate.status != "ok":
        result.reason = "arm_incomparable"
        return result
    for field in ("input_hash", "contract_hash", "envelope_hashes", "engine_version"):
        if getattr(control.provenance, field) != getattr(candidate.provenance, field):
            result.reason = "shared_provenance_mismatch"
            return result
    if not (
        _matching_provenance(control.provenance, expected_control)
        and _matching_provenance(candidate.provenance, expected_candidate)
    ):
        result.reason = "arm_provenance_mismatch"
        return result
    control_ids = [item.assertion_id for item in control.assertions]
    if control_ids != expected_assertion_ids or control_ids != [
        item.assertion_id for item in candidate.assertions
    ]:
        result.reason = "assertion_identity_mismatch"
        return result
    result.assertion_changes = [
        AssertionChange(assertion_id=left.assertion_id, control=left.status, candidate=right.status)
        for left, right in zip(control.assertions, candidate.assertions, strict=True)
    ]
    rank = {"FAIL": 0, "WARN": 1, "PASS": 2}
    changes = [rank[item.candidate] - rank[item.control] for item in result.assertion_changes]
    improved, regressed = (
        any(change > 0 for change in changes),
        any(change < 0 for change in changes),
    )
    result.status = (
        "mixed"
        if improved and regressed
        else "regression"
        if regressed
        else "improvement"
        if improved
        else "unchanged"
    )
    result.deltas = MetricDeltas(
        latency_ms=_delta(control.latency_ms, candidate.latency_ms),
        input_tokens=_delta(control.input_tokens, candidate.input_tokens),
        output_tokens=_delta(control.output_tokens, candidate.output_tokens),
        estimated_cost_usd=_delta(control.estimated_cost_usd, candidate.estimated_cost_usd),
    )
    return result


def run_experiment(
    suite: Config, config_path: Path, experiment: ExperimentConfig
) -> ExperimentReport:
    """Freeze all inputs first and consume one shared budget in deterministic pair order."""
    if not suite.tests:
        raise ConfigError("No active tests for paired experiment.")
    control_config = _arm_config(suite, experiment.control)
    candidate_config = _arm_config(suite, experiment.candidate)
    control_settings = _settings(control_config)
    candidate_settings = _settings(candidate_config)
    control_settings_hash = digest(control_settings.model_dump(mode="json"))
    candidate_settings_hash = digest(candidate_settings.model_dump(mode="json"))
    prepared = []
    for test in sorted(suite.tests, key=lambda item: item.id):
        test = test.model_copy(deep=True)
        if test.prompt_text is not None:
            prompt = render_prompt_text(test.prompt_text, test.variables)
        else:
            assert test.prompt is not None
            prompt = render_prompt(suite.resolve_path(config_path, test.prompt), test.variables)
        left = fingerprint(control_config, test, prompt)
        right = fingerprint(candidate_config, test, prompt)
        pair_id = digest(
            {
                "scenario_id": test.id,
                "control": left.model_dump(mode="json"),
                "candidate": right.model_dump(mode="json"),
                "control_settings": control_settings_hash,
                "candidate_settings": candidate_settings_hash,
            }
        )
        prepared.append((test, prompt, left, right, pair_id))
    budget = RequestBudget(experiment.request_budget)
    control_provider = create_provider(control_config.provider, budget=budget)
    candidate_provider = create_provider(candidate_config.provider, budget=budget)
    pairs = []
    for test, prompt, left, right, pair_id in prepared:
        control = _execute_arm(control_config, control_provider, test, prompt, budget)
        candidate = _execute_arm(candidate_config, candidate_provider, test, prompt, budget)
        expected_ids = _explicit_ids(test) + [
            f"threshold:{metric}" for metric in sorted(test.thresholds)
        ]
        pairs.append(compare_pair(test.id, pair_id, control, candidate, left, right, expected_ids))
    experiment_id = digest(
        {
            "control": control_settings.model_dump(mode="json"),
            "candidate": candidate_settings.model_dump(mode="json"),
            "request_budget": experiment.request_budget,
            "pairs": [pair.pair_id for pair in pairs],
        }
    )
    return ExperimentReport(
        experiment_id=experiment_id,
        control=control_settings,
        candidate=candidate_settings,
        request_budget=experiment.request_budget,
        requests_used=budget.used,
        pairs=pairs,
    )
