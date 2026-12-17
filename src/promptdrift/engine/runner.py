"""Execution engine connecting templates, providers, contracts and baselines."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Literal

from promptdrift.engine.provenance import (
    canonical_input_value,
    fingerprint,
    hash_output,
    with_response,
)
from promptdrift.errors import ConfigError, ProviderBudgetExceededError
from promptdrift.evaluators import evaluate_assertion
from promptdrift.models import Config, RegressionReport, TestRun, TurnRun
from promptdrift.models.result import EvaluationResult, ModelResponse
from promptdrift.models.test import Assertion, TestCase
from promptdrift.providers import RequestBudget, create_provider
from promptdrift.templates import RenderedInputs, render_test_inputs

OPERATIONAL_ASSERTIONS = frozenset({"latency_ms", "cost_usd", "max_tokens"})


def _threshold_results(test, response):
    """Translate shorthand thresholds into deterministic warning/failure evaluations."""
    results = []
    for metric, threshold in test.thresholds.items():
        warning = threshold.warn if hasattr(threshold, "warn") else None
        failure = threshold.fail if hasattr(threshold, "fail") else float(threshold)
        actual = response.latency_ms if metric == "latency_ms" else response.estimated_cost_usd
        if actual is None:
            results.append(
                EvaluationResult(
                    passed=False,
                    assertion=metric,
                    actual=None,
                    reason=f"{metric} is unavailable; the configured limit cannot be checked.",
                    severity="fail" if failure is not None else "warn",
                )
            )
            continue
        if failure is not None and actual > failure:
            results.append(
                EvaluationResult(
                    passed=False,
                    assertion=metric,
                    expected=failure,
                    actual=actual,
                    reason=f"{metric} exceeded failure threshold.",
                    severity="fail",
                )
            )
        elif warning is not None and actual > warning:
            results.append(
                EvaluationResult(
                    passed=False,
                    assertion=metric,
                    expected=warning,
                    actual=actual,
                    reason=f"{metric} exceeded warning threshold.",
                    severity="warn",
                )
            )
    return results


def evaluate_response(test: TestCase, response: ModelResponse) -> list[EvaluationResult]:
    results = [evaluate_assertion(assertion, response) for assertion in test.assertions]
    if test.output.format == "json":
        results.append(
            evaluate_assertion(Assertion(type="json_valid", name="output.format"), response)
        )
    return results + _threshold_results(test, response)


def evaluation_status(evaluations: list[EvaluationResult]) -> Literal["PASS", "WARN", "FAIL"]:
    if any(not item.passed and item.severity == "fail" for item in evaluations):
        return "FAIL"
    return "WARN" if any(not item.passed for item in evaluations) else "PASS"


async def _async_run_suite(
    config: Config,
    prepared: list[tuple[TestCase, RenderedInputs | str]],
    provider,
) -> list[TestRun]:
    concurrency = config.provider.resilience.concurrency
    sem = asyncio.Semaphore(concurrency)

    async def _run_single(test: TestCase, rendered: RenderedInputs | str) -> TestRun:
        async with sem:
            run, _ = await aexecute_test_case(config, provider, test, rendered)
            return run

    tasks = [_run_single(test, rendered) for test, rendered in prepared]
    return list(await asyncio.gather(*tasks))


def _attribute_turn(
    result: EvaluationResult,
    turn_idx: int,
    *,
    include_turn: bool,
) -> EvaluationResult:
    if not include_turn:
        return result
    return result.model_copy(
        update={
            "turn": turn_idx,
            "assertion": f"turn {turn_idx}: {result.assertion}",
            "reason": f"Turn {turn_idx}: {result.reason}",
        }
    )


def _evaluate_turn(
    test: TestCase,
    response: ModelResponse,
    *,
    turn_idx: int,
    total_turns: int,
) -> tuple[list[EvaluationResult], bool]:
    results: list[EvaluationResult] = []
    behavioral_failed = False
    for assertion in test.assertions:
        applies = (
            assertion.turn == "all_turns"
            or assertion.turn == turn_idx
            or (assertion.turn is None and turn_idx == total_turns)
        )
        if not applies:
            continue
        evaluated = evaluate_assertion(assertion, response)
        include_turn = total_turns > 1 or assertion.turn is not None
        results.append(_attribute_turn(evaluated, turn_idx, include_turn=include_turn))
        if (
            not evaluated.passed
            and evaluated.severity == "fail"
            and assertion.type not in OPERATIONAL_ASSERTIONS
        ):
            behavioral_failed = True

    if turn_idx == total_turns and test.output.format == "json":
        fmt_eval = evaluate_assertion(Assertion(type="json_valid", name="output.format"), response)
        results.append(_attribute_turn(fmt_eval, turn_idx, include_turn=total_turns > 1))
        if not fmt_eval.passed:
            behavioral_failed = True

    return results, behavioral_failed


def _sum_optional_ints(values: list[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    return sum(present) if len(present) == len(values) else None


def _sum_optional_costs(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(sum(present), 8) if len(present) == len(values) else None


def _build_single_turn_result(
    config: Config,
    test: TestCase,
    rendered: RenderedInputs,
    prompt: str,
    response: ModelResponse,
) -> tuple[TestRun, bool]:
    turn_evals, behavioral_failed = _evaluate_turn(test, response, turn_idx=1, total_turns=1)
    evaluations = turn_evals + _threshold_results(test, response)
    status = evaluation_status(evaluations)
    run = TestRun(
        test_id=test.id,
        provider=response.provider,
        model=response.model,
        input=prompt,
        output=response.output,
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=response.estimated_cost_usd,
        provenance=with_response(fingerprint(config, test, rendered), response),
        evaluations=evaluations,
        status=status,
    )
    return run, behavioral_failed


def _build_turn_record(
    test: TestCase,
    response: ModelResponse,
    *,
    turn_idx: int,
    total_turns: int,
) -> tuple[TurnRun, list[EvaluationResult], bool, bool]:
    turn_evals, turn_behavioral_failed = _evaluate_turn(
        test, response, turn_idx=turn_idx, total_turns=total_turns
    )
    turn_run = TurnRun(
        turn=turn_idx,
        output=response.output,
        output_hash=hash_output(response.output),
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=response.estimated_cost_usd,
        evaluations=turn_evals,
        status=evaluation_status(turn_evals),
    )
    should_stop = any(not item.passed and item.severity == "fail" for item in turn_evals)
    return turn_run, turn_evals, turn_behavioral_failed, should_stop


def _finalize_multi_turn_result(
    config: Config,
    test: TestCase,
    rendered: RenderedInputs,
    responses_seen: list[ModelResponse],
    turn_runs: list[TurnRun],
    all_evaluations: list[EvaluationResult],
    behavioral_failed: bool,
) -> tuple[TestRun, bool]:
    last = responses_seen[-1]
    total_latency = round(sum(item.latency_ms for item in responses_seen), 3)
    total_input_tokens = _sum_optional_ints([item.input_tokens for item in responses_seen])
    total_output_tokens = _sum_optional_ints([item.output_tokens for item in responses_seen])
    total_cost = _sum_optional_costs([item.estimated_cost_usd for item in responses_seen])

    aggregate_response = last.model_copy(
        update={
            "latency_ms": total_latency,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "estimated_cost_usd": total_cost,
        }
    )
    combined_evaluations = list(all_evaluations) + _threshold_results(test, aggregate_response)
    status = evaluation_status(combined_evaluations)
    input_repr = json.dumps(canonical_input_value(rendered), ensure_ascii=False)
    run = TestRun(
        test_id=test.id,
        provider=last.provider,
        model=last.model,
        input=input_repr,
        output=last.output,
        latency_ms=total_latency,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        estimated_cost_usd=total_cost,
        provenance=with_response(fingerprint(config, test, rendered), responses_seen),
        evaluations=combined_evaluations,
        turns=turn_runs,
        status=status,
    )
    return run, behavioral_failed


def _initial_history(rendered: RenderedInputs) -> list[dict[str, str]]:
    if rendered.messages is not None:
        return [dict(msg) for msg in rendered.messages]
    return [{"role": "user", "content": rendered.prompt or ""}]


def execute_test_case(
    config: Config,
    provider,
    test: TestCase,
    rendered: RenderedInputs | str,
) -> tuple[TestRun, bool]:
    """Execute a single-turn or multi-turn test case and return (TestRun, behavioral_failed)."""
    if isinstance(rendered, str):
        rendered = RenderedInputs(prompt=rendered)

    if not test.is_multi_turn:
        prompt = rendered.prompt or ""
        response = provider.complete(
            prompt,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
        return _build_single_turn_result(config, test, rendered, prompt, response)

    history = _initial_history(rendered)
    total_turns = 1 + len(rendered.turns)
    responses_seen: list[ModelResponse] = []
    turn_runs: list[TurnRun] = []
    all_evaluations: list[EvaluationResult] = []
    behavioral_failed = False

    for turn_idx in range(1, total_turns + 1):
        if turn_idx > 1:
            history.append({"role": "assistant", "content": responses_seen[-1].output})
            history.append(dict(rendered.turns[turn_idx - 2]))
        response = provider.complete_messages(
            history,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
        responses_seen.append(response)
        turn_run, turn_evals, turn_behavioral_failed, should_stop = _build_turn_record(
            test, response, turn_idx=turn_idx, total_turns=total_turns
        )
        behavioral_failed = behavioral_failed or turn_behavioral_failed
        all_evaluations.extend(turn_evals)
        turn_runs.append(turn_run)
        if should_stop:
            break

    return _finalize_multi_turn_result(
        config, test, rendered, responses_seen, turn_runs, all_evaluations, behavioral_failed
    )


async def aexecute_test_case(
    config: Config,
    provider,
    test: TestCase,
    rendered: RenderedInputs | str,
) -> tuple[TestRun, bool]:
    """Asynchronously execute a single-turn or multi-turn test case."""
    if isinstance(rendered, str):
        rendered = RenderedInputs(prompt=rendered)

    if not test.is_multi_turn:
        prompt = rendered.prompt or ""
        response = await provider.acomplete(
            prompt,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
        return _build_single_turn_result(config, test, rendered, prompt, response)

    history = _initial_history(rendered)
    total_turns = 1 + len(rendered.turns)
    responses_seen: list[ModelResponse] = []
    turn_runs: list[TurnRun] = []
    all_evaluations: list[EvaluationResult] = []
    behavioral_failed = False

    for turn_idx in range(1, total_turns + 1):
        if turn_idx > 1:
            history.append({"role": "assistant", "content": responses_seen[-1].output})
            history.append(dict(rendered.turns[turn_idx - 2]))
        response = await provider.acomplete_messages(
            history,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
        responses_seen.append(response)
        turn_run, turn_evals, turn_behavioral_failed, should_stop = _build_turn_record(
            test, response, turn_idx=turn_idx, total_turns=total_turns
        )
        behavioral_failed = behavioral_failed or turn_behavioral_failed
        all_evaluations.extend(turn_evals)
        turn_runs.append(turn_run)
        if should_stop:
            break

    return _finalize_multi_turn_result(
        config, test, rendered, responses_seen, turn_runs, all_evaluations, behavioral_failed
    )


def _execute_test(
    config: Config, provider, test: TestCase, rendered: RenderedInputs | str
) -> TestRun:
    run, _ = execute_test_case(config, provider, test, rendered)
    return run


def validate_provider_capabilities(config: Config) -> None:
    if config.provider.type == "ollama" and any(test.is_multi_turn for test in config.tests):
        raise ConfigError(
            "Ollama provider uses the single-prompt /api/generate endpoint and does not support multi-turn messages or turns."
        )


def run_suite(config: Config, config_path: Path) -> RegressionReport:
    start = time.perf_counter()
    validate_provider_capabilities(config)
    prepared = [(test, render_test_inputs(config, config_path, test)) for test in config.tests]
    planned_requests = sum(1 + len(test.turns) for test, _ in prepared)
    request_budget = config.provider.resilience.request_budget
    if request_budget is not None and planned_requests > request_budget:
        raise ProviderBudgetExceededError(
            f"Planned requests ({planned_requests}) exceed request budget ({request_budget})"
        )
    budget = RequestBudget(request_budget) if request_budget is not None else None
    provider = (
        create_provider(config.provider, budget=budget)
        if budget is not None
        else create_provider(config.provider)
    )
    concurrency = config.provider.resilience.concurrency
    if concurrency <= 1 or len(prepared) <= 1:
        runs = [_execute_test(config, provider, test, rendered) for test, rendered in prepared]
    else:
        from promptdrift.providers.resilience import run_async_sync

        runs = run_async_sync(lambda: _async_run_suite(config, prepared, provider))
    return RegressionReport(
        provider=config.provider.type,
        model=config.provider.model,
        tests=runs,
        duration_ms=round((time.perf_counter() - start) * 1000, 2),
    )
