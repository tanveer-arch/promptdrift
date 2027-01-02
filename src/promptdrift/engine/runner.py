"""Execution engine connecting templates, providers, contracts and baselines."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from promptdrift.engine.provenance import fingerprint, with_response
from promptdrift.errors import ProviderBudgetExceededError
from promptdrift.evaluators import evaluate_assertion
from promptdrift.models import Config, RegressionReport, TestRun
from promptdrift.models.result import EvaluationResult, ModelResponse
from promptdrift.models.test import TestCase
from promptdrift.providers import RequestBudget, create_provider
from promptdrift.providers.resilience import REQUEST_BUDGET_REMEDY
from promptdrift.templates import render_prompt, render_prompt_text


def _threshold_results(test, response):
    """Translate shorthand thresholds into deterministic warning/failure evaluations."""
    results = []
    for metric, threshold in test.thresholds.items():
        warning = threshold.warn if hasattr(threshold, "warn") else None
        failure = threshold.fail if hasattr(threshold, "fail") else float(threshold)
        if metric == "latency_ms":
            actual = response.latency_ms
        elif metric in ("max_ttft_ms", "ttft_ms"):
            actual = response.ttft_ms
        else:
            actual = response.estimated_cost_usd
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
        from promptdrift.models.test import Assertion

        results.append(
            evaluate_assertion(Assertion(type="json_valid", name="output.format"), response)
        )
    return results + _threshold_results(test, response)


def evaluation_status(evaluations: list[EvaluationResult]) -> str:
    if any(not item.passed and item.severity == "fail" for item in evaluations):
        return "FAIL"
    return "WARN" if any(not item.passed for item in evaluations) else "PASS"


async def _async_run_suite(
    config: Config, prepared: list[tuple[TestCase, str]], provider
) -> list[TestRun]:
    concurrency = config.provider.resilience.concurrency
    sem = asyncio.Semaphore(concurrency)

    async def _run_single(test: TestCase, prompt: str) -> TestRun:
        async with sem:
            should_stream = bool(
                test.stream
                or (test.stream is None and config.provider.stream)
                or any(a.type == "max_ttft_ms" for a in test.assertions)
                or "max_ttft_ms" in test.thresholds
                or "ttft_ms" in test.thresholds
            )
            if should_stream:
                response = await provider.acomplete_stream(
                    prompt,
                    temperature=config.defaults.temperature,
                    max_output_tokens=config.defaults.max_output_tokens,
                )
            else:
                response = await provider.acomplete(
                    prompt,
                    temperature=config.defaults.temperature,
                    max_output_tokens=config.defaults.max_output_tokens,
                )
            evaluations = evaluate_response(test, response)
            status = evaluation_status(evaluations)
            return TestRun(
                test_id=test.id,
                provider=response.provider,
                model=response.model,
                input=prompt,
                output=response.output,
                latency_ms=response.latency_ms,
                ttft_ms=response.ttft_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                estimated_cost_usd=response.estimated_cost_usd,
                provenance=with_response(fingerprint(config, test, prompt), response),
                evaluations=evaluations,
                status=status,
            )

    tasks = [_run_single(test, prompt) for test, prompt in prepared]
    return list(await asyncio.gather(*tasks))


def _execute_test(config: Config, provider, test: TestCase, prompt: str) -> TestRun:
    should_stream = bool(
        test.stream
        or (test.stream is None and config.provider.stream)
        or any(a.type == "max_ttft_ms" for a in test.assertions)
        or "max_ttft_ms" in test.thresholds
        or "ttft_ms" in test.thresholds
    )
    if should_stream:
        response = provider.complete_stream(
            prompt,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
    else:
        response = provider.complete(
            prompt,
            temperature=config.defaults.temperature,
            max_output_tokens=config.defaults.max_output_tokens,
        )
    evaluations = evaluate_response(test, response)
    status = evaluation_status(evaluations)
    return TestRun(
        test_id=test.id,
        provider=response.provider,
        model=response.model,
        input=prompt,
        output=response.output,
        latency_ms=response.latency_ms,
        ttft_ms=response.ttft_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        estimated_cost_usd=response.estimated_cost_usd,
        provenance=with_response(fingerprint(config, test, prompt), response),
        evaluations=evaluations,
        status=status,
    )


def run_suite(
    config: Config, config_path: Path, *, budget: RequestBudget | None = None
) -> RegressionReport:
    start = time.perf_counter()
    prepared: list[tuple[TestCase, str]] = []
    for test in config.tests:
        if test.prompt_text is not None:
            prompt = render_prompt_text(test.prompt_text, test.variables)
        else:
            assert test.prompt is not None
            prompt = render_prompt(config.resolve_path(config_path, test.prompt), test.variables)
        prepared.append((test, prompt))
    request_budget = config.provider.resilience.request_budget
    if budget is None and request_budget is not None:
        budget = RequestBudget(request_budget)
    if budget is not None and budget.remaining is not None:
        if len(prepared) > budget.remaining:
            raise ProviderBudgetExceededError(
                f"Planned requests ({len(prepared)}) exceed request budget "
                f"({budget.remaining}). {REQUEST_BUDGET_REMEDY}"
            )
    provider = (
        create_provider(config.provider, budget=budget)
        if budget is not None
        else create_provider(config.provider)
    )
    concurrency = config.provider.resilience.concurrency
    if concurrency <= 1 or len(prepared) <= 1:
        runs = [_execute_test(config, provider, test, prompt) for test, prompt in prepared]
    else:
        from promptdrift.providers.resilience import run_async_sync

        runs = run_async_sync(lambda: _async_run_suite(config, prepared, provider))
    return RegressionReport(
        provider=config.provider.type,
        model=config.provider.model,
        tests=runs,
        duration_ms=round((time.perf_counter() - start) * 1000, 2),
    )
