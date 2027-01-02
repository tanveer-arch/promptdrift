"""Unit tests for bounded asynchronous provider execution and batch concurrency (#71)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from promptdrift.engine.baseline import write_baseline
from promptdrift.engine.monitor import monitor_suite
from promptdrift.engine.runner import run_suite
from promptdrift.errors import ProviderAuthError, ProviderBudgetExceededError, ProviderTimeoutError
from promptdrift.models import Config, ProviderConfig, ResilienceConfig
from promptdrift.models import TestCase as DriftTestCase
from promptdrift.models.config import Defaults
from promptdrift.models.result import ModelResponse
from promptdrift.providers.mock import MockProvider
from promptdrift.providers.openai import OpenAIProvider
from promptdrift.providers.resilience import RequestBudget, ResilienceExecutor


def test_concurrency_config_validation():
    # Default is 1
    default_cfg = ResilienceConfig()
    assert default_cfg.concurrency == 1

    # Valid values
    custom_cfg = ResilienceConfig(concurrency=5)
    assert custom_cfg.concurrency == 5

    max_cfg = ResilienceConfig(concurrency=20)
    assert max_cfg.concurrency == 20

    # Invalid values
    with pytest.raises(ValueError):
        ResilienceConfig(concurrency=0)

    with pytest.raises(ValueError):
        ResilienceConfig(concurrency=25)


def test_mock_provider_acomplete():
    async def _run():
        provider = MockProvider(ProviderConfig(type="mock", model="mock-model"))
        response = await provider.acomplete("Hello world", temperature=0.7, max_output_tokens=100)
        assert isinstance(response, ModelResponse)
        assert response.output == "Hello world"
        assert response.provider == "mock"

    asyncio.run(_run())


def test_openai_provider_acomplete_auth_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAIProvider(ProviderConfig(type="openai", model="gpt-4o-mini"))

    async def _run():
        with pytest.raises(ProviderAuthError):
            await provider.acomplete("Hello", temperature=0.0, max_output_tokens=50)

    asyncio.run(_run())


def test_openai_provider_acomplete_mocked_transport(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-mock")

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Async hello world"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                "model": "gpt-4o-mini",
            },
        )

    transport = httpx.MockTransport(mock_handler)
    provider = OpenAIProvider(ProviderConfig(type="openai", model="gpt-4o-mini"))

    async def _run():
        with patch("httpx.AsyncClient", return_value=httpx.AsyncClient(transport=transport)):
            response = await provider.acomplete(
                "Test prompt", temperature=0.0, max_output_tokens=50
            )
            assert response.output == "Async hello world"
            assert response.provider == "openai"
            assert response.input_tokens == 5
            assert response.output_tokens == 3

    asyncio.run(_run())


def test_resilience_executor_aexecute_retry():
    config = ResilienceConfig(max_retries=2, initial_backoff=0.01)
    executor = ResilienceExecutor(config, provider_name="TestProvider")

    attempts = 0

    async def transient_fn(timeout: float):
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise httpx.TransportError("Network glitch")
        return ModelResponse(
            output="Success",
            model="test",
            provider="test",
            latency_ms=10.0,
            input_tokens=1,
            output_tokens=1,
        )

    async def _run():
        res = await executor.aexecute(transient_fn)
        assert res.output == "Success"
        assert attempts == 2

    asyncio.run(_run())


def test_resilience_executor_aexecute_timeout_budget():
    config = ResilienceConfig(timeout_budget=0.05, max_retries=3, initial_backoff=0.1)
    executor = ResilienceExecutor(config, provider_name="TestProvider")

    async def slow_failing(timeout: float):
        await asyncio.sleep(0.06)
        raise httpx.TransportError("Network glitch")

    async def _run():
        with pytest.raises(ProviderTimeoutError):
            await executor.aexecute(slow_failing)

    asyncio.run(_run())


def test_atomic_request_budget():
    budget = RequestBudget(limit=3)

    # 3 consumes succeed
    budget.consume()
    budget.consume()
    budget.consume()

    # 4th consume raises
    with pytest.raises(ProviderBudgetExceededError):
        budget.consume()


def test_run_suite_concurrent_execution(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Echo {{ value }}", encoding="utf-8")

    tests = [
        DriftTestCase(id=f"test-{i}", prompt=str(prompt_file), variables={"value": f"val-{i}"})
        for i in range(10)
    ]

    config = Config(
        provider=ProviderConfig(
            type="mock",
            model="mock-model",
            resilience=ResilienceConfig(concurrency=5),
        ),
        tests=tests,
        defaults=Defaults(),
    )

    report = run_suite(config, tmp_path / "promptdrift.yaml")

    # Deterministic result count and ordering
    assert len(report.tests) == 10
    for idx, test_run in enumerate(report.tests):
        assert test_run.test_id == f"test-{idx}"
        assert test_run.output == f"Echo val-{idx}"


def test_run_suite_concurrent_request_budget_exceeded(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Echo {{ value }}", encoding="utf-8")

    tests = [
        DriftTestCase(id=f"test-{i}", prompt=str(prompt_file), variables={"value": f"val-{i}"})
        for i in range(5)
    ]

    config = Config(
        provider=ProviderConfig(
            type="mock",
            model="mock-model",
            resilience=ResilienceConfig(concurrency=3, request_budget=3),
        ),
        tests=tests,
        defaults=Defaults(),
    )

    with pytest.raises(ProviderBudgetExceededError):
        run_suite(config, tmp_path / "promptdrift.yaml")


def test_monitor_suite_concurrent_execution(tmp_path):
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("Monitor prompt {{ id }}", encoding="utf-8")

    tests = [
        DriftTestCase(
            id=f"test-{i}",
            prompt="prompt.txt",
            variables={"id": str(i)},
            assertions=[{"type": "contains", "value": f"Monitor prompt {i}"}],
        )
        for i in range(4)
    ]

    config_path = tmp_path / "promptdrift.yaml"
    config = Config(
        provider=ProviderConfig(
            type="mock",
            model="mock-model",
            resilience=ResilienceConfig(concurrency=4),
        ),
        tests=tests,
        defaults=Defaults(),
    )

    config_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    write_baseline(tmp_path / config.baseline.path, run_suite(config, config_path))

    report = monitor_suite(config, config_path, samples=3)

    assert len(report.tests) == 4
    for idx, case in enumerate(report.tests):
        assert case.test_id == f"test-{idx}"
        assert case.samples == 3
        assert len(case.samples_detail) == 3
        for s in case.samples_detail:
            assert s.status == "PASS"
            assert s.output_hash is not None


def test_concurrent_retries_enforce_request_budget_per_attempt(tmp_path: Path, monkeypatch):
    """Concurrent retries must reserve budget per transport attempt and never exceed request_budget."""
    from promptdrift.errors import ProviderBudgetExceededError, ProviderRateLimitError
    from promptdrift.providers.resilience import RequestBudget, ResilienceExecutor

    prompts = []
    tests = []
    for i in range(3):
        p = tmp_path / f"p{i}.txt"
        p.write_text(f"Prompt {i}", encoding="utf-8")
        prompts.append(p)
        tests.append(DriftTestCase(id=f"test-{i}", prompt=f"p{i}.txt"))

    config_path = tmp_path / "promptdrift.yaml"
    config = Config(
        provider=ProviderConfig(
            type="mock",
            model="mock-model",
            resilience=ResilienceConfig(
                concurrency=3,
                max_retries=2,
                initial_backoff=0.001,
                max_backoff=0.005,
                request_budget=5,
            ),
        ),
        tests=tests,
        defaults=Defaults(),
    )
    config_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    actual_attempts = 0
    attempts_by_prompt: dict[str, int] = {}

    class _RetryingMockProvider:
        def __init__(self, res_cfg: ResilienceConfig, budget: RequestBudget):
            self.executor = ResilienceExecutor(res_cfg, "mock", budget=budget)

        async def acomplete(
            self, prompt: str, *, temperature: float, max_output_tokens: int
        ) -> ModelResponse:
            async def _attempt(_timeout: float) -> ModelResponse:
                nonlocal actual_attempts
                actual_attempts += 1
                attempts_by_prompt[prompt] = attempts_by_prompt.get(prompt, 0) + 1
                if attempts_by_prompt[prompt] == 1:
                    raise ProviderRateLimitError("rate limited")
                return ModelResponse(
                    output=prompt,
                    input_tokens=1,
                    output_tokens=1,
                    latency_ms=1.0,
                    model="mock-model",
                    provider="mock",
                    estimated_cost_usd=0.0,
                )

            return await self.executor.aexecute(_attempt)

    monkeypatch.setattr(
        "promptdrift.engine.runner.create_provider",
        lambda _cfg, budget=None: _RetryingMockProvider(
            config.provider.resilience,
            budget
            if budget is not None
            else RequestBudget(config.provider.resilience.request_budget),
        ),
    )

    with pytest.raises(ProviderBudgetExceededError):
        run_suite(config, config_path)

    assert actual_attempts == 5


def test_public_api_concurrent_path_inside_running_event_loop(tmp_path: Path):
    """Calling run_suite and monitor_suite from an active event loop must not raise."""
    tests = []
    for i in range(4):
        p = tmp_path / f"p{i}.txt"
        p.write_text(f"Loop prompt {i}", encoding="utf-8")
        tests.append(DriftTestCase(id=f"test-{i}", prompt=f"p{i}.txt"))

    config_path = tmp_path / "promptdrift.yaml"
    config = Config(
        provider=ProviderConfig(
            type="mock",
            model="mock-model",
            resilience=ResilienceConfig(concurrency=4),
        ),
        tests=tests,
        defaults=Defaults(),
    )
    config_path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")

    async def _invoke_inside_loop():
        suite_report = run_suite(config, config_path)
        write_baseline(tmp_path / config.baseline.path, suite_report)
        mon_report = monitor_suite(config, config_path, samples=2)
        return suite_report, mon_report

    suite_report, mon_report = asyncio.run(_invoke_inside_loop())
    assert len(suite_report.tests) == 4
    assert len(mon_report.tests) == 4
    assert all(len(case.samples_detail) == 2 for case in mon_report.tests)


def test_aexecute_enforces_concurrency_limit():
    """aexecute must bound simultaneous in-flight coroutines to config.concurrency."""
    config = ResilienceConfig(concurrency=2, max_retries=0)
    executor = ResilienceExecutor(config, provider_name="TestProvider")

    active = 0
    max_active = 0

    async def tracked_fn(timeout: float):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.02)
            return ModelResponse(
                output="ok",
                model="test",
                provider="test",
                latency_ms=1.0,
            )
        finally:
            active -= 1

    async def _run():
        results = await asyncio.gather(*(executor.aexecute(tracked_fn) for _ in range(6)))
        assert len(results) == 6
        assert max_active == 2

    asyncio.run(_run())


def test_aexecute_releases_semaphore_during_retry_backoff():
    """Retry backoff sleep must not hold the concurrency slot and block other callers."""
    config = ResilienceConfig(concurrency=1, max_retries=1, initial_backoff=0.05)
    executor = ResilienceExecutor(config, provider_name="TestProvider")

    first_sleeping = asyncio.Event()
    second_ran_during_sleep = False
    first_attempts = 0

    async def first_fn(timeout: float):
        nonlocal first_attempts
        first_attempts += 1
        if first_attempts == 1:
            raise httpx.TransportError("transient")
        return ModelResponse(output="first", model="test", provider="test", latency_ms=1.0)

    async def second_fn(timeout: float):
        nonlocal second_ran_during_sleep
        if first_sleeping.is_set():
            second_ran_during_sleep = True
        return ModelResponse(output="second", model="test", provider="test", latency_ms=1.0)

    async def sleeper(_delay: float):
        first_sleeping.set()
        await asyncio.sleep(0.03)

    async def _run():
        t1 = asyncio.create_task(executor.aexecute(first_fn, asleeper=sleeper))
        await first_sleeping.wait()
        r2 = await executor.aexecute(second_fn)
        r1 = await t1
        assert r1.output == "first"
        assert r2.output == "second"
        assert second_ran_during_sleep

    asyncio.run(_run())


def test_parse_retry_after_rejects_non_finite_and_handles_naive_http_date():
    from datetime import UTC, datetime

    from promptdrift.providers.resilience import parse_retry_after

    assert parse_retry_after("nan") is None
    assert parse_retry_after("inf") is None
    assert parse_retry_after("-inf") is None

    # Naive HTTP date (no timezone suffix) should be interpreted as UTC, not local time.
    base_ts = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC).timestamp()
    delay = parse_retry_after("Mon, 01 Jun 2026 12:01:00", current_time=base_ts)
    assert delay == pytest.approx(60.0)
