"""Tests for bounded provider resilience, configurable retry backoff, and timeout budgets."""

import threading
import time
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError

from promptdrift.engine.monitor import monitor_suite
from promptdrift.engine.runner import run_suite
from promptdrift.errors import (
    ProviderAuthError,
    ProviderBudgetExceededError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
)
from promptdrift.models import Config
from promptdrift.models.config import ProviderConfig, ResilienceConfig
from promptdrift.models.result import ModelResponse
from promptdrift.models.test import TestCase as DriftTestCase
from promptdrift.providers.anthropic import AnthropicProvider
from promptdrift.providers.mock import MockProvider
from promptdrift.providers.ollama import OllamaProvider
from promptdrift.providers.openai import OpenAIProvider
from promptdrift.providers.resilience import (
    RequestBudget,
    ResilienceExecutor,
    calculate_backoff,
    classify_error,
    parse_retry_after,
)


class FakeClock:
    """Deterministic simulated clock and sleeper for zero-wait tests."""

    def __init__(self, start: float = 1000.0):
        self._current = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self._current

    def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self._current += duration


class TestResilienceConfig:
    def test_defaults(self):
        cfg = ResilienceConfig()
        assert cfg.max_retries == 0
        assert cfg.initial_backoff == 0.5
        assert cfg.backoff_factor == 2.0
        assert cfg.max_backoff == 10.0
        assert cfg.timeout == 60.0
        assert cfg.timeout_budget is None
        assert cfg.request_budget is None

    def test_bounds_validation(self):
        with pytest.raises(ValidationError):
            ResilienceConfig(max_retries=-1)
        with pytest.raises(ValidationError):
            ResilienceConfig(max_retries=11)
        with pytest.raises(ValidationError):
            ResilienceConfig(initial_backoff=0)
        with pytest.raises(ValidationError):
            ResilienceConfig(timeout=-5)
        with pytest.raises(ValidationError):
            ResilienceConfig(extra_param=123)

    def test_provider_config_sync(self):
        cfg = ProviderConfig(
            type="openai",
            timeout=30.0,
            max_retries=3,
            timeout_budget=90.0,
            request_budget=50,
        )
        assert cfg.resilience.timeout == 30.0
        assert cfg.resilience.max_retries == 3
        assert cfg.resilience.timeout_budget == 90.0
        assert cfg.resilience.request_budget == 50

    def test_nested_resilience_config(self):
        cfg = ProviderConfig(
            type="ollama",
            resilience={
                "max_retries": 2,
                "initial_backoff": 1.0,
                "timeout": 45.0,
            },
        )
        assert cfg.resilience.max_retries == 2
        assert cfg.resilience.initial_backoff == 1.0
        assert cfg.resilience.timeout == 45.0


class TestErrorClassification:
    def test_rate_limit_429(self):
        resp = httpx.Response(
            429,
            headers={"Retry-After": "5"},
            request=httpx.Request("POST", "https://api.test"),
        )
        err = httpx.HTTPStatusError("429", request=resp.request, response=resp)
        classified, retryable, retry_after = classify_error(err, "OpenAI")
        assert isinstance(classified, ProviderRateLimitError)
        assert isinstance(classified, ProviderError)
        assert retryable is True
        assert retry_after == 5.0
        assert "OpenAI request failed" in str(classified)

    def test_auth_error_401(self):
        resp = httpx.Response(401, request=httpx.Request("POST", "https://api.test"))
        err = httpx.HTTPStatusError("401", request=resp.request, response=resp)
        classified, retryable, retry_after = classify_error(err, "OpenAI")
        assert isinstance(classified, ProviderAuthError)
        assert retryable is False
        assert retry_after is None
        assert "OpenAI request failed: HTTPStatusError (401)" in str(classified)

    def test_server_error_503(self):
        resp = httpx.Response(503, request=httpx.Request("POST", "https://api.test"))
        err = httpx.HTTPStatusError("503", request=resp.request, response=resp)
        classified, retryable, retry_after = classify_error(err, "OpenAI")
        assert isinstance(classified, ProviderTransportError)
        assert retryable is True

    def test_timeout_exception(self):
        err = httpx.ReadTimeout("Read timed out")
        classified, retryable, retry_after = classify_error(err, "OpenAI")
        assert isinstance(classified, ProviderTimeoutError)
        assert retryable is True
        assert "OpenAI request failed: ReadTimeout" in str(classified)

    def test_connect_error(self):
        err = httpx.ConnectError("Connection refused")
        classified, retryable, _ = classify_error(err, "Ollama")
        assert isinstance(classified, ProviderTransportError)
        assert retryable is True
        assert "Ollama request failed: ConnectError. Is Ollama running?" in str(classified)

    def test_response_malformed(self):
        err = KeyError("choices")
        classified, retryable, _ = classify_error(err, "OpenAI")
        assert isinstance(classified, ProviderResponseError)
        assert retryable is False
        assert "OpenAI request failed: KeyError" in str(classified)

    def test_payload_not_leaked_in_client_error(self):
        resp = httpx.Response(
            400,
            text='{"error": "SECRET_USER_INPUT_LEAK"}',
            request=httpx.Request("POST", "https://api.test"),
        )
        err = httpx.HTTPStatusError("400", request=resp.request, response=resp)
        classified, retryable, _ = classify_error(err, "OpenAI")
        assert isinstance(classified, ProviderResponseError)
        assert retryable is False
        assert "SECRET_USER_INPUT_LEAK" not in str(classified)


class TestBackoffCalculation:
    def test_exponential_curve(self):
        cfg = ResilienceConfig(initial_backoff=0.5, backoff_factor=2.0, max_backoff=10.0)
        assert calculate_backoff(0, cfg) == 0.5
        assert calculate_backoff(1, cfg) == 1.0
        assert calculate_backoff(2, cfg) == 2.0
        assert calculate_backoff(3, cfg) == 4.0
        assert calculate_backoff(4, cfg) == 8.0
        assert calculate_backoff(5, cfg) == 10.0  # Capped at max_backoff

    def test_retry_after_override(self):
        cfg = ResilienceConfig(initial_backoff=0.5, backoff_factor=2.0, max_backoff=10.0)
        # retry_after larger than exponential delay
        assert calculate_backoff(0, cfg, retry_after=3.5) == 3.5
        # retry_after exceeding max_backoff
        assert calculate_backoff(0, cfg, retry_after=20.0) == 10.0
        # retry_after smaller than exponential delay
        assert calculate_backoff(3, cfg, retry_after=2.0) == 4.0

    def test_parse_retry_after(self):
        assert parse_retry_after("5") == 5.0
        assert parse_retry_after("2.5") == 2.5
        assert parse_retry_after(None) is None
        assert parse_retry_after("invalid") is None
        assert parse_retry_after("-10") == 0.0


class TestResilienceExecutor:
    def test_success_on_first_try(self):
        clock = FakeClock()
        cfg = ResilienceConfig(max_retries=3)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        mock_call = MagicMock(
            return_value=ModelResponse(
                output="ok",
                latency_ms=10.0,
                model="test",
                provider="openai",
            )
        )
        res = executor.execute(mock_call)
        assert res.output == "ok"
        assert mock_call.call_count == 1
        assert clock.sleeps == []

    def test_retries_transient_error_and_succeeds(self):
        clock = FakeClock()
        cfg = ResilienceConfig(max_retries=2, initial_backoff=1.0, backoff_factor=2.0)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        resp_429 = httpx.Response(
            429,
            headers={"Retry-After": "3"},
            request=httpx.Request("POST", "https://api.test"),
        )
        calls = [
            httpx.HTTPStatusError("429", request=resp_429.request, response=resp_429),
            ModelResponse(output="recovered", latency_ms=10.0, model="test", provider="openai"),
        ]

        def call_fn(timeout):
            val = calls.pop(0)
            if isinstance(val, Exception):
                raise val
            return val

        res = executor.execute(call_fn)
        assert res.output == "recovered"
        assert clock.sleeps == [3.0]  # Respected Retry-After

    def test_exhausts_retries_and_raises(self):
        clock = FakeClock()
        cfg = ResilienceConfig(max_retries=2, initial_backoff=0.5, backoff_factor=2.0)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        def call_fn(timeout):
            raise httpx.ConnectError("Connection refused")

        with pytest.raises(ProviderTransportError) as exc_info:
            executor.execute(call_fn)

        assert "OpenAI request failed: ConnectError" in str(exc_info.value)
        assert executor.attempts_made == 3
        assert clock.sleeps == [0.5, 1.0]

    def test_terminal_error_fails_immediately(self):
        clock = FakeClock()
        cfg = ResilienceConfig(max_retries=3)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        resp_401 = httpx.Response(401, request=httpx.Request("POST", "https://api.test"))

        def call_fn(timeout):
            raise httpx.HTTPStatusError("401", request=resp_401.request, response=resp_401)

        with pytest.raises(ProviderAuthError):
            executor.execute(call_fn)

        assert executor.attempts_made == 1
        assert clock.sleeps == []

    def test_timeout_budget_clamps_call_timeout(self):
        clock = FakeClock()
        cfg = ResilienceConfig(timeout=30.0, timeout_budget=10.0)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        observed_timeouts = []

        def call_fn(timeout):
            observed_timeouts.append(timeout)
            clock.sleep(4.0)  # simulate call taking 4s
            return ModelResponse(output="ok", latency_ms=10.0, model="test", provider="openai")

        executor.execute(call_fn)
        assert observed_timeouts == [10.0]  # Clamped to remaining budget (10.0)

    def test_timeout_budget_exceeded_before_call(self):
        clock = FakeClock()
        cfg = ResilienceConfig(timeout=30.0, timeout_budget=5.0)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        # Record start time and advance clock beyond budget
        start = clock.now()
        clock._current += 6.0

        with pytest.raises(ProviderTimeoutError, match="timeout budget of 5.0s exceeded"):
            executor.execute(lambda t: None, start_time=start)

    def test_timeout_budget_prevents_further_retry_sleep(self):
        clock = FakeClock()
        # Budget of 2s, but initial backoff is 3s
        cfg = ResilienceConfig(max_retries=2, initial_backoff=3.0, timeout_budget=2.0)
        executor = ResilienceExecutor(cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep)

        def call_fn(timeout):
            raise httpx.ReadTimeout("Timeout")

        with pytest.raises(ProviderTimeoutError, match="timeout budget of 2.0s exceeded"):
            executor.execute(call_fn)

        # Ensure we didn't waste time sleeping when budget was exceeded
        assert clock.sleeps == []


class TestUpfrontRequestBudgetGuardrails:
    def test_runner_rejects_exceeded_budget(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")

        config = Config(
            provider=ProviderConfig(
                type="mock",
                request_budget=2,
            ),
            tests=[
                DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"}),
                DriftTestCase(id="t2", prompt="prompt.txt", variables={"name": "B"}),
                DriftTestCase(id="t3", prompt="prompt.txt", variables={"name": "C"}),
            ],
        )

        with pytest.raises(
            ProviderBudgetExceededError,
            match=r"Planned requests \(3\) exceed request budget \(2\)",
        ):
            run_suite(config, tmp_path / "promptdrift.yaml")

    def test_runner_allows_within_budget(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")

        config = Config(
            provider=ProviderConfig(
                type="mock",
                request_budget=3,
            ),
            tests=[
                DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"}),
                DriftTestCase(id="t2", prompt="prompt.txt", variables={"name": "B"}),
            ],
        )

        report = run_suite(config, tmp_path / "promptdrift.yaml")
        assert len(report.tests) == 2

    def test_monitor_rejects_exceeded_budget(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")
        baseline_file = tmp_path / "promptdrift.baseline.json"
        baseline_file.write_text(
            '{"schema_version": 3, "promptdrift_version": "0.1.0", "generated_at": "2026-01-01T00:00:00Z", "provider": {"type": "mock", "model": "mock"}, "tests": {}}'
        )

        config = Config(
            provider=ProviderConfig(
                type="mock",
                request_budget=5,
            ),
            tests=[
                DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"}),
                DriftTestCase(id="t2", prompt="prompt.txt", variables={"name": "B"}),
            ],
        )

        # 2 tests * 3 samples = 6 requests > budget of 5
        with pytest.raises(
            ProviderBudgetExceededError,
            match=r"Planned requests \(6\) exceed request budget \(5\)",
        ):
            monitor_suite(config, tmp_path / "promptdrift.yaml", samples=3)


class TestProviderIntegrationWithResilience:
    def test_openai_retries_transient_429(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setenv("TEST_KEY", "sk-test")

        resp_429 = httpx.Response(
            429,
            headers={"Retry-After": "2"},
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )
        resp_200 = httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered!"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        )

        post_responses = [resp_429, resp_200]

        def fake_post(*args, **kwargs):
            return post_responses.pop(0)

        monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_post)

        cfg = ProviderConfig(
            type="openai",
            api_key_env="TEST_KEY",
            max_retries=2,
            initial_backoff=1.0,
        )
        provider = OpenAIProvider(cfg, clock=clock.now, sleeper=clock.sleep)
        res = provider.complete("test prompt", temperature=0.0, max_output_tokens=50)

        assert res.output == "recovered!"
        assert clock.sleeps == [2.0]

    def test_ollama_retries_connect_error(self, monkeypatch):
        clock = FakeClock()
        attempts = 0

        def fake_post(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("Connection refused")
            return httpx.Response(
                200,
                json={"response": "ollama response", "prompt_eval_count": 2, "eval_count": 2},
                request=httpx.Request("POST", "http://localhost:11434/api/generate"),
            )

        monkeypatch.setattr("promptdrift.providers.ollama.httpx.post", fake_post)

        cfg = ProviderConfig(
            type="ollama",
            max_retries=1,
            initial_backoff=0.5,
        )
        provider = OllamaProvider(cfg, clock=clock.now, sleeper=clock.sleep)
        res = provider.complete("test prompt", temperature=0.0, max_output_tokens=50)

        assert res.output == "ollama response"
        assert attempts == 2
        assert clock.sleeps == [0.5]


class TestRequestBudgetEnforcement:
    def test_request_budget_exhausted_during_retries_no_extra_sleep(self):
        clock = FakeClock()
        cfg = ResilienceConfig(max_retries=4, initial_backoff=1.0, request_budget=2)
        budget = RequestBudget(2)
        executor = ResilienceExecutor(
            cfg, "OpenAI", clock=clock.now, sleeper=clock.sleep, budget=budget
        )

        outbound_calls = 0

        def call_fn(_timeout):
            nonlocal outbound_calls
            outbound_calls += 1
            raise httpx.ConnectError("Connection refused")

        with pytest.raises(ProviderBudgetExceededError, match="exhausted during retries"):
            executor.execute(call_fn)

        assert outbound_calls == 2
        assert budget.used == 2
        assert budget.remaining == 0
        # Only 1 sleep between attempt 1 and attempt 2; no sleep after attempt 2 when budget is 0
        assert clock.sleeps == [1.0]

    def test_runner_multiple_tests_share_budget_across_retries(self, tmp_path, monkeypatch):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")
        monkeypatch.setenv("TEST_KEY", "sk-secret-key-123")

        attempts = 0

        def fake_post(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                resp = httpx.Response(
                    503,
                    request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
                )
                raise httpx.HTTPStatusError("503", request=resp.request, response=resp)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": f"ok-{attempts}"}}]},
                request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
            )

        monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_post)
        monkeypatch.setattr("promptdrift.providers.resilience.time.sleep", lambda _d: None)

        config = Config(
            provider=ProviderConfig(
                type="openai",
                api_key_env="TEST_KEY",
                max_retries=2,
                initial_backoff=0.01,
                request_budget=3,
            ),
            tests=[
                DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"}),
                DriftTestCase(id="t2", prompt="prompt.txt", variables={"name": "B"}),
            ],
        )

        # t1 fails twice and succeeds on 3rd attempt -> consumes all 3 budget slots; t2 exceeds budget
        with pytest.raises(ProviderBudgetExceededError, match="Request budget of 3 exhausted"):
            run_suite(config, tmp_path / "promptdrift.yaml")

        assert attempts == 3

    def test_monitor_samples_share_budget_and_abort_on_exhaustion(self, tmp_path, monkeypatch):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")
        baseline_file = tmp_path / "promptdrift.baseline.json"
        baseline_file.write_text(
            '{"schema_version": 3, "promptdrift_version": "0.1.0", "generated_at": "2026-01-01T00:00:00Z", "provider": {"type": "openai", "model": "gpt-4o-mini"}, "tests": {}}'
        )
        monkeypatch.setenv("TEST_KEY", "sk-secret-key-123")

        attempts = 0

        def fake_post(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                resp = httpx.Response(
                    502,
                    request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
                )
                raise httpx.HTTPStatusError("502", request=resp.request, response=resp)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
                request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
            )

        monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_post)
        monkeypatch.setattr("promptdrift.providers.resilience.time.sleep", lambda _d: None)

        config = Config(
            provider=ProviderConfig(
                type="openai",
                model="gpt-4o-mini",
                api_key_env="TEST_KEY",
                max_retries=2,
                initial_backoff=0.01,
                request_budget=4,
            ),
            tests=[
                DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"}),
                DriftTestCase(id="t2", prompt="prompt.txt", variables={"name": "B"}),
            ],
        )

        # 2 tests * 2 samples = 4 planned, but sample 1 retries once (2 attempts) -> 5th attempt blocked
        with pytest.raises(ProviderBudgetExceededError, match="Request budget of 4 exhausted"):
            monitor_suite(config, tmp_path / "promptdrift.yaml", samples=2, persist_snapshot=False)

        assert attempts == 4

    def test_monitor_retries_alone_exhaust_budget(self, tmp_path, monkeypatch):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")
        baseline_file = tmp_path / "promptdrift.baseline.json"
        baseline_file.write_text(
            '{"schema_version": 3, "promptdrift_version": "0.1.0", "generated_at": "2026-01-01T00:00:00Z", "provider": {"type": "openai", "model": "gpt-4o-mini"}, "tests": {}}'
        )
        monkeypatch.setenv("TEST_KEY", "sk-secret-key-123")

        attempts = 0

        def fake_post(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            resp = httpx.Response(
                502,
                request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
            )
            raise httpx.HTTPStatusError("502", request=resp.request, response=resp)

        monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_post)
        monkeypatch.setattr("promptdrift.providers.resilience.time.sleep", lambda _d: None)

        config = Config(
            provider=ProviderConfig(
                type="openai",
                model="gpt-4o-mini",
                api_key_env="TEST_KEY",
                max_retries=2,
                initial_backoff=0.01,
                request_budget=1,
            ),
            tests=[DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"})],
        )

        with pytest.raises(
            ProviderBudgetExceededError,
            match=r"Request budget of 1 exhausted after 1 provider attempts \(exhausted during retries\)",
        ) as exc_info:
            monitor_suite(config, tmp_path / "promptdrift.yaml", samples=1, persist_snapshot=False)

        assert attempts == 1
        assert "Increase provider.resilience.request_budget" in str(exc_info.value)

    def test_mock_provider_respects_request_budget(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Hello {{ name }}")
        config = Config(
            provider=ProviderConfig(type="mock", request_budget=2),
            tests=[DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"})],
        )
        provider = MockProvider(config.provider)
        assert provider.complete("one", temperature=0.0, max_output_tokens=10).output == "one"
        assert provider.complete("two", temperature=0.0, max_output_tokens=10).output == "two"
        with pytest.raises(ProviderBudgetExceededError):
            provider.complete("three", temperature=0.0, max_output_tokens=10)


class TestConcurrencyLimits:
    def test_concurrency_config_bounds(self):
        assert ResilienceConfig().concurrency == 1
        assert ResilienceConfig(concurrency=20).concurrency == 20
        with pytest.raises(ValidationError):
            ResilienceConfig(concurrency=0)
        with pytest.raises(ValidationError):
            ResilienceConfig(concurrency=21)
        cfg = ProviderConfig(type="mock", concurrency=4)
        assert cfg.resilience.concurrency == 4

    def test_executor_enforces_concurrency_boundary(self):
        cfg = ResilienceConfig(concurrency=2)
        executor = ResilienceExecutor(cfg, "OpenAI")

        in_flight = 0
        max_observed = 0
        lock = threading.Lock()

        def call_fn(_timeout):
            nonlocal in_flight, max_observed
            with lock:
                in_flight += 1
                max_observed = max(max_observed, in_flight)
            time.sleep(0.02)
            with lock:
                in_flight -= 1
            return ModelResponse(output="ok", latency_ms=1.0, model="m", provider="openai")

        threads = [threading.Thread(target=executor.execute, args=(call_fn,)) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert max_observed <= 2
        assert max_observed >= 1
        assert executor.attempts_made == 6

    def test_runner_concurrent_execution_preserves_order_and_budget(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Item {{ name }}")

        config = Config(
            provider=ProviderConfig(type="mock", concurrency=3, request_budget=4),
            tests=[
                DriftTestCase(id=f"t{i}", prompt="prompt.txt", variables={"name": str(i)})
                for i in range(4)
            ],
        )
        report = run_suite(config, tmp_path / "promptdrift.yaml")
        assert [t.test_id for t in report.tests] == ["t0", "t1", "t2", "t3"]
        assert [t.output for t in report.tests] == ["Item 0", "Item 1", "Item 2", "Item 3"]

    def test_monitor_concurrent_execution_preserves_order(self, tmp_path):
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text("Item {{ name }}")
        baseline_file = tmp_path / "promptdrift.baseline.json"
        baseline_file.write_text(
            '{"schema_version": 3, "promptdrift_version": "0.1.0", "generated_at": "2026-01-01T00:00:00Z", "provider": {"type": "mock", "model": "mock"}, "tests": {}}'
        )

        config = Config(
            provider=ProviderConfig(type="mock", concurrency=3, request_budget=6),
            tests=[
                DriftTestCase(id="t1", prompt="prompt.txt", variables={"name": "A"}),
                DriftTestCase(id="t2", prompt="prompt.txt", variables={"name": "B"}),
            ],
        )
        report = monitor_suite(
            config, tmp_path / "promptdrift.yaml", samples=3, persist_snapshot=False
        )
        assert [t.test_id for t in report.tests] == ["t1", "t2"]
        assert [s.index for s in report.tests[0].samples_detail] == [1, 2, 3]
        assert [s.index for s in report.tests[1].samples_detail] == [1, 2, 3]


class TestErrorTaxonomyAndPrivacy:
    def test_http_date_retry_after_uses_injected_time(self):
        delay = parse_retry_after("Wed, 21 Oct 2015 07:28:10 GMT", current_time=1445412480.0)
        assert delay == 10.0

    def test_malformed_anthropic_and_openai_responses_not_retried(self, monkeypatch):
        clock = FakeClock()
        monkeypatch.setenv("ANTHROPIC_KEY", "sk-ant-secret")

        bad_resp = httpx.Response(
            200,
            text="not-json{{{",
            request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
        )
        attempts = 0

        def fake_post(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            return bad_resp

        monkeypatch.setattr("promptdrift.providers.anthropic.httpx.post", fake_post)
        cfg = ProviderConfig(
            type="anthropic",
            model="claude-test",
            api_key_env="ANTHROPIC_KEY",
            max_retries=3,
        )
        provider = AnthropicProvider(cfg, clock=clock.now, sleeper=clock.sleep)
        with pytest.raises(ProviderResponseError):
            provider.complete("secret prompt", temperature=0.0, max_output_tokens=20)
        assert attempts == 1
        assert clock.sleeps == []

    def test_privacy_no_credentials_or_prompt_leaked_in_errors(self, monkeypatch):
        secret_key = "sk-live-super-secret-token-999"
        secret_prompt = "CONFIDENTIAL_CUSTOMER_SSN_12345"
        secret_body = "INTERNAL_PROVIDER_TRACEBACK_SECRET"
        monkeypatch.setenv("OPENAI_SECRET_KEY", secret_key)

        for status_code in (400, 401, 403, 429, 500, 503):
            resp = httpx.Response(
                status_code,
                text=secret_body,
                headers={"Authorization": f"Bearer {secret_key}"},
                request=httpx.Request(
                    "POST",
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {secret_key}"},
                ),
            )
            monkeypatch.setattr(
                "promptdrift.providers.openai.httpx.post",
                lambda *a, _r=resp, **kw: _r,
            )
            cfg = ProviderConfig(
                type="openai",
                api_key_env="OPENAI_SECRET_KEY",
                max_retries=0,
            )
            provider = OpenAIProvider(cfg)
            with pytest.raises(ProviderError) as exc_info:
                provider.complete(secret_prompt, temperature=0.0, max_output_tokens=20)
            msg = str(exc_info.value)
            assert secret_key not in msg
            assert secret_prompt not in msg
            assert secret_body not in msg
