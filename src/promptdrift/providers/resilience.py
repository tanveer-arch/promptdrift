"""Bounded provider resilience executor with configurable retry backoff and timeout budgets."""

from __future__ import annotations

import email.utils
import math
import threading
import time
import weakref
from collections.abc import Callable
from datetime import UTC
from typing import Any

import httpx

from promptdrift.errors import (
    ProviderAuthError,
    ProviderBudgetExceededError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
)
from promptdrift.models.config import ResilienceConfig
from promptdrift.models.result import ModelResponse


def parse_retry_after(header_val: str | None, current_time: float | None = None) -> float | None:
    """Parse HTTP Retry-After header as delay in seconds."""
    if not header_val or not header_val.strip():
        return None
    val = header_val.strip()
    try:
        seconds = float(val)
        if not math.isfinite(seconds):
            return None
        return max(0.0, seconds)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(val)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        now = current_time if current_time is not None else time.time()
        return max(0.0, dt.timestamp() - now)
    except Exception:
        return None


def calculate_backoff(
    attempt: int,
    config: ResilienceConfig,
    retry_after: float | None = None,
) -> float:
    """Calculate bounded exponential backoff delay, honoring Retry-After."""
    delay = config.initial_backoff * (config.backoff_factor**attempt)
    delay = min(config.max_backoff, delay)
    if retry_after is not None and retry_after > 0:
        delay = min(config.max_backoff, max(delay, retry_after))
    return max(0.0, delay)


def classify_error(
    exc: Exception,
    provider_name: str,
    current_time: float | None = None,
) -> tuple[ProviderError, bool, float | None]:
    """Classify an exception into a safe, non-leaking ProviderError subclass and retryability."""
    if isinstance(exc, ProviderError):
        if isinstance(exc, (ProviderRateLimitError, ProviderTransportError)):
            return exc, True, getattr(exc, "retry_after", None)
        if isinstance(exc, ProviderTimeoutError):
            return exc, True, None
        return exc, False, None

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        retry_after = parse_retry_after(
            exc.response.headers.get("retry-after"),
            current_time=current_time,
        )
        if status == 429:
            return (
                ProviderRateLimitError(
                    f"{provider_name} request failed: HTTPStatusError (429 Too Many Requests)"
                ),
                True,
                retry_after,
            )
        if status == 529:
            return (
                ProviderRateLimitError(
                    f"{provider_name} request failed: HTTPStatusError (529 Overloaded)"
                ),
                True,
                retry_after,
            )
        if status in (401, 403):
            return (
                ProviderAuthError(f"{provider_name} request failed: HTTPStatusError ({status})"),
                False,
                None,
            )
        if status in (500, 502, 503, 504):
            return (
                ProviderTransportError(
                    f"{provider_name} request failed: HTTPStatusError ({status})"
                ),
                True,
                retry_after,
            )
        if 400 <= status < 500:
            return (
                ProviderResponseError(
                    f"{provider_name} request failed: HTTPStatusError ({status})"
                ),
                False,
                None,
            )
        return (
            ProviderError(f"{provider_name} request failed: HTTPStatusError ({status})"),
            False,
            None,
        )

    if isinstance(exc, httpx.TimeoutException):
        return (
            ProviderTimeoutError(f"{provider_name} request failed: {type(exc).__name__}"),
            True,
            None,
        )

    if isinstance(exc, (httpx.NetworkError, httpx.TransportError)):
        extra = ". Is Ollama running?" if provider_name.lower() == "ollama" else ""
        return (
            ProviderTransportError(f"{provider_name} request failed: {type(exc).__name__}{extra}"),
            True,
            None,
        )

    if isinstance(exc, httpx.HTTPError):
        return (
            ProviderTransportError(f"{provider_name} request failed: {type(exc).__name__}"),
            True,
            None,
        )

    if isinstance(exc, (KeyError, ValueError, IndexError, TypeError, AttributeError)):
        return (
            ProviderResponseError(f"{provider_name} request failed: {type(exc).__name__}"),
            False,
            None,
        )

    return (
        ProviderError(f"{provider_name} request failed: {type(exc).__name__}"),
        False,
        None,
    )


REQUEST_BUDGET_REMEDY = (
    "Increase provider.resilience.request_budget or reduce tests, samples, or max_retries."
)


class RequestBudget:
    """Thread-safe shared budget tracking every outbound provider attempt, including retries."""

    def __init__(self, limit: int | None):
        if limit is not None and limit <= 0:
            raise ValueError("request_budget limit must be positive")
        self.limit = limit
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int | None:
        if self.limit is None:
            return None
        with self._lock:
            return max(0, self.limit - self._used)

    def _exhausted_error(self, *, is_retry: bool) -> ProviderBudgetExceededError:
        retry_note = " (exhausted during retries)" if is_retry else ""
        return ProviderBudgetExceededError(
            f"Request budget of {self.limit} exhausted after {self._used} provider "
            f"attempts{retry_note}. {REQUEST_BUDGET_REMEDY}"
        )

    def consume(self, *, is_retry: bool = False) -> int:
        """Atomically reserve one outbound attempt or raise ProviderBudgetExceededError."""
        with self._lock:
            if self.limit is not None and self._used >= self.limit:
                raise self._exhausted_error(is_retry=is_retry)
            self._used += 1
            return self._used

    def ensure_available(self, *, is_retry: bool = False) -> None:
        """Verify at least one request remains without consuming it."""
        with self._lock:
            if self.limit is not None and self._used >= self.limit:
                raise self._exhausted_error(is_retry=is_retry)


def run_async_sync(coro_factory: Callable[[], Any]) -> Any:
    """Execute an async coroutine factory from sync code, even inside a running event loop."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


class ResilienceExecutor:
    """Manages execution retries with backoff, timeout budgets, request budgets, and concurrency."""

    def __init__(
        self,
        config: ResilienceConfig,
        provider_name: str,
        clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
        budget: RequestBudget | None = None,
        semaphore: threading.BoundedSemaphore | None = None,
        async_semaphore: Any | None = None,
    ):
        self.config = config
        self.provider_name = provider_name
        self.clock = clock
        self.sleeper = sleeper
        self.budget = budget if budget is not None else RequestBudget(config.request_budget)
        self._semaphore = semaphore or threading.BoundedSemaphore(config.concurrency)
        self._async_semaphore = async_semaphore
        self._loop_semaphores: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
        self._attempts_lock = threading.Lock()
        self.attempts_made = 0

    def _get_async_semaphore(self) -> Any:
        import asyncio

        if self._async_semaphore is not None:
            return self._async_semaphore
        loop = asyncio.get_running_loop()
        sem = self._loop_semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self.config.concurrency)
            self._loop_semaphores[loop] = sem
        return sem

    def execute(
        self,
        fn: Callable[[float], ModelResponse],
        start_time: float | None = None,
    ) -> ModelResponse:
        if start_time is None:
            start_time = self.clock()

        max_attempts = 1 + self.config.max_retries
        for attempt in range(max_attempts):
            with self._semaphore:
                elapsed = self.clock() - start_time
                if self.config.timeout_budget is not None:
                    remaining_budget = self.config.timeout_budget - elapsed
                    if remaining_budget <= 0:
                        raise ProviderTimeoutError(
                            f"{self.provider_name} request failed: timeout budget of "
                            f"{self.config.timeout_budget}s exceeded"
                        )
                    current_timeout = min(self.config.timeout, remaining_budget)
                else:
                    current_timeout = self.config.timeout

                self.budget.consume(is_retry=attempt > 0)
                with self._attempts_lock:
                    self.attempts_made += 1

                try:
                    return fn(current_timeout)
                except Exception as exc:
                    err, is_retryable, retry_after = classify_error(exc, self.provider_name)
                    is_last_attempt = attempt >= max_attempts - 1
                    if not is_retryable or is_last_attempt:
                        raise err from exc
                    captured_exc = exc

            self.budget.ensure_available(is_retry=True)
            delay = calculate_backoff(attempt, self.config, retry_after)
            elapsed_now = self.clock() - start_time
            if self.config.timeout_budget is not None:
                if elapsed_now + delay >= self.config.timeout_budget:
                    raise ProviderTimeoutError(
                        f"{self.provider_name} request failed: timeout budget of "
                        f"{self.config.timeout_budget}s exceeded"
                    ) from captured_exc

            self.sleeper(delay)

        raise ProviderError(f"{self.provider_name} request failed: max retries exhausted")

    async def aexecute(
        self,
        afn: Callable[[float], Any],
        start_time: float | None = None,
        asleeper: Callable[[float], Any] | None = None,
    ) -> ModelResponse:
        import asyncio

        if start_time is None:
            start_time = self.clock()

        sleep_func = asleeper if asleeper is not None else asyncio.sleep
        async_sem = self._get_async_semaphore()

        max_attempts = 1 + self.config.max_retries
        for attempt in range(max_attempts):
            async with async_sem:
                elapsed = self.clock() - start_time
                if self.config.timeout_budget is not None:
                    remaining_budget = self.config.timeout_budget - elapsed
                    if remaining_budget <= 0:
                        raise ProviderTimeoutError(
                            f"{self.provider_name} request failed: timeout budget of {self.config.timeout_budget}s exceeded"
                        )
                    current_timeout = min(self.config.timeout, remaining_budget)
                else:
                    current_timeout = self.config.timeout

                self.budget.consume(is_retry=attempt > 0)
                with self._attempts_lock:
                    self.attempts_made += 1

                try:
                    return await afn(current_timeout)
                except Exception as exc:
                    err, is_retryable, retry_after = classify_error(exc, self.provider_name)
                    is_last_attempt = attempt >= max_attempts - 1
                    if not is_retryable or is_last_attempt:
                        raise err from exc
                    captured_exc = exc

            self.budget.ensure_available(is_retry=True)
            delay = calculate_backoff(attempt, self.config, retry_after)
            elapsed_now = self.clock() - start_time
            if self.config.timeout_budget is not None:
                if elapsed_now + delay >= self.config.timeout_budget:
                    raise ProviderTimeoutError(
                        f"{self.provider_name} request failed: timeout budget of {self.config.timeout_budget}s exceeded"
                    ) from captured_exc

            await sleep_func(delay)

        raise ProviderError(f"{self.provider_name} request failed: max retries exhausted")
