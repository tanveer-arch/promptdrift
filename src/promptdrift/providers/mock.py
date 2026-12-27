"""Deterministic local provider for examples, tests, and offline onboarding."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from promptdrift.models.result import ModelResponse

from .base import Provider
from .resilience import RequestBudget, ResilienceExecutor


class MockProvider(Provider):
    def __init__(
        self,
        config,
        executor: ResilienceExecutor | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
        budget: RequestBudget | None = None,
    ):
        self.config = config
        self.executor = executor or ResilienceExecutor(
            self.config.resilience,
            provider_name="Mock",
            clock=clock,
            sleeper=sleeper,
            budget=budget,
        )

    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        start = self.executor.clock()

        def _attempt(_timeout: float) -> ModelResponse:
            # The mock echoes explicit template values, making init usable without a network.
            output = re.sub(r"\s+", " ", prompt).strip()
            output = output[: max_output_tokens * 4]
            return ModelResponse(
                output=output,
                input_tokens=max(1, len(prompt.split())),
                output_tokens=max(1, len(output.split())),
                latency_ms=round((self.executor.clock() - start) * 1000, 3),
                model=self.config.model,
                provider="mock",
                estimated_cost_usd=0.0,
            )

        return self.executor.execute(_attempt, start_time=start)

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        start = self.executor.clock()

        async def _attempt(_timeout: float) -> ModelResponse:
            output = re.sub(r"\s+", " ", prompt).strip()
            output = output[: max_output_tokens * 4]
            return ModelResponse(
                output=output,
                input_tokens=max(1, len(prompt.split())),
                output_tokens=max(1, len(output.split())),
                latency_ms=round((self.executor.clock() - start) * 1000, 3),
                model=self.config.model,
                provider="mock",
                estimated_cost_usd=0.0,
            )

        return await self.executor.aexecute(_attempt, start_time=start)
