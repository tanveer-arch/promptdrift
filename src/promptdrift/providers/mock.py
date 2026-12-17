"""Deterministic local provider for examples, tests, and offline onboarding."""

from __future__ import annotations

import re
import time
from collections.abc import Callable

from promptdrift.models.result import ModelResponse

from .base import Provider, validate_messages_payload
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

    def _build_echo_response(
        self,
        text_to_echo: str,
        token_source: str,
        *,
        max_output_tokens: int,
        start: float,
        metadata: dict[str, int] | None = None,
    ) -> ModelResponse:
        output = re.sub(r"\s+", " ", text_to_echo).strip()
        output = output[: max_output_tokens * 4]
        return ModelResponse(
            output=output,
            input_tokens=max(1, len(token_source.split())),
            output_tokens=max(1, len(output.split())),
            latency_ms=round((self.executor.clock() - start) * 1000, 3),
            model=self.config.model,
            provider="mock",
            estimated_cost_usd=0.0,
            metadata=metadata or {},
        )

    def _echo(
        self,
        text_to_echo: str,
        token_source: str,
        *,
        max_output_tokens: int,
        metadata: dict[str, int] | None = None,
    ) -> ModelResponse:
        start = self.executor.clock()

        def _attempt(_timeout: float) -> ModelResponse:
            # The mock echoes explicit template values, making init usable without a network.
            return self._build_echo_response(
                text_to_echo,
                token_source,
                max_output_tokens=max_output_tokens,
                start=start,
                metadata=metadata,
            )

        return self.executor.execute(_attempt, start_time=start)

    async def _aecho(
        self,
        text_to_echo: str,
        token_source: str,
        *,
        max_output_tokens: int,
        metadata: dict[str, int] | None = None,
    ) -> ModelResponse:
        start = self.executor.clock()

        async def _attempt(_timeout: float) -> ModelResponse:
            return self._build_echo_response(
                text_to_echo,
                token_source,
                max_output_tokens=max_output_tokens,
                start=start,
                metadata=metadata,
            )

        return await self.executor.aexecute(_attempt, start_time=start)

    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        return self._echo(prompt, prompt, max_output_tokens=max_output_tokens)

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        return await self._aecho(prompt, prompt, max_output_tokens=max_output_tokens)

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> ModelResponse:
        normalized = validate_messages_payload(messages, "Mock")
        token_source = " ".join(message["content"] for message in normalized)
        return self._echo(
            normalized[-1]["content"],
            token_source,
            max_output_tokens=max_output_tokens,
            metadata={"turn_count": len(normalized)},
        )

    async def acomplete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> ModelResponse:
        normalized = validate_messages_payload(messages, "Mock")
        token_source = " ".join(message["content"] for message in normalized)
        return await self._aecho(
            normalized[-1]["content"],
            token_source,
            max_output_tokens=max_output_tokens,
            metadata={"turn_count": len(normalized)},
        )
