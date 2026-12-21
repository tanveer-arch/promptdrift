"""Deterministic local provider for examples, tests, and offline onboarding."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

from promptdrift.models.result import ModelResponse, ToolCall

from .base import Provider, normalize_tool_call
from .resilience import RequestBudget, ResilienceExecutor


def _scripted_response(prompt: str) -> tuple[str, list[ToolCall]]:
    """Read an optional offline fixture encoded in the mock prompt.

    Prompts that are not JSON objects with a ``tool_calls`` list keep the existing
    echo behaviour. Fixture prompts can also set ``output`` for the returned text.
    """
    try:
        payload = json.loads(prompt)
    except (ValueError, RecursionError):
        # Decoding limits (huge integers, deeply nested JSON) must keep the echo
        # fallback rather than surfacing as a provider failure.
        return prompt, []
    if not isinstance(payload, dict) or not isinstance(payload.get("tool_calls"), list):
        return prompt, []
    tool_calls = [
        call
        for item in payload["tool_calls"]
        for call in [normalize_tool_call(item)]
        if call is not None
    ]
    output = payload.get("output", "")
    return (output if isinstance(output, str) else ""), tool_calls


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
            response_text, tool_calls = _scripted_response(prompt)
            output = re.sub(r"\s+", " ", response_text).strip()
            output = output[: max_output_tokens * 4]
            return ModelResponse(
                output=output,
                input_tokens=max(1, len(prompt.split())),
                output_tokens=max(1, len(output.split())),
                latency_ms=round((self.executor.clock() - start) * 1000, 3),
                model=self.config.model,
                provider="mock",
                estimated_cost_usd=0.0,
                tool_calls=tool_calls,
            )

        return self.executor.execute(_attempt, start_time=start)

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        start = self.executor.clock()

        async def _attempt(_timeout: float) -> ModelResponse:
            response_text, tool_calls = _scripted_response(prompt)
            output = re.sub(r"\s+", " ", response_text).strip()
            output = output[: max_output_tokens * 4]
            return ModelResponse(
                output=output,
                input_tokens=max(1, len(prompt.split())),
                output_tokens=max(1, len(output.split())),
                latency_ms=round((self.executor.clock() - start) * 1000, 3),
                model=self.config.model,
                provider="mock",
                estimated_cost_usd=0.0,
                tool_calls=tool_calls,
            )

        return await self.executor.aexecute(_attempt, start_time=start)
