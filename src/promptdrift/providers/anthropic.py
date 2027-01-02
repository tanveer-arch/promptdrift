"""Anthropic Messages API adapter without SDK coupling."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from promptdrift.errors import ProviderAuthError, ProviderResponseError
from promptdrift.models.result import ModelResponse, ToolCall

from .base import Provider, normalize_tool_arguments
from .resilience import RequestBudget, ResilienceExecutor

ANTHROPIC_VERSION = "2023-06-01"
TOOL_USE_BLOCK_TYPES = frozenset({"tool_use", "server_tool_use", "mcp_tool_use"})


def _parse_message(payload: Any) -> tuple[str, list[ToolCall]]:
    """Extract text and tool-use blocks from a Messages API payload."""
    blocks = payload.get("content") if isinstance(payload, dict) else None
    texts = [
        block["text"]
        for block in (blocks or [])
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]
    tool_calls: list[ToolCall] = []
    for block in blocks or []:
        if not isinstance(block, dict) or block.get("type") not in TOOL_USE_BLOCK_TYPES:
            continue
        name = block.get("name")
        if not isinstance(name, str) or not name:
            raise ProviderResponseError("Anthropic response contained a tool call without a name")
        call_id = block.get("id")
        tool_calls.append(
            ToolCall(
                id=call_id if isinstance(call_id, str) else "",
                name=name,
                arguments=normalize_tool_arguments(block.get("input", {})),
            )
        )
    if not texts and not tool_calls:
        raise ProviderResponseError("Anthropic response had no text content or tool content")
    return "".join(texts), tool_calls


class AnthropicProvider(Provider):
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
            provider_name="Anthropic",
            clock=clock,
            sleeper=sleeper,
            budget=budget,
        )

    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        env_name = self.config.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the Anthropic provider."
            )
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            body = {
                "model": self.config.model,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if self.config.system:
                body["system"] = self.config.system
            response = httpx.post(
                (self.config.base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "content-type": "application/json",
                },
                json=body,
                timeout=timeout,
            )
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError:
                raise ProviderResponseError("Anthropic returned invalid JSON") from None
            output, tool_calls = _parse_message(payload)
            usage = payload.get("usage") or {}
            return ModelResponse(
                output=output,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                latency_ms=round((self.executor.clock() - start) * 1000, 2),
                model=self.config.model,
                provider="anthropic",
                resolved_model=payload.get("model"),
                system_fingerprint=None,
                estimated_cost_usd=None,
                tool_calls=tool_calls,
            )

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        env_name = self.config.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the Anthropic provider."
            )
        start = self.executor.clock()

        async def _attempt(timeout: float) -> ModelResponse:
            body = {
                "model": self.config.model,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            if self.config.system:
                body["system"] = self.config.system

            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    (self.config.base_url or "https://api.anthropic.com/v1").rstrip("/")
                    + "/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": ANTHROPIC_VERSION,
                        "content-type": "application/json",
                    },
                    json=body,
                )
                response.raise_for_status()
                payload = response.json()
                output, tool_calls = _parse_message(payload)
                usage = payload.get("usage") or {}
                return ModelResponse(
                    output=output,
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    latency_ms=round((self.executor.clock() - start) * 1000, 2),
                    model=self.config.model,
                    provider="anthropic",
                    resolved_model=payload.get("model"),
                    system_fingerprint=None,
                    estimated_cost_usd=None,
                    tool_calls=tool_calls,
                )

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res
