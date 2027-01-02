"""Small OpenAI Chat Completions adapter without SDK coupling."""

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


def _call_id(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _parse_function_call(function: Any, call_id: Any = None) -> ToolCall:
    if not isinstance(function, dict):
        raise ProviderResponseError("OpenAI response contained a tool call without a function")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ProviderResponseError("OpenAI response contained a tool call without a name")
    return ToolCall(
        id=_call_id(call_id),
        name=name,
        arguments=normalize_tool_arguments(function.get("arguments", {})),
    )


def _parse_custom_call(custom: Any, call_id: Any = None) -> ToolCall:
    if not isinstance(custom, dict):
        raise ProviderResponseError("OpenAI response contained a custom tool call without details")
    name = custom.get("name")
    if not isinstance(name, str) or not name:
        raise ProviderResponseError("OpenAI response contained a tool call without a name")
    return ToolCall(
        id=_call_id(call_id),
        name=name,
        arguments=normalize_tool_arguments(custom.get("input", {})),
    )


def _parse_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    raw_calls = message.get("tool_calls")
    tool_calls: list[ToolCall] = []
    if raw_calls is not None:
        if not isinstance(raw_calls, list):
            raise ProviderResponseError("OpenAI response contained malformed tool_calls")
        for item in raw_calls:
            if not isinstance(item, dict):
                raise ProviderResponseError("OpenAI response contained a malformed tool call")
            if item.get("type") == "custom":
                tool_calls.append(_parse_custom_call(item.get("custom"), item.get("id")))
            elif isinstance(item.get("function"), dict):
                tool_calls.append(_parse_function_call(item.get("function"), item.get("id")))
            else:
                raise ProviderResponseError("OpenAI response contained an unsupported tool call")
    # The legacy single-call field must not be mistaken for a text-only response.
    legacy = message.get("function_call")
    if legacy is not None:
        tool_calls.append(_parse_function_call(legacy))
    return tool_calls


def _parse_completion(payload: dict[str, Any]) -> tuple[str, list[ToolCall]]:
    """Extract text and normalized tool calls from a Chat Completions payload."""
    message = payload["choices"][0]["message"]
    tool_calls = _parse_tool_calls(message)
    content = message.get("content")
    if isinstance(content, str):
        return content, tool_calls
    if content is None and tool_calls:
        return "", tool_calls
    raise ValueError("Expected text content or tool calls")


class OpenAIProvider(Provider):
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
            provider_name="OpenAI",
            clock=clock,
            sleeper=sleeper,
            budget=budget,
        )

    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        env_name = self.config.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the OpenAI provider."
            )
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            messages = [{"role": "user", "content": prompt}]
            if self.config.system:
                messages.insert(0, {"role": "system", "content": self.config.system})
            response = httpx.post(
                (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
                + "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": self.config.model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_output_tokens,
                },
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()
            usage = payload.get("usage", {})
            output, tool_calls = _parse_completion(payload)
            return ModelResponse(
                output=output,
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                latency_ms=round((self.executor.clock() - start) * 1000, 2),
                model=self.config.model,
                provider="openai",
                resolved_model=payload.get("model"),
                system_fingerprint=payload.get("system_fingerprint"),
                estimated_cost_usd=None,
                tool_calls=tool_calls,
            )

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        env_name = self.config.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the OpenAI provider."
            )
        start = self.executor.clock()

        async def _attempt(timeout: float) -> ModelResponse:
            messages = [{"role": "user", "content": prompt}]
            if self.config.system:
                messages.insert(0, {"role": "system", "content": self.config.system})
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
                    + "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": self.config.model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_output_tokens,
                    },
                )
                response.raise_for_status()
                payload = response.json()
                usage = payload.get("usage", {})
                output, tool_calls = _parse_completion(payload)
                return ModelResponse(
                    output=output,
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_ms=round((self.executor.clock() - start) * 1000, 2),
                    model=self.config.model,
                    provider="openai",
                    resolved_model=payload.get("model"),
                    system_fingerprint=payload.get("system_fingerprint"),
                    estimated_cost_usd=None,
                    tool_calls=tool_calls,
                )

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res
