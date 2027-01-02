"""Small OpenAI Chat Completions adapter without SDK coupling."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from promptdrift.errors import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
)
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
            response = httpx.post(
                (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
                + "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": self.config.model,
                    "messages": [{"role": "user", "content": prompt}],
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
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
                    + "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": self.config.model,
                        "messages": [{"role": "user", "content": prompt}],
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

    def complete_stream(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        env_name = self.config.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the OpenAI provider."
            )
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            attempt_start = self.executor.clock()
            chunks: list[str] = []
            first_chunk_at: float | None = None
            resolved_model: str | None = None
            system_fingerprint: str | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            completed = False

            with httpx.stream(
                "POST",
                (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
                + "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": self.config.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_output_tokens,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    if self.executor.clock() - attempt_start > timeout:
                        raise ProviderTimeoutError(
                            "OpenAI streaming request exceeded timeout budget"
                        )
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            completed = True
                            break
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError as exc:
                            raise ProviderResponseError(
                                "OpenAI stream received malformed JSON record"
                            ) from exc
                        if first_chunk_at is None:
                            first_chunk_at = self.executor.clock()
                        if "error" in data:
                            err = data.get("error", {})
                            err_type = str(err.get("type", "")) if isinstance(err, dict) else ""
                            if "rate" in err_type.lower() or "overload" in err_type.lower():
                                raise ProviderRateLimitError(
                                    "OpenAI streaming request failed: rate limit or overload"
                                )
                            raise ProviderResponseError(
                                "OpenAI streaming request failed: provider error"
                            )
                        if not resolved_model and "model" in data:
                            resolved_model = data["model"]
                        if not system_fingerprint and "system_fingerprint" in data:
                            system_fingerprint = data["system_fingerprint"]
                        usage = data.get("usage")
                        if isinstance(usage, dict):
                            if input_tokens is None and usage.get("prompt_tokens") is not None:
                                input_tokens = usage.get("prompt_tokens")
                            if output_tokens is None and usage.get("completion_tokens") is not None:
                                output_tokens = usage.get("completion_tokens")
                        choices = data.get("choices", [])
                        if choices:
                            if choices[0].get("finish_reason") in ("stop", "length", "tool_calls"):
                                completed = True
                            delta = choices[0].get("delta", {})
                            content = delta.get("content")
                            if content:
                                chunks.append(content)

            if not completed:
                raise ProviderTransportError(
                    "OpenAI stream ended prematurely without terminal completion marker"
                )

            ttft_ms = (
                round((first_chunk_at - start) * 1000, 2) if first_chunk_at is not None else None
            )
            output = "".join(chunks)
            return ModelResponse(
                output=output,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round((self.executor.clock() - start) * 1000, 2),
                ttft_ms=ttft_ms,
                model=self.config.model,
                provider="openai",
                resolved_model=resolved_model,
                system_fingerprint=system_fingerprint,
                estimated_cost_usd=None,
            )

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete_stream(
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
            attempt_start = self.executor.clock()
            chunks: list[str] = []
            first_chunk_at: float | None = None
            resolved_model: str | None = None
            system_fingerprint: str | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            completed = False

            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
                    + "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": self.config.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_tokens": max_output_tokens,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if self.executor.clock() - attempt_start > timeout:
                            raise ProviderTimeoutError(
                                "OpenAI streaming request exceeded timeout budget"
                            )
                        if line.startswith("data: "):
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                completed = True
                                break
                            try:
                                data = json.loads(data_str)
                            except json.JSONDecodeError as exc:
                                raise ProviderResponseError(
                                    "OpenAI stream received malformed JSON record"
                                ) from exc
                            if first_chunk_at is None:
                                first_chunk_at = self.executor.clock()
                            if "error" in data:
                                err = data.get("error", {})
                                err_type = str(err.get("type", "")) if isinstance(err, dict) else ""
                                if "rate" in err_type.lower() or "overload" in err_type.lower():
                                    raise ProviderRateLimitError(
                                        "OpenAI streaming request failed: rate limit or overload"
                                    )
                                raise ProviderResponseError(
                                    "OpenAI streaming request failed: provider error"
                                )
                            if not resolved_model and "model" in data:
                                resolved_model = data["model"]
                            if not system_fingerprint and "system_fingerprint" in data:
                                system_fingerprint = data["system_fingerprint"]
                            usage = data.get("usage")
                            if isinstance(usage, dict):
                                if input_tokens is None and usage.get("prompt_tokens") is not None:
                                    input_tokens = usage.get("prompt_tokens")
                                if (
                                    output_tokens is None
                                    and usage.get("completion_tokens") is not None
                                ):
                                    output_tokens = usage.get("completion_tokens")
                            choices = data.get("choices", [])
                            if choices:
                                if choices[0].get("finish_reason") in (
                                    "stop",
                                    "length",
                                    "tool_calls",
                                ):
                                    completed = True
                                delta = choices[0].get("delta", {})
                                content = delta.get("content")
                                if content:
                                    chunks.append(content)

            if not completed:
                raise ProviderTransportError(
                    "OpenAI stream ended prematurely without terminal completion marker"
                )

            ttft_ms = (
                round((first_chunk_at - start) * 1000, 2) if first_chunk_at is not None else None
            )
            output = "".join(chunks)
            return ModelResponse(
                output=output,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round((self.executor.clock() - start) * 1000, 2),
                ttft_ms=ttft_ms,
                model=self.config.model,
                provider="openai",
                resolved_model=resolved_model,
                system_fingerprint=system_fingerprint,
                estimated_cost_usd=None,
            )

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res
