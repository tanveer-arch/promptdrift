"""Anthropic Messages API adapter without SDK coupling."""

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

    def complete_stream(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        env_name = self.config.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the Anthropic provider."
            )
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            attempt_start = self.executor.clock()
            body = {
                "model": self.config.model,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            }
            if self.config.system:
                body["system"] = self.config.system

            chunks: list[str] = []
            first_chunk_at: float | None = None
            resolved_model: str | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            has_text_block = False
            completed = False

            with httpx.stream(
                "POST",
                (self.config.base_url or "https://api.anthropic.com/v1").rstrip("/") + "/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": ANTHROPIC_VERSION,
                    "content-type": "application/json",
                },
                json=body,
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    if self.executor.clock() - attempt_start > timeout:
                        raise ProviderTimeoutError(
                            "Anthropic streaming request exceeded timeout budget"
                        )
                    data_str = line[6:].strip()
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise ProviderResponseError(
                            "Anthropic stream received malformed JSON record"
                        ) from exc
                    if first_chunk_at is None:
                        first_chunk_at = self.executor.clock()
                    event_type = data.get("type")
                    if event_type == "error":
                        err_data = data.get("error", {})
                        err_type = (
                            str(err_data.get("type", "")) if isinstance(err_data, dict) else ""
                        )
                        if "api_error" in err_type.lower():
                            raise ProviderTransportError(
                                "Anthropic streaming request failed: api_error"
                            )
                        if "overload" in err_type.lower() or "rate" in err_type.lower():
                            raise ProviderRateLimitError(
                                "Anthropic streaming request was rate-limited or overloaded"
                            )
                        raise ProviderResponseError(
                            "Anthropic streaming request failed: provider error"
                        )
                    if event_type == "message_start":
                        msg = data.get("message", {})
                        if "model" in msg:
                            resolved_model = msg["model"]
                        usage = msg.get("usage", {})
                        if isinstance(usage, dict) and "input_tokens" in usage:
                            input_tokens = usage["input_tokens"]
                    elif event_type == "content_block_start":
                        if data.get("content_block", {}).get("type") == "text":
                            has_text_block = True
                    elif event_type == "content_block_delta":
                        has_text_block = True
                        delta = data.get("delta", {})
                        text = delta.get("text")
                        if text:
                            chunks.append(text)
                    elif event_type == "message_delta":
                        usage = data.get("usage", {})
                        if isinstance(usage, dict) and "output_tokens" in usage:
                            output_tokens = usage["output_tokens"]
                    elif event_type == "message_stop":
                        completed = True

            if not completed:
                raise ProviderTransportError(
                    "Anthropic stream ended prematurely without message_stop"
                )
            if not has_text_block:
                raise ProviderResponseError("Anthropic response had no text content")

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
                provider="anthropic",
                resolved_model=resolved_model,
            )

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete_stream(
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
            attempt_start = self.executor.clock()
            body = {
                "model": self.config.model,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
            }
            if self.config.system:
                body["system"] = self.config.system

            chunks: list[str] = []
            first_chunk_at: float | None = None
            resolved_model: str | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            has_text_block = False
            completed = False

            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    (self.config.base_url or "https://api.anthropic.com/v1").rstrip("/")
                    + "/messages",
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": ANTHROPIC_VERSION,
                        "content-type": "application/json",
                    },
                    json=body,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        if self.executor.clock() - attempt_start > timeout:
                            raise ProviderTimeoutError(
                                "Anthropic streaming request exceeded timeout budget"
                            )
                        data_str = line[6:].strip()
                        try:
                            data = json.loads(data_str)
                        except json.JSONDecodeError as exc:
                            raise ProviderResponseError(
                                "Anthropic stream received malformed JSON record"
                            ) from exc
                        if first_chunk_at is None:
                            first_chunk_at = self.executor.clock()
                        event_type = data.get("type")
                        if event_type == "error":
                            err_data = data.get("error", {})
                            err_type = (
                                str(err_data.get("type", "")) if isinstance(err_data, dict) else ""
                            )
                            if "api_error" in err_type.lower():
                                raise ProviderTransportError(
                                    "Anthropic streaming request failed: api_error"
                                )
                            if "overload" in err_type.lower() or "rate" in err_type.lower():
                                raise ProviderRateLimitError(
                                    "Anthropic streaming request was rate-limited or overloaded"
                                )
                            raise ProviderResponseError(
                                "Anthropic streaming request failed: provider error"
                            )
                        if event_type == "message_start":
                            msg = data.get("message", {})
                            if "model" in msg:
                                resolved_model = msg["model"]
                            usage = msg.get("usage", {})
                            if isinstance(usage, dict) and "input_tokens" in usage:
                                input_tokens = usage["input_tokens"]
                        elif event_type == "content_block_start":
                            if data.get("content_block", {}).get("type") == "text":
                                has_text_block = True
                        elif event_type == "content_block_delta":
                            has_text_block = True
                            delta = data.get("delta", {})
                            text = delta.get("text")
                            if text:
                                chunks.append(text)
                        elif event_type == "message_delta":
                            usage = data.get("usage", {})
                            if isinstance(usage, dict) and "output_tokens" in usage:
                                output_tokens = usage["output_tokens"]
                        elif event_type == "message_stop":
                            completed = True

            if not completed:
                raise ProviderTransportError(
                    "Anthropic stream ended prematurely without message_stop"
                )
            if not has_text_block:
                raise ProviderResponseError("Anthropic response had no text content")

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
                provider="anthropic",
                resolved_model=resolved_model,
            )

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res
