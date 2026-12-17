"""Anthropic Messages API adapter without SDK coupling."""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import httpx

from promptdrift.errors import ProviderAuthError, ProviderResponseError
from promptdrift.models.result import ModelResponse

from .base import Provider, validate_messages_payload
from .resilience import RequestBudget, ResilienceExecutor

ANTHROPIC_VERSION = "2023-06-01"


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
        return self.complete_messages(
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    def _prepare_request(
        self, messages: list[dict[str, str]]
    ) -> tuple[list[str], list[dict[str, str]], str]:
        normalized = validate_messages_payload(messages, "Anthropic")
        system_parts: list[str] = [self.config.system] if self.config.system else []
        conversation: list[dict[str, str]] = []
        seen_non_system = False
        expected_role = "user"
        for message in normalized:
            if message["role"] == "system":
                if seen_non_system:
                    raise ProviderResponseError(
                        "Anthropic supports system messages only as leading turns."
                    )
                system_parts.append(message["content"])
                continue
            seen_non_system = True
            if message["role"] != expected_role:
                raise ProviderResponseError(
                    "Anthropic requires alternating user/assistant messages starting with user."
                )
            conversation.append(message)
            expected_role = "assistant" if expected_role == "user" else "user"
        if not conversation:
            raise ProviderResponseError("Anthropic requires at least one non-system user message.")

        env_name = self.config.api_key_env or "ANTHROPIC_API_KEY"
        api_key = os.environ.get(env_name)
        if not api_key:
            raise ProviderAuthError(
                f"{env_name} is not set. Set it before using the Anthropic provider."
            )
        return system_parts, conversation, api_key

    def _build_response(self, response: httpx.Response, *, start: float) -> ModelResponse:
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError:
            raise ProviderResponseError("Anthropic returned invalid JSON") from None
        blocks = payload.get("content") if isinstance(payload, dict) else None
        texts = [
            block["text"]
            for block in (blocks or [])
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        if not texts:
            raise ProviderResponseError("Anthropic response had no text content")
        usage = payload.get("usage") or {}
        return ModelResponse(
            output="".join(texts),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            latency_ms=round((self.executor.clock() - start) * 1000, 2),
            model=self.config.model,
            provider="anthropic",
            resolved_model=payload.get("model"),
            system_fingerprint=None,
            estimated_cost_usd=None,
        )

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> ModelResponse:
        system_parts, conversation, api_key = self._prepare_request(messages)
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            body: dict = {
                "model": self.config.model,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
                "messages": conversation,
            }
            if system_parts:
                body["system"] = "\n\n".join(system_parts)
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
            return self._build_response(response, start=start)

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        return await self.acomplete_messages(
            [{"role": "user", "content": prompt}],
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

    async def acomplete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> ModelResponse:
        system_parts, conversation, api_key = self._prepare_request(messages)
        start = self.executor.clock()

        async def _attempt(timeout: float) -> ModelResponse:
            body: dict = {
                "model": self.config.model,
                "max_tokens": max_output_tokens,
                "temperature": temperature,
                "messages": conversation,
            }
            if system_parts:
                body["system"] = "\n\n".join(system_parts)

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
                return self._build_response(response, start=start)

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res
