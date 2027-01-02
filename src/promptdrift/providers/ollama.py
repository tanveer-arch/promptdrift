"""Ollama generation adapter."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import httpx

from promptdrift.errors import (
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderTransportError,
)
from promptdrift.models.result import ModelResponse

from .base import Provider
from .resilience import RequestBudget, ResilienceExecutor


class OllamaProvider(Provider):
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
            provider_name="Ollama",
            clock=clock,
            sleeper=sleeper,
            budget=budget,
        )

    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            response = httpx.post(
                (self.config.base_url or "http://localhost:11434").rstrip("/") + "/api/generate",
                json={
                    "model": self.config.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": temperature, "num_predict": max_output_tokens},
                },
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()
            output = payload["response"]
            if not isinstance(output, str):
                raise ValueError("Expected a text completion")
            return ModelResponse(
                output=output,
                input_tokens=payload.get("prompt_eval_count"),
                output_tokens=payload.get("eval_count"),
                latency_ms=round((self.executor.clock() - start) * 1000, 2),
                model=self.config.model,
                provider="ollama",
                resolved_model=payload.get("model"),
                estimated_cost_usd=0.0,
            )

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        start = self.executor.clock()

        async def _attempt(timeout: float) -> ModelResponse:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    (self.config.base_url or "http://localhost:11434").rstrip("/")
                    + "/api/generate",
                    json={
                        "model": self.config.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {"temperature": temperature, "num_predict": max_output_tokens},
                    },
                )
                response.raise_for_status()
                payload = response.json()
                output = payload["response"]
                if not isinstance(output, str):
                    raise ValueError("Expected a text completion")
                return ModelResponse(
                    output=output,
                    input_tokens=payload.get("prompt_eval_count"),
                    output_tokens=payload.get("eval_count"),
                    latency_ms=round((self.executor.clock() - start) * 1000, 2),
                    model=self.config.model,
                    provider="ollama",
                    resolved_model=payload.get("model"),
                    estimated_cost_usd=0.0,
                )

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    def complete_stream(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        start = self.executor.clock()

        def _attempt(timeout: float) -> ModelResponse:
            attempt_start = self.executor.clock()
            chunks: list[str] = []
            first_chunk_at: float | None = None
            resolved_model: str | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            completed = False

            with httpx.stream(
                "POST",
                (self.config.base_url or "http://localhost:11434").rstrip("/") + "/api/generate",
                json={
                    "model": self.config.model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": temperature, "num_predict": max_output_tokens},
                },
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    if self.executor.clock() - attempt_start > timeout:
                        raise ProviderTimeoutError(
                            "Ollama streaming request exceeded timeout budget"
                        )
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ProviderResponseError(
                            "Ollama stream received malformed JSON record"
                        ) from exc
                    if "error" in data:
                        raise ProviderResponseError("Ollama stream error: provider reported error")
                    if not resolved_model and "model" in data:
                        resolved_model = data["model"]
                    chunk = data.get("response")
                    if chunk:
                        if first_chunk_at is None:
                            first_chunk_at = self.executor.clock()
                        chunks.append(chunk)
                    if data.get("done") is True:
                        completed = True
                        input_tokens = data.get("prompt_eval_count")
                        output_tokens = data.get("eval_count")

            if not completed:
                raise ProviderTransportError("Ollama stream ended prematurely without done marker")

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
                provider="ollama",
                resolved_model=resolved_model,
                estimated_cost_usd=0.0,
            )

        res = self.executor.execute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res

    async def acomplete_stream(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        start = self.executor.clock()

        async def _attempt(timeout: float) -> ModelResponse:
            attempt_start = self.executor.clock()
            chunks: list[str] = []
            first_chunk_at: float | None = None
            resolved_model: str | None = None
            input_tokens: int | None = None
            output_tokens: int | None = None
            completed = False

            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST",
                    (self.config.base_url or "http://localhost:11434").rstrip("/")
                    + "/api/generate",
                    json={
                        "model": self.config.model,
                        "prompt": prompt,
                        "stream": True,
                        "options": {"temperature": temperature, "num_predict": max_output_tokens},
                    },
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        if self.executor.clock() - attempt_start > timeout:
                            raise ProviderTimeoutError(
                                "Ollama streaming request exceeded timeout budget"
                            )
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ProviderResponseError(
                                "Ollama stream received malformed JSON record"
                            ) from exc
                        if "error" in data:
                            raise ProviderResponseError(
                                "Ollama stream error: provider reported error"
                            )
                        if not resolved_model and "model" in data:
                            resolved_model = data["model"]
                        chunk = data.get("response")
                        if chunk:
                            if first_chunk_at is None:
                                first_chunk_at = self.executor.clock()
                            chunks.append(chunk)
                        if data.get("done") is True:
                            completed = True
                            input_tokens = data.get("prompt_eval_count")
                            output_tokens = data.get("eval_count")

            if not completed:
                raise ProviderTransportError("Ollama stream ended prematurely without done marker")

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
                provider="ollama",
                resolved_model=resolved_model,
                estimated_cost_usd=0.0,
            )

        res = await self.executor.aexecute(_attempt, start_time=start)
        res.latency_ms = round((self.executor.clock() - start) * 1000, 2)
        return res
