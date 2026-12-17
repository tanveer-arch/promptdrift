"""Provider boundary used by the execution engine."""

from __future__ import annotations

from abc import ABC, abstractmethod

from promptdrift.errors import ProviderResponseError
from promptdrift.models.result import ModelResponse


def validate_messages_payload(
    messages: list[dict[str, str]],
    provider_name: str,
) -> list[dict[str, str]]:
    """Validate and copy a list of {role, content} chat messages before making provider calls."""
    if not isinstance(messages, list) or not messages:
        raise ProviderResponseError(f"{provider_name} messages cannot be empty.")
    normalized: list[dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            raise ProviderResponseError(f"{provider_name} message must be a mapping.")
        role = item.get("role")
        content = item.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ProviderResponseError(f"{provider_name} message has invalid role or content.")
        normalized.append({"role": role, "content": content})
    return normalized


class Provider(ABC):
    @abstractmethod
    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        """Return a normalized model response or raise ProviderError."""

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        """Return a normalized model response asynchronously or raise ProviderError."""
        return self.complete(prompt, temperature=temperature, max_output_tokens=max_output_tokens)

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> ModelResponse:
        """Return a normalized model response for multi-turn messages or raise ProviderError."""
        raise ProviderResponseError(f"{type(self).__name__} does not support multi-turn messages.")

    async def acomplete_messages(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
    ) -> ModelResponse:
        """Return a normalized model response asynchronously for multi-turn messages."""
        return self.complete_messages(
            messages, temperature=temperature, max_output_tokens=max_output_tokens
        )
