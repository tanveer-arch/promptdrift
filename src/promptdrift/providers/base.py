"""Provider boundary used by the execution engine."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from promptdrift.models.result import ModelResponse, ToolCall


def _reject_json_constant(_token: str) -> Any:
    raise ValueError("non-standard JSON constant")


def normalize_tool_arguments(arguments: Any) -> dict[str, Any] | str:
    """Return tool arguments as a mapping, or the raw string when not an object.

    Provider-native objects are kept as mappings. JSON strings are parsed only when
    they contain an object; malformed JSON, non-standard constants, and non-object
    JSON values stay as the original string so schema evaluation fails
    deterministically instead of turning an invalid payload into an empty mapping.
    """
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments, parse_constant=_reject_json_constant)
        except ValueError:
            return arguments
        return parsed if isinstance(parsed, dict) else arguments
    try:
        return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return repr(arguments)


def normalize_tool_call(value: Any) -> ToolCall | None:
    """Normalize a provider tool call, ignoring entries without a usable name."""
    if not isinstance(value, dict):
        return None
    name = value.get("name")
    if not isinstance(name, str) or not name:
        return None
    call_id = value.get("id")
    return ToolCall(
        id=call_id if isinstance(call_id, str) else "",
        name=name,
        arguments=normalize_tool_arguments(value.get("arguments", {})),
    )


class Provider(ABC):
    @abstractmethod
    def complete(self, prompt: str, *, temperature: float, max_output_tokens: int) -> ModelResponse:
        """Return a normalized model response or raise ProviderError."""

    async def acomplete(
        self, prompt: str, *, temperature: float, max_output_tokens: int
    ) -> ModelResponse:
        """Return a normalized model response asynchronously or raise ProviderError."""
        return self.complete(prompt, temperature=temperature, max_output_tokens=max_output_tokens)
