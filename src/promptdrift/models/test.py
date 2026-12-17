"""Models representing declarative test contracts."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

ASSERTION_TYPES = {
    "exact_match",
    "contains",
    "not_contains",
    "contains_all",
    "contains_any",
    "regex",
    "not_regex",
    "json_valid",
    "json_schema",
    "min_length",
    "max_length",
    "max_tokens",
    "latency_ms",
    "cost_usd",
}


class Assertion(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    type: Literal[
        "exact_match",
        "contains",
        "not_contains",
        "contains_all",
        "contains_any",
        "regex",
        "not_regex",
        "json_valid",
        "json_schema",
        "min_length",
        "max_length",
        "max_tokens",
        "latency_ms",
        "cost_usd",
    ]
    value: Any | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    name: str | None = None
    tolerance_percent: float | None = Field(default=None, ge=0)
    severity: Literal["fail", "warn"] = "fail"
    turn: int | Literal["all_turns"] | None = None

    @field_validator("turn", mode="before")
    @classmethod
    def validate_turn_type(cls, value: Any) -> Any:
        if value is None or value == "all_turns":
            return value
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("turn must be a positive integer (>= 1) or 'all_turns'")
        return value

    @model_serializer(mode="wrap")
    def omit_absent_turn(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Keep contract_hash for single-turn assertions byte-identical to earlier v3 baselines.
        data = handler(self)
        if self.turn is None:
            data.pop("turn", None)
        return data

    @model_validator(mode="after")
    def validate_payload(self) -> Assertion:
        if self.type == "json_schema":
            if self.schema_ is None:
                raise ValueError("json_schema assertions require a schema")
            try:
                validator_for(self.schema_).check_schema(self.schema_)
            except SchemaError as exc:
                raise ValueError("Invalid JSON schema") from exc
            _check_local_references(self.schema_)
        if self.type not in {"json_valid", "json_schema"} and self.value is None:
            raise ValueError(f"{self.type} assertions require a value")
        if self.type in {"contains_all", "contains_any"} and (
            not isinstance(self.value, list)
            or not all(isinstance(item, str) for item in self.value)
        ):
            raise ValueError(f"{self.type} assertions require a list of strings")
        if self.type in {"regex", "not_regex"}:
            try:
                re.compile(str(self.value))
            except re.error as exc:
                raise ValueError("Invalid regex") from exc
        if self.type in {"min_length", "max_length", "max_tokens", "latency_ms", "cost_usd"}:
            if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
                raise ValueError("Numeric assertions require a non-negative number")
            if not math.isfinite(self.value) or self.value < 0:
                raise ValueError("Numeric assertions require a finite non-negative number")
            if (
                self.type in {"min_length", "max_length", "max_tokens"}
                and int(self.value) != self.value
            ):
                raise ValueError("Length and token assertions require an integer")
        return self

    @property
    def label(self) -> str:
        return self.name or self.type


def _check_local_references(value: Any) -> None:
    """Schemas must not retrieve remote resources while evaluating provider output."""
    if isinstance(value, dict):
        for key, item in value.items():
            if (
                key in {"$ref", "$dynamicRef", "$recursiveRef"}
                and isinstance(item, str)
                and not item.startswith("#")
            ):
                raise ValueError("JSON schema references must be local fragments (#...)")
            _check_local_references(item)
    elif isinstance(value, list):
        for item in value:
            _check_local_references(item)


class Evaluator(BaseModel):
    """Reserved model for a future explicit probabilistic evaluator extension."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["semantic_similarity", "llm_judge", "similarity"]
    threshold: float | None = Field(default=None, ge=0, le=1)
    provider: str | None = None
    model: str | None = None


class OutputConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["text", "json"] = "text"


class Threshold(BaseModel):
    model_config = ConfigDict(extra="forbid")
    warn: float | None = Field(default=None, ge=0)
    fail: float | None = Field(default=None, ge=0)


class ToolSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class RequestEnvelope(BaseModel):
    """Declared request context for provenance only; it is never sent to a provider."""

    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    system: str | None = None
    tools: list[ToolSchema] = Field(default_factory=list)
    retrieval_context: dict[str, Any] = Field(default_factory=dict)
    uncaptured: list[str] = Field(
        default_factory=list,
        description="Explicitly declared unmonitored dimensions (e.g. ['retrieval_ranking', 'embedding_model'])",
    )

    @model_validator(mode="after")
    def reject_duplicate_tools(self) -> RequestEnvelope:
        names = [tool.name for tool in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("request_envelope tool names must be unique")
        return self


class _MessageSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str | None = None
    template: str | None = None

    @model_validator(mode="after")
    def validate_source(self) -> _MessageSource:
        if (self.content is None) == (self.template is None):
            raise ValueError("must define exactly one of 'content' or 'template'")
        if self.template is not None and not self.template.strip():
            raise ValueError("template path cannot be empty")
        return self


class ChatMessage(_MessageSource):
    """A single pre-populated turn in a multi-turn conversation input."""

    role: Literal["system", "user", "assistant"]


class ScriptedTurn(_MessageSource):
    """A scripted user follow-up reply executed after the preceding assistant response."""

    role: Literal["user"] = "user"


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    prompt: str | None = None
    prompt_text: str | None = None
    messages: list[ChatMessage] | None = None
    turns: list[ScriptedTurn] = Field(default_factory=list)
    variables: dict[str, Any] = Field(default_factory=dict)
    request_envelope: RequestEnvelope | None = None
    assertions: list[Assertion] = Field(default_factory=list)
    evaluators: list[Evaluator] = Field(default_factory=list)
    output: OutputConfig = Field(default_factory=OutputConfig)
    thresholds: dict[Literal["latency_ms", "cost_usd"], Threshold | float] = Field(
        default_factory=dict
    )

    @property
    def is_multi_turn(self) -> bool:
        return self.messages is not None or bool(self.turns)

    @model_validator(mode="after")
    def validate_test_case(self) -> TestCase:
        """Enforce input exclusivity, multi-turn role rules, and assertion turn bounds."""
        if self.evaluators:
            raise ValueError(
                "optional evaluators are not available; use deterministic assertions instead"
            )
        source_count = sum(
            field is not None for field in (self.prompt, self.prompt_text, self.messages)
        )
        if source_count != 1:
            raise ValueError(
                "Exactly one of 'prompt', 'prompt_text', or 'messages' must be provided"
            )
        if self.prompt is not None and not self.prompt.strip():
            raise ValueError("test case prompt path cannot be empty")
        if self.messages is not None:
            if not self.messages:
                raise ValueError("messages list cannot be empty")
            seen_non_system = False
            expected_role = "user"
            for idx, message in enumerate(self.messages):
                if message.role == "system":
                    if seen_non_system:
                        raise ValueError(
                            f"messages[{idx}]: system messages are only allowed at the start of the conversation"
                        )
                    continue
                seen_non_system = True
                if message.role != expected_role:
                    raise ValueError(
                        f"messages[{idx}]: expected role '{expected_role}', got '{message.role}'"
                    )
                expected_role = "assistant" if expected_role == "user" else "user"
            if not seen_non_system:
                raise ValueError("messages must include at least one user message")
            if expected_role != "assistant":
                raise ValueError("messages must end with a user message")

        total_turns = 1 + len(self.turns)
        for idx, assertion in enumerate(self.assertions):
            if isinstance(assertion.turn, int) and assertion.turn > total_turns:
                raise ValueError(
                    f"assertions[{idx}].turn ({assertion.turn}) exceeds total assistant turns ({total_turns})"
                )
        return self

    @model_serializer(mode="wrap")
    def omit_absent_multi_turn_fields(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        if self.prompt_text is None:
            data.pop("prompt_text", None)
        if self.messages is None:
            data.pop("messages", None)
        if not self.turns:
            data.pop("turns", None)
        return data
