"""Models representing declarative test contracts."""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from typing import Any, Literal

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field, model_validator

ASSERTION_TYPES = {
    "exact_match",
    "contains",
    "not_contains",
    "contains_all",
    "contains_any",
    "starts_with",
    "ends_with",
    "regex",
    "not_regex",
    "json_valid",
    "json_schema",
    "min_length",
    "max_length",
    "max_tokens",
    "latency_ms",
    "cost_usd",
    "tool_called",
    "tool_arguments_schema",
    "no_tool_called",
}


class Assertion(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    type: Literal[
        "exact_match",
        "contains",
        "not_contains",
        "contains_all",
        "contains_any",
        "starts_with",
        "ends_with",
        "regex",
        "not_regex",
        "json_valid",
        "json_schema",
        "min_length",
        "max_length",
        "max_tokens",
        "latency_ms",
        "cost_usd",
        "tool_called",
        "tool_arguments_schema",
        "no_tool_called",
    ]
    value: Any | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    name: str | None = None
    tolerance_percent: float | None = Field(default=None, ge=0)
    severity: Literal["fail", "warn"] = "fail"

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
        if self.type == "tool_called":
            if not self.name:
                raise ValueError("tool_called assertions require a tool name")
            if self.schema_ is not None or self.value is not None:
                raise ValueError("tool_called assertions only accept a name")
        if self.type == "tool_arguments_schema":
            if not self.name:
                raise ValueError("tool_arguments_schema assertions require a tool name")
            if self.schema_ is None:
                raise ValueError("tool_arguments_schema assertions require a schema")
            try:
                validator_for(self.schema_).check_schema(self.schema_)
            except SchemaError as exc:
                raise ValueError("Invalid JSON schema") from exc
            _check_local_references(self.schema_)
            if self.value is not None:
                raise ValueError("tool_arguments_schema assertions do not accept a value")
        if self.type == "no_tool_called" and (
            self.name is not None or self.schema_ is not None or self.value is not None
        ):
            raise ValueError("no_tool_called assertions do not accept a name, schema, or value")
        if (
            self.type
            not in {
                "json_valid",
                "json_schema",
                "tool_called",
                "tool_arguments_schema",
                "no_tool_called",
            }
            and self.value is None
        ):
            raise ValueError(f"{self.type} assertions require a value")
        if self.type == "not_contains" and (
            isinstance(self.value, Collection) and not isinstance(self.value, str)
        ):
            raise ValueError("not_contains assertions require a scalar value, not a collection")
        if self.type in {"contains_all", "contains_any"} and (
            not isinstance(self.value, list)
            or not self.value
            or not all(isinstance(item, str) for item in self.value)
        ):
            raise ValueError(f"{self.type} assertions require a non-empty list of strings")
        if self.type in {"starts_with", "ends_with"}:
            if isinstance(self.value, bool) or not isinstance(self.value, (str, int, float)):
                raise ValueError(f"{self.type} assertions require a string or numeric value")
            if isinstance(self.value, float) and not math.isfinite(self.value):
                raise ValueError(f"{self.type} assertions require a finite value")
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
        # Tool assertions use `name` for the tool, so include the assertion type to
        # keep multiple contracts on the same tool distinct in reports and baselines.
        if self.name and self.type in {"tool_called", "tool_arguments_schema"}:
            return f"{self.type}:{self.name}"
        return self.name or self.type


REFERENCE_KEYWORDS = frozenset({"$ref", "$dynamicRef", "$recursiveRef"})
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "patternProperties", "definitions", "$defs", "dependentSchemas", "dependencies"}
)
_SCHEMA_LIST_KEYWORDS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_SINGLE_KEYWORDS = frozenset(
    {
        "additionalProperties",
        "additionalItems",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contains",
        "propertyNames",
        "if",
        "then",
        "else",
        "not",
        "items",
        "contentSchema",
        "extends",
        "disallow",
        "type",
    }
)


def _resolve_local_reference(root: Any, reference: str) -> Any:
    """Resolve a local JSON Pointer fragment against the root schema."""
    if reference == "#":
        return root
    if not reference.startswith("#/"):
        return None
    current = root
    for raw_token in reference[2:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and token in current:
            current = current[token]
        elif isinstance(current, list) and token.isdigit():
            index = int(token)
            if index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def _check_local_references(
    value: Any, *, root: Any = None, visited: set[str] | None = None
) -> None:
    """Block remote references at schema positions, not inside literal data.

    Traversing every mapping would reject valid schemas whose ``const``, ``enum``,
    ``default`` or ``examples`` contain a literal ``$ref`` key. Local references
    are followed so a schema reached through a pointer is still checked.
    """
    if not isinstance(value, dict):
        return
    if root is None:
        root = value
    if visited is None:
        visited = set()
    for key, item in value.items():
        if key in REFERENCE_KEYWORDS and isinstance(item, str):
            if not item.startswith("#"):
                raise ValueError("JSON schema references must be local fragments (#...)")
            if item in visited:
                continue
            visited.add(item)
            target = _resolve_local_reference(root, item)
            if target is not None:
                _check_local_references(target, root=root, visited=visited)
    for keyword, item in value.items():
        if keyword in _SCHEMA_MAP_KEYWORDS and isinstance(item, dict):
            for subschema in item.values():
                _check_local_references(subschema, root=root, visited=visited)
        elif keyword in _SCHEMA_LIST_KEYWORDS and isinstance(item, list):
            for subschema in item:
                _check_local_references(subschema, root=root, visited=visited)
        elif keyword in _SCHEMA_SINGLE_KEYWORDS:
            if isinstance(item, dict):
                _check_local_references(item, root=root, visited=visited)
            elif isinstance(item, list):  # Draft-07 tuple form of `items`.
                for subschema in item:
                    _check_local_references(subschema, root=root, visited=visited)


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


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    prompt: str | None = None
    prompt_text: str | None = None
    variables: dict[str, Any] = Field(default_factory=dict)
    request_envelope: RequestEnvelope | None = None
    assertions: list[Assertion] = Field(default_factory=list)
    evaluators: list[Evaluator] = Field(default_factory=list)
    output: OutputConfig = Field(default_factory=OutputConfig)
    thresholds: dict[Literal["latency_ms", "cost_usd"], Threshold | float] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_prompt_source(self) -> TestCase:
        """Enforce mutual exclusivity between file path ('prompt') and inline string ('prompt_text')."""
        if (self.prompt is None and self.prompt_text is None) or (
            self.prompt is not None and self.prompt_text is not None
        ):
            raise ValueError("Exactly one of 'prompt' or 'prompt_text' must be provided")
        return self

    @model_validator(mode="after")
    def reject_unimplemented_evaluators(self) -> TestCase:
        if self.evaluators:
            raise ValueError(
                "optional evaluators are not available; use deterministic assertions instead"
            )
        return self
