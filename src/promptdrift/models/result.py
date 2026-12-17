"""Normalized run and report results, independent of presentation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from .provenance import Provenance


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    output: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float = Field(ge=0)
    model: str
    provider: str
    resolved_model: str | None = None
    system_fingerprint: str | None = None
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def omit_empty_metadata(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if not self.metadata:
            data.pop("metadata", None)
        return data


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passed: bool
    assertion: str
    expected: Any = None
    actual: Any = None
    reason: str
    severity: Literal["fail", "warn"] = "fail"
    turn: int | None = Field(default=None, ge=1)

    @model_serializer(mode="wrap")
    def omit_absent_turn(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.turn is None:
            data.pop("turn", None)
        return data


class TurnRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn: int = Field(ge=1)
    output: str
    output_hash: str
    latency_ms: float = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0)
    evaluations: list[EvaluationResult] = Field(default_factory=list)
    status: Literal["PASS", "WARN", "FAIL"] = "PASS"


class TestRun(BaseModel):
    __test__ = False
    model_config = ConfigDict(extra="forbid")
    test_id: str
    provider: str
    model: str
    input: str
    output: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    provenance: Provenance | None = None
    evaluations: list[EvaluationResult] = Field(default_factory=list)
    turns: list[TurnRun] = Field(default_factory=list)
    status: Literal["PASS", "WARN", "FAIL"] = "PASS"

    @model_serializer(mode="wrap")
    def omit_empty_turns(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if not self.turns:
            data.pop("turns", None)
        return data


class RegressionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    provider: str
    model: str
    tests: list[TestRun]
    baseline_path: str | None = None
    duration_ms: float = 0

    @property
    def counts(self) -> dict[str, int]:
        return {
            status: sum(test.status == status for test in self.tests)
            for status in ("PASS", "WARN", "FAIL")
        }
