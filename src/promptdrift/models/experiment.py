"""Configuration and content-free evidence for one paired experiment."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import Defaults, ProviderConfig, ResilienceConfig
from .provenance import Provenance

AssertionStatus = Literal["PASS", "WARN", "FAIL"]
ArmStatus = Literal["ok", "failed", "budget_exhausted", "incomparable"]
PairStatus = Literal["unchanged", "improvement", "regression", "mixed", "failed", "incomparable"]


class ExperimentArm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: ProviderConfig
    defaults: Defaults | None = None

    @model_validator(mode="after")
    def validate_limits(self) -> ExperimentArm:
        if self.provider.resilience.request_budget is not None:
            raise ValueError("set request_budget on the experiment, not individual arms")
        if self.provider.resilience.concurrency != 1:
            raise ValueError("paired experiments execute sequentially; set arm concurrency to 1")
        return self


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    control: ExperimentArm
    candidate: ExperimentArm
    request_budget: int = Field(gt=0, strict=True)


class ArmSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str
    model: str
    endpoint_hash: str | None
    system_hash: str | None
    credential_env_hash: str | None
    defaults: Defaults
    resilience: ResilienceConfig


class AssertionOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assertion_id: str
    status: AssertionStatus


class ArmResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: ArmStatus
    provenance: Provenance
    attempts: int = Field(ge=0)
    error_code: str | None = None
    assertions: list[AssertionOutcome] = Field(default_factory=list)
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None


class AssertionChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assertion_id: str
    control: AssertionStatus
    candidate: AssertionStatus


class MetricDeltas(BaseModel):
    model_config = ConfigDict(extra="forbid")
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: float | None


class PairResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario_id: str
    pair_id: str
    control: ArmResult
    candidate: ArmResult
    status: PairStatus
    reason: str | None = None
    assertion_changes: list[AssertionChange] = Field(default_factory=list)
    deltas: MetricDeltas | None = None


class ExperimentReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    experiment_id: str
    control: ArmSettings
    candidate: ArmSettings
    request_budget: int
    requests_used: int
    pairs: list[PairResult]

    @property
    def counts(self) -> dict[str, int]:
        return {
            status: sum(pair.status == status for pair in self.pairs)
            for status in (
                "unchanged",
                "improvement",
                "regression",
                "mixed",
                "failed",
                "incomparable",
            )
        }
