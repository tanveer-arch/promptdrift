"""Privacy-minimized reviewed observation snapshots."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .provenance import Provenance

CHECKSUM_DISCLAIMER = "Checksums detect corruption only and do not authenticate authorship."


class SnapshotCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str
    status: Literal["PASS", "WARN", "FAIL", "ERROR"]
    output_hash: str | None = None
    assertions: dict[str, bool] = Field(default_factory=dict)
    metrics: dict[str, float | int | None] = Field(default_factory=dict)
    provenance: Provenance | None = None


class ObservationSnapshot(BaseModel):
    """The reviewed facts needed for provider-free baseline promotion.

    Raw prompts, responses, expected values, actual values, and evaluator
    explanations are deliberately not part of this model.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    generated_at: datetime
    source: Literal["check", "monitor"]
    provider: str
    model: str
    configuration_hash: str
    provenance_hash: str
    complete: bool
    expected_case_ids: list[str]
    tests: list[SnapshotCase]


class RedactionPolicy(BaseModel):
    """Explicit redaction guarantees enforced on exported evidence bundles."""

    model_config = ConfigDict(extra="forbid")

    excludes_raw_prompts: Literal[True] = True
    excludes_raw_outputs: Literal[True] = True
    excludes_env_files: Literal[True] = True
    excludes_provider_credentials: Literal[True] = True
    excluded_patterns: list[str] = Field(
        default_factory=lambda: [
            ".env",
            ".env.*",
            "*.pem",
            "*.key",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
            "ANTHROPIC_API_KEY",
            "Authorization",
            "api_key",
        ]
    )


class BundleManifest(BaseModel):
    """Manifest for a portable reviewed-evidence bundle."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    snapshot_schema_version: Literal[1] = 1
    bundle_format: Literal["promptdrift-evidence-bundle"] = "promptdrift-evidence-bundle"
    created_at: datetime
    promptdrift_version: str
    run_id: str
    source: Literal["check", "monitor"]
    provider: str
    model: str
    selected_case_ids: list[str]
    configuration_hash: str
    provenance_hash: str
    redaction_policy: RedactionPolicy = Field(default_factory=RedactionPolicy)
    snapshot_sha256: str
    checksum_disclaimer: str = CHECKSUM_DISCLAIMER


class BundleCompatibilityReport(BaseModel):
    """Offline compatibility preview for a portable evidence bundle."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    compatible: bool
    configuration_match: bool
    provenance_match: bool
    selected_case_ids: list[str]
    missing_in_suite: list[str] = Field(default_factory=list)
    missing_in_bundle: list[str] = Field(default_factory=list)
    failing_case_ids: list[str] = Field(default_factory=list)
    run_id_collision: bool = False
    warnings: list[str] = Field(default_factory=list)
    extra_details: dict[str, Any] = Field(default_factory=dict)
    checksum_disclaimer: str = CHECKSUM_DISCLAIMER
