"""Load explicit experiment configuration and persist deterministic pair manifests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from promptdrift.engine.baseline import atomic_write
from promptdrift.errors import BaselineError, ConfigError
from promptdrift.models.experiment import ExperimentConfig, ExperimentReport


def load_experiment(path: Path) -> ExperimentConfig:
    try:
        return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, yaml.YAMLError):
        raise ConfigError("Unable to read experiment YAML.") from None
    except ValidationError as exc:
        # Validation errors may contain raw configuration values; report fields only.
        fields = ", ".join(
            ".".join(map(str, error["loc"])) or "experiment" for error in exc.errors()
        )
        raise ConfigError(f"Invalid experiment configuration at: {fields}") from None


def serialize_experiment(report: ExperimentReport) -> str:
    payload = report.model_dump(mode="json")
    payload["counts"] = report.counts
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write_experiment(report: ExperimentReport, path: Path) -> None:
    try:
        atomic_write(path, serialize_experiment(report))
    except BaselineError:
        raise ConfigError("Unable to write experiment manifest.") from None
