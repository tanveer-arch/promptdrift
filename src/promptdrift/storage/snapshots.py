"""Atomic, project-local storage for reviewed observation snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from promptdrift import __version__
from promptdrift.errors import PromptDriftError
from promptdrift.models import Config, ObservationSnapshot, RegressionReport
from promptdrift.models.monitor import MonitorReport
from promptdrift.models.provenance import Provenance
from promptdrift.models.snapshot import BundleManifest, RedactionPolicy

MAX_BUNDLE_FILE_BYTES = 10 * 1024 * 1024
MAX_BUNDLE_UNCOMPRESSED_BYTES = 20 * 1024 * 1024
MAX_BUNDLE_ENTRIES = 8
ALLOWED_BUNDLE_ENTRIES = frozenset({"manifest.json", "snapshot.json"})
_CREDENTIAL_LEAK_PATTERN = re.compile(
    r"\bsk-[A-Za-z0-9_-]{20,}|\bBearer\s+\S{20,}|\bAIza[0-9A-Za-z_-]{35}\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def snapshot_directory(config_path: Path) -> Path:
    return config_path.parent / ".promptdrift" / "snapshots"


def snapshot_path(config_path: Path, run_id: str) -> Path:
    if not run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise PromptDriftError("Invalid snapshot run ID.")
    return snapshot_directory(config_path) / f"{run_id}.json"


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def configuration_hash(config: Config) -> str:
    return _digest(config.model_dump(mode="json"))


def provenance_hash(provenance: dict[str, Provenance | None]) -> str:
    comparable = {
        test_id: (
            {
                key: value
                for key, value in item.model_dump(mode="json").items()
                if key not in {"response_model_hash", "system_fingerprint_hash"}
            }
            if item is not None
            else None
        )
        for test_id, item in sorted(provenance.items())
    }
    return _digest(comparable)


def _snapshot_cases(report: MonitorReport | RegressionReport) -> list[dict[str, Any]]:
    if isinstance(report, MonitorReport):
        return [
            {
                "test_id": case.test_id,
                "status": case.status,
                "output_hash": case.output_hash,
                "assertions": case.assertions,
                "metrics": case.metrics,
                "provenance": case.provenance,
            }
            for case in report.tests
        ]
    return [
        {
            "test_id": case.test_id,
            "status": case.status,
            "output_hash": hashlib.sha256(case.output.encode("utf-8")).hexdigest(),
            "assertions": {result.assertion: result.passed for result in case.evaluations},
            "metrics": {
                "latency_ms": case.latency_ms,
                "ttft_ms": getattr(case, "ttft_ms", None),
                "input_tokens": case.input_tokens,
                "output_tokens": case.output_tokens,
                "estimated_cost_usd": case.estimated_cost_usd,
            },
            "provenance": case.provenance,
        }
        for case in report.tests
    ]


def snapshot_from_report(
    report: MonitorReport | RegressionReport,
    config: Config,
    expected_case_ids: list[str],
    *,
    source: str,
) -> ObservationSnapshot:
    expected_ids = set(expected_case_ids)
    cases = [case for case in _snapshot_cases(report) if case["test_id"] in expected_ids]
    case_provenance = {case["test_id"]: case["provenance"] for case in cases}
    return ObservationSnapshot(
        run_id=report.run_id,
        generated_at=report.generated_at,
        source=source,
        provider=report.provider,
        model=report.model,
        configuration_hash=configuration_hash(config),
        provenance_hash=provenance_hash(case_provenance),
        complete={case["test_id"] for case in cases} == expected_ids,
        expected_case_ids=sorted(expected_case_ids),
        tests=cases,
    )


def save_snapshot(snapshot: ObservationSnapshot, config_path: Path) -> Path:
    path = snapshot_path(config_path, snapshot.run_id)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(snapshot.model_dump_json(indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        return path
    except OSError as exc:
        raise PromptDriftError(f"Unable to save observation snapshot '{path.name}'.") from exc
    finally:
        temporary.unlink(missing_ok=True)


def load_snapshot(config_path: Path, run_id: str) -> ObservationSnapshot:
    path = snapshot_path(config_path, run_id)
    if not path.is_file():
        raise PromptDriftError(f"Reviewed observation snapshot not found: {path}")
    try:
        return ObservationSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError, TypeError) as exc:
        raise PromptDriftError(
            f"Reviewed observation snapshot '{path.name}' is corrupt or incompatible."
        ) from exc


def _ensure_no_credential_leaks(serialized_json: str) -> None:
    if _CREDENTIAL_LEAK_PATTERN.search(serialized_json):
        raise PromptDriftError(
            "Refusing bundle export: potential provider credential detected in serialized evidence."
        )


def _validate_zip_entry(info: zipfile.ZipInfo) -> None:
    name = info.filename
    if (
        not name
        or name.startswith("/")
        or name.startswith("\\")
        or ".." in Path(name).parts
        or "\\" in name
        or info.is_dir()
    ):
        raise PromptDriftError(f"Invalid or unsafe bundle archive entry: {name!r}")
    # Reject Unix symlinks (S_IFLNK = 0o120000 in upper 16 bits of external_attr).
    if (info.external_attr >> 16) & 0o170000 == 0o120000:
        raise PromptDriftError(f"Symlink entries are forbidden in evidence bundles: {name!r}")
    if name not in ALLOWED_BUNDLE_ENTRIES:
        raise PromptDriftError(f"Unexpected entry in evidence bundle: {name!r}")


def export_snapshot_bundle(
    config_path: Path,
    run_id: str,
    output_path: Path,
    *,
    scenario_ids: list[str] | None = None,
    force: bool = False,
) -> tuple[Path, BundleManifest]:
    """Export selected reviewed snapshot evidence into a portable, integrity-checked archive."""
    resolved_output = Path(output_path)
    if resolved_output.exists() and not force:
        raise PromptDriftError(
            f"Bundle output already exists: {resolved_output}. Use --force to overwrite."
        )

    snapshot = load_snapshot(config_path, run_id)
    if not snapshot.complete:
        raise PromptDriftError(
            f"Reviewed snapshot '{run_id}' is partial and cannot be exported as a bundle."
        )

    if not snapshot.tests:
        raise PromptDriftError(
            f"Reviewed snapshot '{run_id}' contains no test cases and cannot be exported."
        )
    raw_ids = [case.test_id for case in snapshot.tests]
    if len(raw_ids) != len(set(raw_ids)):
        raise PromptDriftError(
            f"Reviewed snapshot '{run_id}' contains duplicate case IDs and cannot be exported."
        )

    if scenario_ids:
        cases_by_id = {case.test_id: case for case in snapshot.tests}
        missing = sorted(set(scenario_ids) - set(cases_by_id.keys()))
        if missing:
            raise PromptDriftError(
                f"Requested scenario(s) not found in snapshot '{run_id}': {', '.join(missing)}"
            )
        selected_ids = sorted(set(scenario_ids))
        selected_cases = [cases_by_id[test_id] for test_id in selected_ids]
        selected_provenance = {case.test_id: case.provenance for case in selected_cases}
        exported_snapshot = ObservationSnapshot(
            schema_version=snapshot.schema_version,
            run_id=snapshot.run_id,
            generated_at=snapshot.generated_at,
            source=snapshot.source,
            provider=snapshot.provider,
            model=snapshot.model,
            configuration_hash=snapshot.configuration_hash,
            provenance_hash=provenance_hash(selected_provenance),
            complete=True,
            expected_case_ids=selected_ids,
            tests=selected_cases,
        )
    else:
        selected_ids = sorted(case.test_id for case in snapshot.tests)
        exported_snapshot = snapshot

    snapshot_json = exported_snapshot.model_dump_json(indent=2) + "\n"
    _ensure_no_credential_leaks(snapshot_json)
    snapshot_bytes = snapshot_json.encode("utf-8")
    snapshot_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()

    manifest = BundleManifest(
        created_at=datetime.now(UTC),
        promptdrift_version=__version__,
        run_id=exported_snapshot.run_id,
        source=exported_snapshot.source,
        provider=exported_snapshot.provider,
        model=exported_snapshot.model,
        selected_case_ids=selected_ids,
        configuration_hash=exported_snapshot.configuration_hash,
        provenance_hash=exported_snapshot.provenance_hash,
        redaction_policy=RedactionPolicy(),
        snapshot_sha256=snapshot_sha256,
    )
    manifest_json = manifest.model_dump_json(indent=2) + "\n"
    _ensure_no_credential_leaks(manifest_json)

    temporary = resolved_output.with_name(f".{resolved_output.name}.tmp")
    try:
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=resolved_output.parent,
            prefix=f".{resolved_output.name}.",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            with zipfile.ZipFile(handle, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json", manifest_json.encode("utf-8"))
                archive.writestr("snapshot.json", snapshot_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(resolved_output)
        return resolved_output, manifest
    except OSError as exc:
        raise PromptDriftError(
            f"Unable to write evidence bundle '{resolved_output.name}'."
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)


def validate_bundle_archive(
    bundle_path: Path,
    *,
    max_file_bytes: int = MAX_BUNDLE_FILE_BYTES,
    max_uncompressed_bytes: int = MAX_BUNDLE_UNCOMPRESSED_BYTES,
) -> tuple[BundleManifest, ObservationSnapshot]:
    """Validate bounded bundle archive, checksums, schemas, and cross-references in staging."""
    resolved = Path(bundle_path)
    if not resolved.is_file():
        raise PromptDriftError(f"Evidence bundle not found: {resolved}")

    if resolved.stat().st_size > max_file_bytes:
        raise PromptDriftError(
            f"Evidence bundle '{resolved.name}' exceeds maximum allowed size ({max_file_bytes} bytes)."
        )

    with tempfile.TemporaryDirectory(prefix="promptdrift-bundle-stage-") as stage_dir:
        stage_root = Path(stage_dir)
        try:
            with zipfile.ZipFile(resolved, mode="r") as archive:
                infos = archive.infolist()
                if len(infos) > MAX_BUNDLE_ENTRIES:
                    raise PromptDriftError(
                        f"Evidence bundle contains too many entries ({len(infos)} > {MAX_BUNDLE_ENTRIES})."
                    )

                seen: set[str] = set()
                total_declared = 0
                total_read = 0
                for info in infos:
                    _validate_zip_entry(info)
                    if info.flag_bits & 0x1:
                        raise PromptDriftError(
                            f"Encrypted entries are not supported in evidence bundles: {info.filename!r}"
                        )
                    if info.filename in seen:
                        raise PromptDriftError(
                            f"Duplicate entry in evidence bundle: {info.filename!r}"
                        )
                    seen.add(info.filename)
                    total_declared += info.file_size
                    if total_declared > max_uncompressed_bytes:
                        raise PromptDriftError(
                            f"Evidence bundle uncompressed size exceeds limit ({max_uncompressed_bytes} bytes)."
                        )

                    with archive.open(info, mode="r") as src:
                        raw = src.read(max_uncompressed_bytes - total_read + 1)
                    total_read += len(raw)
                    if total_read > max_uncompressed_bytes:
                        raise PromptDriftError(
                            f"Evidence bundle uncompressed size exceeds limit ({max_uncompressed_bytes} bytes)."
                        )
                    (stage_root / info.filename).write_bytes(raw)
        except (
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            zlib.error,
            RuntimeError,
            NotImplementedError,
            EOFError,
        ) as exc:
            raise PromptDriftError(
                f"Evidence bundle '{resolved.name}' is not a valid supported zip archive."
            ) from exc
        except OSError as exc:
            raise PromptDriftError(f"Unable to read evidence bundle '{resolved.name}'.") from exc

        manifest_file = stage_root / "manifest.json"
        snapshot_file = stage_root / "snapshot.json"
        if not manifest_file.is_file() or not snapshot_file.is_file():
            raise PromptDriftError(
                "Evidence bundle is missing required 'manifest.json' or 'snapshot.json'."
            )

        manifest_bytes = manifest_file.read_bytes()
        snapshot_bytes = snapshot_file.read_bytes()

        try:
            manifest = BundleManifest.model_validate_json(manifest_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, ValidationError, TypeError) as exc:
            raise PromptDriftError(
                f"Evidence bundle '{resolved.name}' has a corrupt or unsupported manifest."
            ) from exc

        actual_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()
        if actual_sha256 != manifest.snapshot_sha256:
            raise PromptDriftError(
                "Evidence bundle checksum mismatch: snapshot payload may be corrupt."
            )

        try:
            snapshot = ObservationSnapshot.model_validate_json(snapshot_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, ValidationError, TypeError) as exc:
            raise PromptDriftError(
                f"Evidence bundle '{resolved.name}' has a corrupt or unsupported snapshot."
            ) from exc

    if not _RUN_ID_PATTERN.fullmatch(snapshot.run_id):
        raise PromptDriftError("Evidence bundle contains an invalid snapshot run ID.")

    if manifest.run_id != snapshot.run_id:
        raise PromptDriftError("Bundle cross-reference error: manifest run_id mismatches snapshot.")
    if manifest.source != snapshot.source:
        raise PromptDriftError("Bundle cross-reference error: manifest source mismatches snapshot.")
    if manifest.provider != snapshot.provider or manifest.model != snapshot.model:
        raise PromptDriftError(
            "Bundle cross-reference error: manifest provider/model mismatches snapshot."
        )
    if manifest.snapshot_schema_version != snapshot.schema_version:
        raise PromptDriftError(
            "Bundle cross-reference error: manifest snapshot_schema_version mismatches snapshot."
        )
    if manifest.configuration_hash != snapshot.configuration_hash:
        raise PromptDriftError(
            "Bundle cross-reference error: manifest configuration_hash mismatches snapshot."
        )
    if manifest.provenance_hash != snapshot.provenance_hash:
        raise PromptDriftError(
            "Bundle cross-reference error: manifest provenance_hash mismatches snapshot."
        )
    if not snapshot.complete:
        raise PromptDriftError("Evidence bundle snapshot is incomplete and cannot be imported.")

    if not manifest.selected_case_ids or not snapshot.tests:
        raise PromptDriftError("Evidence bundle contains no test cases.")

    if len(manifest.selected_case_ids) != len(set(manifest.selected_case_ids)):
        raise PromptDriftError(
            "Bundle cross-reference error: duplicate IDs in manifest selected_case_ids."
        )
    if len(snapshot.expected_case_ids) != len(set(snapshot.expected_case_ids)):
        raise PromptDriftError(
            "Bundle cross-reference error: duplicate IDs in snapshot expected_case_ids."
        )
    raw_snapshot_case_ids = [case.test_id for case in snapshot.tests]
    if len(raw_snapshot_case_ids) != len(set(raw_snapshot_case_ids)):
        raise PromptDriftError(
            "Bundle cross-reference error: duplicate test_id entries in snapshot cases."
        )

    snapshot_case_ids = sorted(raw_snapshot_case_ids)
    if sorted(manifest.selected_case_ids) != snapshot_case_ids:
        raise PromptDriftError(
            "Bundle cross-reference error: selected_case_ids do not match snapshot cases."
        )
    if sorted(snapshot.expected_case_ids) != snapshot_case_ids:
        raise PromptDriftError(
            "Bundle cross-reference error: expected_case_ids do not match snapshot cases."
        )

    recomputed_prov_hash = provenance_hash(
        {case.test_id: case.provenance for case in snapshot.tests}
    )
    if recomputed_prov_hash != manifest.provenance_hash:
        raise PromptDriftError(
            "Bundle cross-reference error: snapshot provenance_hash does not match case provenance."
        )

    return manifest, snapshot


def import_snapshot_bundle(
    bundle_path: Path,
    config_path: Path,
    *,
    force: bool = False,
) -> tuple[Path, BundleManifest, ObservationSnapshot]:
    """Validate bundle in staging, guard run-ID collisions, and persist snapshot atomically."""
    manifest, snapshot = validate_bundle_archive(bundle_path)
    target_path = snapshot_path(config_path, snapshot.run_id)
    if target_path.exists() and not force:
        raise PromptDriftError(
            f"Run ID collision: snapshot '{snapshot.run_id}' already exists at {target_path}. "
            "Use --force to overwrite."
        )
    saved_path = save_snapshot(snapshot, config_path)
    return saved_path, manifest, snapshot
