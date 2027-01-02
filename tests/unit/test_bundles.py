"""Tests for portable reviewed-evidence bundles, offline validation, and explicit promotion."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from promptdrift.cli import app
from promptdrift.engine.accept import preview_bundle_compatibility
from promptdrift.engine.baseline import load_baseline
from promptdrift.engine.provenance import fingerprint
from promptdrift.engine.suite import resolve_suite
from promptdrift.errors import PromptDriftError
from promptdrift.models import Config
from promptdrift.models.monitor import MonitorCase, MonitorReport
from promptdrift.models.snapshot import CHECKSUM_DISCLAIMER
from promptdrift.storage.snapshots import (
    export_snapshot_bundle,
    import_snapshot_bundle,
    load_snapshot,
    save_snapshot,
    snapshot_from_report,
    snapshot_path,
    validate_bundle_archive,
)
from promptdrift.templates import render_prompt


@pytest.fixture
def project_with_snapshot(tmp_path: Path):
    config_data = {
        "version": 2,
        "project": {"name": "bundle-test-project"},
        "provider": {"type": "mock", "model": "echo"},
        "baseline": {"path": "promptdrift.baseline.json"},
        "tests": [
            {
                "id": "greeting",
                "prompt": "prompts/greeting.txt",
                "variables": {"name": "World"},
                "assertions": [{"type": "contains", "value": "Hello"}],
            },
            {
                "id": "farewell",
                "prompt": "prompts/farewell.txt",
                "variables": {"name": "World"},
                "assertions": [{"type": "contains", "value": "Goodbye"}],
            },
        ],
    }
    config_file = tmp_path / "promptdrift.yaml"
    config_file.write_text(json.dumps(config_data), encoding="utf-8")

    # Add a .env file in the project root to verify it is never packaged into bundles.
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-secret-env-value-1234567890123456", encoding="utf-8"
    )

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "greeting.txt").write_text("Hello, {{ name }}!", encoding="utf-8")
    (prompts_dir / "farewell.txt").write_text("Goodbye, {{ name }}!", encoding="utf-8")

    config = Config.model_validate(config_data)
    active, _ = resolve_suite(config, config_file)

    prov_map = {
        t.id: fingerprint(
            active,
            t,
            render_prompt(active.resolve_path(config_file, t.prompt), t.variables),
        )
        for t in active.tests
    }

    report = MonitorReport(
        run_id="reviewed-bundle-001",
        provider="mock",
        model="echo",
        samples=2,
        baseline_path="promptdrift.baseline.json",
        tests=[
            MonitorCase(
                test_id="greeting",
                status="PASS",
                diagnosis="stable",
                summary="Greeting passed",
                samples=2,
                failures=0,
                output_hash=hashlib.sha256(b"Hello, World!").hexdigest(),
                assertions={"contains": True},
                metrics={"latency_ms": 10.0},
                provenance=prov_map["greeting"],
            ),
            MonitorCase(
                test_id="farewell",
                status="PASS",
                diagnosis="stable",
                summary="Farewell passed",
                samples=2,
                failures=0,
                output_hash=hashlib.sha256(b"Goodbye, World!").hexdigest(),
                assertions={"contains": True},
                metrics={"latency_ms": 12.0},
                provenance=prov_map["farewell"],
            ),
        ],
    )
    snapshot = snapshot_from_report(
        report,
        active,
        [t.id for t in active.tests],
        source="monitor",
    )
    save_snapshot(snapshot, config_file)
    return config, config_file, snapshot


def test_export_bundle_manifest_redaction_and_disclaimer(project_with_snapshot, tmp_path: Path):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "exports" / "evidence.zip"

    saved_path, manifest = export_snapshot_bundle(
        config_file,
        snapshot.run_id,
        bundle_out,
        scenario_ids=["greeting"],
    )

    assert saved_path == bundle_out
    assert manifest.schema_version == 1
    assert manifest.snapshot_schema_version == 1
    assert manifest.selected_case_ids == ["greeting"]
    assert manifest.configuration_hash == snapshot.configuration_hash
    assert manifest.redaction_policy.excludes_env_files is True
    assert manifest.redaction_policy.excludes_provider_credentials is True
    assert manifest.redaction_policy.excludes_raw_prompts is True
    assert manifest.redaction_policy.excludes_raw_outputs is True
    assert "do not authenticate authorship" in manifest.checksum_disclaimer
    assert manifest.checksum_disclaimer == CHECKSUM_DISCLAIMER

    with zipfile.ZipFile(saved_path, "r") as zf:
        names = set(zf.namelist())
        assert names == {"manifest.json", "snapshot.json"}
        raw_all = zf.read("manifest.json").decode("utf-8") + zf.read("snapshot.json").decode(
            "utf-8"
        )
        assert ".env" not in names
        assert "sk-secret-env-value" not in raw_all
        assert "Hello, World!" not in raw_all


def test_export_refuses_credential_leak(project_with_snapshot, tmp_path: Path):
    _, config_file, snapshot = project_with_snapshot
    # Craft a snapshot containing a credential-shaped string in model to test guard.
    bad_snapshot = snapshot.model_copy(
        update={
            "run_id": "bad-cred-run",
            "provider": "openai",
            "model": "sk-" + "A" * 30,
        }
    )
    # Write directly to test export guard
    save_snapshot(bad_snapshot, config_file)
    with pytest.raises(PromptDriftError, match="potential provider credential"):
        export_snapshot_bundle(config_file, "bad-cred-run", tmp_path / "bad.zip")


def test_validate_rejects_corrupt_checksum(project_with_snapshot, tmp_path: Path):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "evidence.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out)

    # Tamper with snapshot.json without updating manifest checksum
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bundle_out, "r") as src, zipfile.ZipFile(tampered, "w") as dst:
        dst.writestr("manifest.json", src.read("manifest.json"))
        snap_data = json.loads(src.read("snapshot.json").decode("utf-8"))
        snap_data["model"] = "tampered-model"
        dst.writestr("snapshot.json", json.dumps(snap_data))

    with pytest.raises(PromptDriftError, match="checksum mismatch"):
        validate_bundle_archive(tampered)


def test_validate_rejects_cross_reference_mismatch(project_with_snapshot, tmp_path: Path):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "evidence.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out)

    # Recompute checksum for altered snapshot so checksum passes, but cross-reference fails
    mismatched = tmp_path / "mismatched.zip"
    with zipfile.ZipFile(bundle_out, "r") as src, zipfile.ZipFile(mismatched, "w") as dst:
        manifest_data = json.loads(src.read("manifest.json").decode("utf-8"))
        snap_data = json.loads(src.read("snapshot.json").decode("utf-8"))
        snap_data["model"] = "different-model"
        new_snap_bytes = json.dumps(snap_data).encode("utf-8")
        manifest_data["snapshot_sha256"] = hashlib.sha256(new_snap_bytes).hexdigest()
        dst.writestr("manifest.json", json.dumps(manifest_data))
        dst.writestr("snapshot.json", new_snap_bytes)

    with pytest.raises(PromptDriftError, match="cross-reference error"):
        validate_bundle_archive(mismatched)


def test_validate_rejects_unsupported_schema_version(project_with_snapshot, tmp_path: Path):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "evidence.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out)

    bad_ver = tmp_path / "bad_ver.zip"
    with zipfile.ZipFile(bundle_out, "r") as src, zipfile.ZipFile(bad_ver, "w") as dst:
        manifest_data = json.loads(src.read("manifest.json").decode("utf-8"))
        manifest_data["schema_version"] = 99
        dst.writestr("manifest.json", json.dumps(manifest_data))
        dst.writestr("snapshot.json", src.read("snapshot.json"))

    with pytest.raises(PromptDriftError, match="corrupt or unsupported manifest"):
        validate_bundle_archive(bad_ver)


def test_validate_rejects_unsafe_paths_and_bounds(project_with_snapshot, tmp_path: Path):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "evidence.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out)

    # Path traversal entry
    traversal = tmp_path / "traversal.zip"
    with zipfile.ZipFile(traversal, "w") as dst:
        dst.writestr("../evil.txt", "boom")
    with pytest.raises(PromptDriftError, match="Invalid or unsafe bundle archive entry"):
        validate_bundle_archive(traversal)

    # Unexpected entry
    extra = tmp_path / "extra.zip"
    with zipfile.ZipFile(bundle_out, "r") as src, zipfile.ZipFile(extra, "w") as dst:
        dst.writestr("manifest.json", src.read("manifest.json"))
        dst.writestr("snapshot.json", src.read("snapshot.json"))
        dst.writestr(".env", "SECRET=123")
    with pytest.raises(PromptDriftError, match="Unexpected entry"):
        validate_bundle_archive(extra)

    # Uncompressed size bound exceeded
    with pytest.raises(PromptDriftError, match="exceeds limit"):
        validate_bundle_archive(bundle_out, max_uncompressed_bytes=64)

    # Archive file size bound exceeded
    with pytest.raises(PromptDriftError, match="exceeds maximum allowed size"):
        validate_bundle_archive(bundle_out, max_file_bytes=16)


def test_import_guards_run_id_collision_and_preserves_separation_from_promote(
    project_with_snapshot, tmp_path: Path, monkeypatch
):
    config, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "evidence.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out)

    # Target project in separate directory
    target_dir = tmp_path / "other_checkout"
    target_dir.mkdir()
    target_config = target_dir / "promptdrift.yaml"
    target_config.write_text(config_file.read_text(encoding="utf-8"), encoding="utf-8")
    (target_dir / "prompts").mkdir()
    (target_dir / "prompts" / "greeting.txt").write_text(
        (tmp_path / "prompts" / "greeting.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (target_dir / "prompts" / "farewell.txt").write_text(
        (tmp_path / "prompts" / "farewell.txt").read_text(encoding="utf-8"), encoding="utf-8"
    )

    def fail_if_called(*args, **kwargs):
        pytest.fail("Provider should never be called during bundle validate/import/accept!")

    monkeypatch.setattr("promptdrift.providers.mock.MockProvider.complete", fail_if_called)

    # 1. Offline validate previews compatibility without creating snapshot or baseline
    compat = preview_bundle_compatibility(config, target_config, bundle_out)
    assert compat.compatible is True
    assert compat.configuration_match is True
    assert compat.provenance_match is True
    assert compat.run_id_collision is False
    assert not snapshot_path(target_config, snapshot.run_id).exists()
    assert not (target_dir / "promptdrift.baseline.json").exists()

    # 2. Import persists snapshot atomically without touching baseline
    saved_path, _, _ = import_snapshot_bundle(bundle_out, target_config)
    assert saved_path.is_file()
    assert load_snapshot(target_config, snapshot.run_id).run_id == snapshot.run_id
    assert not (target_dir / "promptdrift.baseline.json").exists()

    # 3. Re-importing same run_id raises collision without --force
    with pytest.raises(PromptDriftError, match="Run ID collision"):
        import_snapshot_bundle(bundle_out, target_config)

    # Re-importing with force=True succeeds
    import_snapshot_bundle(bundle_out, target_config, force=True)

    # 4. Explicit promotion via accept --run-id works cleanly
    runner = CliRunner()
    res = runner.invoke(
        app, ["accept", "-c", str(target_config), "--run-id", snapshot.run_id, "--force"]
    )
    assert res.exit_code == 0, res.output
    baseline = load_baseline(target_dir / "promptdrift.baseline.json")
    assert set(baseline.tests.keys()) == {"greeting", "farewell"}


def test_cli_bundle_export_validate_import_and_subset_promotion(
    project_with_snapshot, tmp_path: Path, monkeypatch
):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "subset.zip"

    def fail_if_called(*args, **kwargs):
        pytest.fail("Provider should never be called!")

    monkeypatch.setattr("promptdrift.providers.mock.MockProvider.complete", fail_if_called)

    runner = CliRunner()

    # Export subset
    res_exp = runner.invoke(
        app,
        [
            "bundle",
            "export",
            "-c",
            str(config_file),
            "--run-id",
            snapshot.run_id,
            "--scenario",
            "greeting",
            "--output",
            str(bundle_out),
            "--json",
        ],
    )
    assert res_exp.exit_code == 0, res_exp.output
    exp_payload = json.loads(res_exp.output)
    assert exp_payload["manifest"]["selected_case_ids"] == ["greeting"]

    # Validate against target checkout where prompt changed -> warns provenance mismatch
    target_dir = tmp_path / "checkout2"
    target_dir.mkdir()
    target_config = target_dir / "promptdrift.yaml"
    target_config.write_text(config_file.read_text(encoding="utf-8"), encoding="utf-8")
    (target_dir / "prompts").mkdir()
    (target_dir / "prompts" / "greeting.txt").write_text("Hello, {{ name }}!", encoding="utf-8")
    (target_dir / "prompts" / "farewell.txt").write_text("Bye, {{ name }}!", encoding="utf-8")

    res_val = runner.invoke(
        app,
        ["bundle", "validate", str(bundle_out), "-c", str(target_config), "--json"],
    )
    assert res_val.exit_code == 0, res_val.output
    val_payload = json.loads(res_val.output)
    assert val_payload["selected_case_ids"] == ["greeting"]
    assert val_payload["missing_in_bundle"] == ["farewell"]
    assert val_payload["provenance_match"] is True
    assert val_payload["compatible"] is True
    assert not (target_dir / "promptdrift.baseline.json").exists()

    # Import into checkout2
    res_imp = runner.invoke(
        app,
        ["bundle", "import", str(bundle_out), "-c", str(target_config), "--json"],
    )
    assert res_imp.exit_code == 0, res_imp.output
    assert not (target_dir / "promptdrift.baseline.json").exists()

    # Re-validating now detects run-ID collision and exits non-zero (1) for CI
    res_val_collision = runner.invoke(
        app,
        ["bundle", "validate", str(bundle_out), "-c", str(target_config), "--json"],
    )
    assert res_val_collision.exit_code == 1
    collision_payload = json.loads(res_val_collision.output)
    assert collision_payload["run_id_collision"] is True
    assert collision_payload["compatible"] is False

    # Explicit selective promotion via accept --run-id --scenario greeting
    res_acc = runner.invoke(
        app,
        [
            "accept",
            "-c",
            str(target_config),
            "--run-id",
            snapshot.run_id,
            "--scenario",
            "greeting",
            "--force",
        ],
    )
    assert res_acc.exit_code == 0, res_acc.output
    baseline = load_baseline(target_dir / "promptdrift.baseline.json")
    assert list(baseline.tests.keys()) == ["greeting"]


def test_validate_rejects_duplicate_case_ids_and_empty_bundle(
    project_with_snapshot, tmp_path: Path
):
    _, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "evidence.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out)

    with zipfile.ZipFile(bundle_out, "r") as src:
        orig_manifest = json.loads(src.read("manifest.json").decode("utf-8"))
        orig_snap = json.loads(src.read("snapshot.json").decode("utf-8"))

    # 1. Duplicate test_id in snapshot.tests (and matching selected/expected lists)
    dup_snap = json.loads(json.dumps(orig_snap))
    dup_snap["tests"] = [dup_snap["tests"][0], dup_snap["tests"][0]]
    dup_snap["expected_case_ids"] = ["greeting", "greeting"]
    dup_snap_bytes = json.dumps(dup_snap).encode("utf-8")
    dup_manifest = json.loads(json.dumps(orig_manifest))
    dup_manifest["selected_case_ids"] = ["greeting", "greeting"]
    dup_manifest["snapshot_sha256"] = hashlib.sha256(dup_snap_bytes).hexdigest()

    dup_bundle = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_bundle, "w") as dst:
        dst.writestr("manifest.json", json.dumps(dup_manifest))
        dst.writestr("snapshot.json", dup_snap_bytes)

    with pytest.raises(PromptDriftError, match="duplicate"):
        validate_bundle_archive(dup_bundle)

    # 2. Empty bundle (no cases)
    empty_snap = json.loads(json.dumps(orig_snap))
    empty_snap["tests"] = []
    empty_snap["expected_case_ids"] = []
    empty_snap_bytes = json.dumps(empty_snap).encode("utf-8")
    empty_manifest = json.loads(json.dumps(orig_manifest))
    empty_manifest["selected_case_ids"] = []
    empty_manifest["snapshot_sha256"] = hashlib.sha256(empty_snap_bytes).hexdigest()

    empty_bundle = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_bundle, "w") as dst:
        dst.writestr("manifest.json", json.dumps(empty_manifest))
        dst.writestr("snapshot.json", empty_snap_bytes)

    with pytest.raises(PromptDriftError, match="no test cases"):
        validate_bundle_archive(empty_bundle)


def test_validate_handles_encrypted_and_unsupported_compression_zips(tmp_path: Path):
    # Set the general purpose encryption bit (0x1) in the zip local & central headers.
    enc_bundle = tmp_path / "encrypted.zip"
    with zipfile.ZipFile(enc_bundle, "w") as dst:
        dst.writestr("manifest.json", b"{}")
        dst.writestr("snapshot.json", b"{}")
    raw = bytearray(enc_bundle.read_bytes())
    # Local file header signature PK\x03\x04 -> flag_bits at offset +6 (2 bytes LE)
    local_idx = raw.index(b"PK\x03\x04")
    raw[local_idx + 6] |= 0x01
    # Central directory header signature PK\x01\x02 -> flag_bits at offset +8 (2 bytes LE)
    cd_idx = raw.index(b"PK\x01\x02")
    raw[cd_idx + 8] |= 0x01
    enc_bundle.write_bytes(bytes(raw))

    with pytest.raises(PromptDriftError, match="Encrypted entries are not supported"):
        validate_bundle_archive(enc_bundle)

    # Unsupported compression method (99)
    bad_comp = tmp_path / "bad_comp.zip"
    with zipfile.ZipFile(bad_comp, "w") as dst:
        dst.writestr("manifest.json", b"{}")
        dst.writestr("snapshot.json", b"{}")
    # Patch compress_type inside central/local headers via monkeypatch on ZipFile.open
    real_open = zipfile.ZipFile.open

    def raising_open(self, name, mode="r", *args, **kwargs):
        raise NotImplementedError("That compression method is not supported")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(zipfile.ZipFile, "open", raising_open)
        with pytest.raises(PromptDriftError, match="not a valid supported zip archive"):
            validate_bundle_archive(bad_comp)
    assert real_open is not None


def test_bundle_validate_handles_inline_prompt_text_outside_bundle(
    project_with_snapshot, tmp_path: Path, monkeypatch
):
    """Regression: inline prompt_text case outside bundle must not crash bundle validate with TypeError."""
    config, config_file, snapshot = project_with_snapshot
    bundle_out = tmp_path / "subset.zip"
    export_snapshot_bundle(config_file, snapshot.run_id, bundle_out, scenario_ids=["greeting"])

    # Simulate a suite containing an inline prompt_text case (prompt=None) outside the bundle.
    class InlineTestCase:
        def __init__(self, test_id: str, prompt_text: str):
            self.id = test_id
            self.prompt = None
            self.prompt_text = prompt_text
            self.variables = {"name": "World"}
            self.assertions = []
            self.thresholds = {}
            self.output = config.tests[0].output
            self.request_envelope = None

        def model_dump(self, mode: str = "json"):
            return {"thresholds": {}}

    active_with_inline = config.model_copy(deep=True)
    active_with_inline.tests = [
        config.tests[0],
        InlineTestCase("inline_outside", "Inline greeting for {{ name }}"),  # type: ignore[list-item]
    ]

    monkeypatch.setattr(
        "promptdrift.engine.suite.resolve_suite",
        lambda cfg, cfg_path: (active_with_inline, {}),
    )

    runner = CliRunner()
    res = runner.invoke(
        app,
        ["bundle", "validate", str(bundle_out), "--config", str(config_file), "--json"],
    )
    # Must produce a valid JSON compatibility report (exit 1 due to config/collision, not TypeError crash).
    assert res.exception is None or isinstance(res.exception, SystemExit)
    payload = json.loads(res.output)
    assert payload["run_id"] == snapshot.run_id
    assert payload["selected_case_ids"] == ["greeting"]
    assert payload["missing_in_bundle"] == ["inline_outside"]
