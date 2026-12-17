"""Integration tests for multi-turn workflows across CLI commands (check, doctor, accept, monitor)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from promptdrift.cli import app
from promptdrift.providers.mock import MockProvider

runner = CliRunner()


def _init_git(root: Path):
    def git(*args: str) -> str:
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=.disabled-hooks",
                *args,
            ],
            cwd=root,
            text=True,
        ).strip()

    git("init", "-q")
    return git


def test_cli_multiturn_baseline_test_monitor_accept_run_id_and_doctor(tmp_path: Path, monkeypatch):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "sys.txt").write_text("System rules for {{ app }}", encoding="utf-8")
    (prompts / "turn2.txt").write_text("Follow up for {{ app }}", encoding="utf-8")

    cfg = tmp_path / "promptdrift.yaml"
    cfg.write_text(
        """version: 2
provider:
  type: mock
  model: local-echo
baseline:
  path: promptdrift.baseline.json
tests:
  - id: support_chat
    messages:
      - role: system
        template: prompts/sys.txt
      - role: user
        content: "Initial question for {{ app }}"
    turns:
      - template: prompts/turn2.txt
    variables:
      app: PromptDrift
    assertions:
      - type: contains
        value: "Initial question for PromptDrift"
        turn: 1
      - type: contains
        value: "Follow up for PromptDrift"
        turn: 2
      - type: not_contains
        value: "FORBIDDEN"
        turn: all_turns
""",
        encoding="utf-8",
    )

    doc_res = runner.invoke(app, ["doctor", "--config", str(cfg), "--json"])
    assert doc_res.exit_code == 0, doc_res.output
    checks = json.loads(doc_res.output)["checks"]
    assert all(c["passed"] for c in checks)

    base_res = runner.invoke(app, ["baseline", "--config", str(cfg), "--json"])
    assert base_res.exit_code == 0, base_res.output

    test_res = runner.invoke(app, ["test", "--config", str(cfg), "--json"])
    assert test_res.exit_code == 0, test_res.output
    test_data = json.loads(test_res.output)
    assert len(test_data["tests"][0]["turns"]) == 2

    mon_res = runner.invoke(app, ["monitor", "--config", str(cfg), "--samples", "2", "--json"])
    assert mon_res.exit_code == 0, mon_res.output
    mon_data = json.loads(mon_res.output)
    assert mon_data["diagnosis_counts"] == {"stable": 1}
    run_id = mon_data["run_id"]

    # Promote reviewed snapshot via accept --run-id without calling provider
    def fail_provider(*args, **kwargs):
        raise AssertionError("Provider must not be called during accept --run-id")

    monkeypatch.setattr(MockProvider, "complete_messages", fail_provider)
    acc_res = runner.invoke(
        app,
        ["accept", "--config", str(cfg), "--run-id", run_id, "--force", "--json"],
    )
    assert acc_res.exit_code == 0, acc_res.output
    assert json.loads(acc_res.output)["promoted_run_id"] == run_id


def test_selective_check_with_multiturn_templates(tmp_path: Path):
    git = _init_git(tmp_path)
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "t1.txt").write_text("good turn 1", encoding="utf-8")
    (prompts / "t2.txt").write_text("good turn 2", encoding="utf-8")
    (prompts / "other.txt").write_text("good single", encoding="utf-8")

    cfg = tmp_path / "promptdrift.yaml"
    cfg.write_text(
        """version: 2
provider:
  type: mock
  model: local-echo
tests:
  - id: chat_case
    messages:
      - role: user
        template: prompts/t1.txt
    turns:
      - template: prompts/t2.txt
    assertions:
      - type: contains
        value: good
        turn: all_turns
  - id: single_case
    prompt: prompts/other.txt
    assertions:
      - type: exact_match
        value: good single
""",
        encoding="utf-8",
    )

    base_res = runner.invoke(app, ["baseline", "--config", str(cfg), "--json"])
    assert base_res.exit_code == 0, base_res.output
    git("add", ".")
    git("commit", "-qm", "initial")
    base_sha = git("rev-parse", "HEAD")

    # Modify only the multi-turn follow-up template
    (prompts / "t2.txt").write_text("bad turn 2", encoding="utf-8")
    git("add", ".")
    git("commit", "-qm", "break turn 2")

    chk_res = runner.invoke(app, ["check", "--config", str(cfg), "--base", base_sha, "--json"])
    assert chk_res.exit_code == 1, chk_res.output
    data = json.loads(chk_res.output)
    assert [t["test_id"] for t in data["report"]["tests"]] == ["chat_case"]
    assert {c["scenario_id"]: c["classification"] for c in data["impact"]["scenarios"]} == {
        "chat_case": "REGRESSED",
        "single_case": "NOT_EVALUATED",
    }
