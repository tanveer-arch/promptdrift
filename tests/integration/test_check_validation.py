"""Regression tests for baseline validation and missing-tests policy in `promptdrift check`."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
import typer.main
import yaml
from rich.console import Console
from typer.testing import CliRunner

import promptdrift.cli as cli
from promptdrift.cli import app
from promptdrift.config import load_config
from promptdrift.engine.check import is_ci_environment, orchestrate_check
from promptdrift.errors import BaselineError

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[2]
_ACTION_SPEC = importlib.util.spec_from_file_location("action_run", ROOT / "action" / "run.py")
assert _ACTION_SPEC is not None and _ACTION_SPEC.loader is not None
action_runner = importlib.util.module_from_spec(_ACTION_SPEC)
_ACTION_SPEC.loader.exec_module(action_runner)


def _plain_text(output: str) -> str:
    stripped = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output)
    return " ".join(stripped.split())


CI_ENV_VARS = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "TRAVIS",
    "BUILDKITE",
    "TF_BUILD",
    "JENKINS_URL",
)


@pytest.fixture
def clean_local_env(monkeypatch):
    for var in CI_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _write_suite(
    root: Path,
    tests: list[dict],
    *,
    policy: dict | None = None,
    prompt_texts: dict[str, str] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    prompt_texts = prompt_texts or {}
    for test in tests:
        prompt_path = root / test["prompt"]
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(
            prompt_texts.get(test["prompt"], "expected output"), encoding="utf-8"
        )

    payload: dict = {
        "version": 1,
        "provider": {"type": "mock", "model": "local-echo"},
        "baseline": {"path": "promptdrift.baseline.json"},
        "tests": tests,
    }
    if policy is not None:
        payload["policy"] = policy

    config_path = root / "promptdrift.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


def _default_tests() -> list[dict]:
    return [
        {
            "id": "keep",
            "prompt": "prompts/keep.txt",
            "assertions": [{"type": "exact_match", "value": "expected output"}],
        },
        {
            "id": "deleted",
            "prompt": "prompts/deleted.txt",
            "assertions": [{"type": "exact_match", "value": "expected output"}],
        },
    ]


class TestMissingBaselineValidation:
    def test_missing_baseline_strict_mode_fails_before_provider_calls(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        config_path = _write_suite(tmp_path, _default_tests()[:1])
        calls = []
        monkeypatch.setattr(
            "promptdrift.engine.check.run_suite", lambda *a, **kw: calls.append(True)
        )

        result = runner.invoke(app, ["check", "--config", str(config_path), "--require-baseline"])
        assert result.exit_code == 2
        plain_output = _plain_text(result.output)
        assert "Baseline file not found" in plain_output
        assert "--require-baseline" in plain_output
        assert "promptdrift baseline" in plain_output
        assert not calls

    def test_orchestrate_check_require_baseline_raises_before_provider_calls(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        config_path = _write_suite(tmp_path, _default_tests()[:1])
        config, resolved = load_config(config_path)
        calls = []
        monkeypatch.setattr(
            "promptdrift.engine.check.run_suite", lambda *a, **kw: calls.append(True)
        )

        with pytest.raises(BaselineError, match="--require-baseline"):
            orchestrate_check(config, resolved, require_baseline=True)
        assert not calls

    @pytest.mark.parametrize(
        ("env_var", "env_value"),
        [
            ("CI", "true"),
            ("CI", "1"),
            ("CI", "TRUE"),
            ("GITHUB_ACTIONS", "true"),
            ("GITLAB_CI", "true"),
            ("CIRCLECI", "true"),
            ("TRAVIS", "true"),
            ("BUILDKITE", "true"),
            ("TF_BUILD", "True"),
            ("JENKINS_URL", "https://jenkins.example.invalid"),
        ],
    )
    def test_missing_baseline_in_ci_fails_automatically(
        self, tmp_path, clean_local_env, monkeypatch, env_var, env_value
    ):
        monkeypatch.setenv(env_var, env_value)
        assert is_ci_environment() is True
        config_path = _write_suite(tmp_path, _default_tests()[:1])
        calls = []
        monkeypatch.setattr(
            "promptdrift.engine.check.run_suite", lambda *a, **kw: calls.append(True)
        )

        result = runner.invoke(app, ["check", "--config", str(config_path)])
        assert result.exit_code == 2
        plain_output = _plain_text(result.output)
        assert "Baseline file not found" in plain_output
        assert "CI" in plain_output
        assert "promptdrift baseline" in plain_output
        assert not calls

    @pytest.mark.parametrize(
        ("env_var", "env_value"),
        [
            ("CI", "false"),
            ("CI", "0"),
            ("CI", ""),
            ("GITHUB_ACTIONS", "false"),
            ("JENKINS_URL", ""),
        ],
    )
    def test_falsy_ci_env_vars_do_not_enable_strict_mode(
        self, tmp_path, clean_local_env, monkeypatch, env_var, env_value
    ):
        monkeypatch.setenv(env_var, env_value)
        assert is_ci_environment() is False
        config_path = _write_suite(tmp_path, _default_tests()[:1])

        result = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["impact"]["new_scenarios"] == 1

    def test_missing_baseline_in_permitted_local_mode_succeeds(self, tmp_path, clean_local_env):
        config_path = _write_suite(tmp_path, _default_tests()[:1])

        result = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.output)
        assert data["impact"]["new_scenarios"] == 1
        assert data["impact"]["scenarios"][0]["classification"] == "NEW"

    def test_missing_baseline_local_mode_still_fails_on_assertion_failure(
        self, tmp_path, clean_local_env
    ):
        config_path = _write_suite(
            tmp_path,
            _default_tests()[:1],
            prompt_texts={"prompts/keep.txt": "unexpected output"},
        )

        result = runner.invoke(app, ["check", "--config", str(config_path)])
        assert result.exit_code == 1


class TestDeletedTestsPolicy:
    def _setup_with_deleted_test(
        self,
        tmp_path: Path,
        *,
        policy: dict | None = None,
        keep_prompt_text: str = "expected output",
    ) -> Path:
        tests = _default_tests()
        config_path = _write_suite(tmp_path, tests, policy=policy)
        baseline_res = runner.invoke(app, ["baseline", "--config", str(config_path)])
        assert baseline_res.exit_code == 0, baseline_res.output

        # Remove the second test from configuration while keeping the baseline intact.
        _write_suite(
            tmp_path,
            tests[:1],
            policy=policy,
            prompt_texts={"prompts/keep.txt": keep_prompt_text},
        )
        return config_path

    def test_deleted_tests_under_default_warning_policy(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path)

        result = runner.invoke(app, ["check", "--config", str(config_path)])
        assert result.exit_code == 0, result.output
        plain = _plain_text(result.output)
        assert "1 missing" in plain
        assert "Missing Tests (Warning)" in plain
        assert "deleted" in plain

        json_res = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert json_res.exit_code == 0, json_res.output
        data = json.loads(json_res.output)
        assert data["impact"]["missing_scenarios"] == 1
        missing_cases = [s for s in data["impact"]["scenarios"] if s["classification"] == "MISSING"]
        assert [c["scenario_id"] for c in missing_cases] == ["deleted"]

    def test_deleted_tests_under_explicit_warning_policy(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "warn"})

        result = runner.invoke(app, ["check", "--config", str(config_path)])
        assert result.exit_code == 0, result.output
        plain = _plain_text(result.output)
        assert "Missing Tests (Warning)" in plain
        assert "deleted" in plain

    def test_deleted_tests_under_config_failure_policy(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "fail"})

        result = runner.invoke(app, ["check", "--config", str(config_path)])
        assert result.exit_code == 1
        normalized_output = _plain_text(result.output)
        assert "Missing Tests (Policy Failure)" in normalized_output
        assert "deleted" in normalized_output
        assert "promptdrift baseline --force" in normalized_output

    def test_deleted_tests_under_failure_policy_json_and_junit(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "fail"})
        junit_path = tmp_path / "reports" / "check.xml"

        result = runner.invoke(
            app,
            [
                "check",
                "--config",
                str(config_path),
                "--json",
                "--junit-xml",
                str(junit_path),
            ],
        )
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert data["impact"]["missing_scenarios"] == 1
        assert junit_path.is_file()
        root = ET.parse(junit_path).getroot()
        assert root.tag == "testsuites"
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.attrib["tests"] == "2"
        assert suite.attrib["failures"] == "1"
        missing_case = suite.find("./testcase[@name='deleted']")
        assert missing_case is not None
        failure = missing_case.find("failure")
        assert failure is not None
        assert failure.attrib["type"] == "missing_test"
        props = {
            p.attrib["name"]: p.attrib["value"] for p in suite.findall("./properties/property")
        }
        assert props["missing_scenarios"] == "1"
        assert props["missing_tests_policy"] == "fail"
        assert props["missing_scenario_ids"] == "deleted"

    def test_deleted_tests_under_warning_policy_junit_preserves_zero_failures(
        self, tmp_path, clean_local_env
    ):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "warn"})
        junit_path = tmp_path / "reports" / "check-warn.xml"

        result = runner.invoke(
            app,
            ["check", "--config", str(config_path), "--junit-xml", str(junit_path)],
        )
        assert result.exit_code == 0, result.output
        assert junit_path.is_file()
        root = ET.parse(junit_path).getroot()
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.attrib["tests"] == "1"
        assert suite.attrib["failures"] == "0"
        assert suite.find(".//failure") is None
        props = {
            p.attrib["name"]: p.attrib["value"] for p in suite.findall("./properties/property")
        }
        assert props["missing_scenarios"] == "1"
        assert props["missing_tests_policy"] == "warn"
        assert props["missing_scenario_ids"] == "deleted"

    def test_deleted_tests_cli_flag_overrides_config_policy(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "fail"})
        warn_res = runner.invoke(
            app, ["check", "--config", str(config_path), "--missing-tests", "warn"]
        )
        assert warn_res.exit_code == 0, warn_res.output
        assert "Missing Tests (Warning)" in _plain_text(warn_res.output)

        default_config = self._setup_with_deleted_test(tmp_path / "sub")
        fail_res = runner.invoke(
            app, ["check", "--config", str(default_config), "--missing-tests", "fail"]
        )
        assert fail_res.exit_code == 1
        assert "Missing Tests (Policy Failure)" in _plain_text(fail_res.output)

    def test_warn_policy_with_deleted_test_and_failing_new_test(self, tmp_path, clean_local_env):
        baseline_tests = [
            {
                "id": "test_a",
                "prompt": "prompts/test_a.txt",
                "assertions": [{"type": "exact_match", "value": "expected output"}],
            }
        ]
        config_path = _write_suite(tmp_path, baseline_tests, policy={"missing_tests": "warn"})
        assert runner.invoke(app, ["baseline", "--config", str(config_path)]).exit_code == 0

        # Delete baseline test A and add failing new test B.
        updated_tests = [
            {
                "id": "test_b",
                "prompt": "prompts/test_b.txt",
                "assertions": [{"type": "exact_match", "value": "expected output"}],
            }
        ]
        _write_suite(
            tmp_path,
            updated_tests,
            policy={"missing_tests": "warn"},
            prompt_texts={"prompts/test_b.txt": "failing output"},
        )

        json_res = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert json_res.exit_code == 1
        data = json.loads(json_res.output)
        assert data["impact"]["regressed"] == 0
        assert data["impact"]["missing_scenarios"] == 1
        assert data["impact"]["missing_tests_policy"] == "warn"
        assert {s["scenario_id"]: s["classification"] for s in data["impact"]["scenarios"]} == {
            "test_b": "NEW",
            "test_a": "MISSING",
        }

        summary_md = action_runner.summary(data, "check", json_res.exit_code)
        assert "missing_tests policy: fail" not in summary_md
        assert "Missing Tests (Policy Failure)" not in summary_md
        assert "test\\_a: Missing Tests (Warning)" in summary_md

        term_res = runner.invoke(app, ["check", "--config", str(config_path)])
        assert term_res.exit_code == 1
        plain_term = _plain_text(term_res.output)
        assert "Missing Tests (Warning)" in plain_term
        assert "Missing Tests (Policy Failure)" not in plain_term
        assert "test_a" in plain_term

    def test_fail_policy_reports_failure_label_and_policy(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "fail"})

        json_res = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert json_res.exit_code == 1
        data = json.loads(json_res.output)
        assert data["impact"]["missing_tests_policy"] == "fail"
        summary_md = action_runner.summary(data, "check", json_res.exit_code)
        assert "missing_tests policy: fail" in summary_md
        assert "deleted: Missing Tests (Policy Failure)" in summary_md

        term_res = runner.invoke(app, ["check", "--config", str(config_path)])
        assert term_res.exit_code == 1
        plain_term = _plain_text(term_res.output)
        assert "Missing Tests (Policy Failure)" in plain_term
        assert "deleted" in plain_term

    def test_cli_override_fail_over_yaml_warn_updates_all_reports(self, tmp_path, clean_local_env):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "warn"})
        junit_path = tmp_path / "reports" / "override.xml"

        json_res = runner.invoke(
            app,
            [
                "check",
                "--config",
                str(config_path),
                "--missing-tests",
                "fail",
                "--json",
                "--junit-xml",
                str(junit_path),
            ],
        )
        assert json_res.exit_code == 1
        data = json.loads(json_res.output)
        assert data["impact"]["missing_tests_policy"] == "fail"
        summary_md = action_runner.summary(data, "check", json_res.exit_code)
        assert "missing_tests policy: fail" in summary_md
        assert "deleted: Missing Tests (Policy Failure)" in summary_md
        assert "Missing Tests (Warning)" not in summary_md

        root = ET.parse(junit_path).getroot()
        suite = root.find("testsuite")
        assert suite is not None
        assert suite.attrib["failures"] == "1"
        props = {
            p.attrib["name"]: p.attrib["value"] for p in suite.findall("./properties/property")
        }
        assert props["missing_tests_policy"] == "fail"

        term_res = runner.invoke(
            app, ["check", "--config", str(config_path), "--missing-tests", "fail"]
        )
        assert term_res.exit_code == 1
        plain_term = _plain_text(term_res.output)
        assert "Missing Tests (Policy Failure)" in plain_term
        assert "Missing Tests (Warning)" not in plain_term

    def test_deleted_tests_non_utf_console(self, tmp_path, clean_local_env, monkeypatch):
        config_path = self._setup_with_deleted_test(tmp_path, policy={"missing_tests": "fail"})
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        monkeypatch.setattr(cli, "console", Console(file=stream, color_system=None))

        result = runner.invoke(app, ["check", "--config", str(config_path)])
        assert result.exit_code == 1

    def test_deleted_test_is_not_masked_by_selective_git_check(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        repo = tmp_path / "repo"
        repo.mkdir()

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
                cwd=repo,
                text=True,
            ).strip()

        git("init", "-q")
        tests = _default_tests()
        config_path = _write_suite(repo, tests, policy={"missing_tests": "fail"})
        assert runner.invoke(app, ["baseline", "--config", str(config_path)]).exit_code == 0
        git("add", ".")
        git("commit", "-qm", "initial baseline")
        base = git("rev-parse", "HEAD")

        # Delete one test and commit; only `keep` remains.
        _write_suite(repo, tests[:1], policy={"missing_tests": "fail"})
        git("add", ".")
        git("commit", "-qm", "delete test")

        monkeypatch.setenv("CI", "true")
        res = runner.invoke(app, ["check", "--config", str(config_path), "--base", base, "--json"])
        assert res.exit_code == 1
        data = json.loads(res.output)
        assert data["impact"]["missing_scenarios"] == 1
        assert data["impact"]["not_evaluated"] == 0
        assert {s["scenario_id"]: s["classification"] for s in data["impact"]["scenarios"]} == {
            "keep": "UNCHANGED",
            "deleted": "MISSING",
        }

    def test_selectively_skipped_not_evaluated_test_does_not_trigger_missing_tests_fail(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        repo = tmp_path / "repo_selective"
        repo.mkdir()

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
                cwd=repo,
                text=True,
            ).strip()

        git("init", "-q")
        tests = [
            {
                "id": "changed",
                "prompt": "prompts/changed.txt",
                "assertions": [{"type": "contains", "value": "expected"}],
            },
            {
                "id": "unaffected",
                "prompt": "prompts/unaffected.txt",
                "assertions": [{"type": "contains", "value": "expected"}],
            },
        ]
        config_path = _write_suite(repo, tests, policy={"missing_tests": "fail"})
        assert runner.invoke(app, ["baseline", "--config", str(config_path)]).exit_code == 0
        git("add", ".")
        git("commit", "-qm", "initial baseline")
        base = git("rev-parse", "HEAD")

        # Edit only `changed`'s prompt; `unaffected` stays in config and should be NOT_EVALUATED.
        (repo / "prompts" / "changed.txt").write_text("expected updated wording", encoding="utf-8")
        git("add", "prompts/changed.txt")
        git("commit", "-qm", "update changed prompt only")

        monkeypatch.setenv("CI", "true")
        res = runner.invoke(app, ["check", "--config", str(config_path), "--base", base, "--json"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["impact"]["missing_scenarios"] == 0
        assert data["impact"]["not_evaluated"] == 1
        assert {s["scenario_id"]: s["classification"] for s in data["impact"]["scenarios"]} == {
            "changed": "CHANGED_BUT_VALID",
            "unaffected": "NOT_EVALUATED",
        }


class TestValidAndRegressedBaselines:
    def test_valid_baseline_with_no_regressions_passes_everywhere(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        config_path = _write_suite(tmp_path, _default_tests(), policy={"missing_tests": "fail"})
        assert runner.invoke(app, ["baseline", "--config", str(config_path)]).exit_code == 0

        # Local mode
        local_res = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert local_res.exit_code == 0, local_res.output
        local_data = json.loads(local_res.output)
        assert local_data["impact"]["regressed"] == 0
        assert local_data["impact"]["missing_scenarios"] == 0
        assert local_data["impact"]["unchanged"] == 2

        # Explicit strict mode
        strict_res = runner.invoke(
            app, ["check", "--config", str(config_path), "--require-baseline"]
        )
        assert strict_res.exit_code == 0, strict_res.output

        # CI mode
        monkeypatch.setenv("CI", "true")
        ci_res = runner.invoke(app, ["check", "--config", str(config_path)])
        assert ci_res.exit_code == 0, ci_res.output

    def test_existing_regression_behavior_fails_with_exit_code_1(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        config_path = _write_suite(tmp_path, _default_tests())
        assert runner.invoke(app, ["baseline", "--config", str(config_path)]).exit_code == 0

        # Break one prompt so its contract fails
        (tmp_path / "prompts" / "keep.txt").write_text("broken output", encoding="utf-8")

        monkeypatch.setenv("CI", "true")
        res = runner.invoke(app, ["check", "--config", str(config_path), "--json"])
        assert res.exit_code == 1
        data = json.loads(res.output)
        assert data["impact"]["regressed"] == 1
        assert sum(t["status"] == "FAIL" for t in data["report"]["tests"]) == 1

    def test_corrupt_baseline_still_fails_with_exit_code_2(self, tmp_path, clean_local_env):
        config_path = _write_suite(tmp_path, _default_tests()[:1])
        (tmp_path / "promptdrift.baseline.json").write_text("{corrupt", encoding="utf-8")

        res = runner.invoke(app, ["check", "--config", str(config_path)])
        assert res.exit_code == 2
        assert "Invalid baseline" in _plain_text(res.output)


class TestCLIFlagsAndBackwardCompatibility:
    def test_check_help_documents_new_flags(self):
        command = typer.main.get_command(app).commands["check"]
        registered_opts = {opt for param in command.params for opt in param.opts}
        assert "--require-baseline" in registered_opts
        assert "--missing-tests" in registered_opts

        result = runner.invoke(app, ["check", "--help"])
        assert result.exit_code == 0
        plain_output = _plain_text(result.output)
        assert "--require-baseline" in plain_output
        assert "--missing-tests" in plain_output

    def test_invalid_missing_tests_flag_is_rejected(self, tmp_path, clean_local_env):
        config_path = _write_suite(tmp_path, _default_tests()[:1])
        result = runner.invoke(
            app, ["check", "--config", str(config_path), "--missing-tests", "bogus"]
        )
        assert result.exit_code == 2
        assert "Missing-tests policy must be either" in _plain_text(result.output)

    def test_accept_without_baseline_still_works_in_ci(
        self, tmp_path, clean_local_env, monkeypatch
    ):
        monkeypatch.setenv("CI", "true")
        config_path = _write_suite(tmp_path, _default_tests()[:1])

        result = runner.invoke(app, ["accept", "--config", str(config_path), "--force"])
        assert result.exit_code == 0, result.output
        assert (tmp_path / "promptdrift.baseline.json").is_file()
