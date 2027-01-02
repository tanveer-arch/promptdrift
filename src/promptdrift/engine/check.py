"""Orchestration for git-aware selective scenario check and impact analysis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from promptdrift.engine.baseline import load_baseline
from promptdrift.engine.runner import run_suite
from promptdrift.engine.suite import (  # noqa: F401 (public compatibility)
    resolve_suite,
    scenario_to_test_case,
)
from promptdrift.errors import BaselineError, ConfigError
from promptdrift.git import GitContext
from promptdrift.impact import ImpactRadiusReport, calculate_impact_radius
from promptdrift.models import Config, RegressionReport, TestCase
from promptdrift.storage.snapshots import save_snapshot, snapshot_from_report

_TRUTHY_CI_VALUES = frozenset({"1", "true", "yes"})
_CI_BOOLEAN_VARS = (
    "CI",
    "GITHUB_ACTIONS",
    "GITLAB_CI",
    "CIRCLECI",
    "TRAVIS",
    "BUILDKITE",
    "TF_BUILD",
)


def is_ci_environment() -> bool:
    """Return True when running inside a recognized CI environment."""
    for name in _CI_BOOLEAN_VARS:
        if os.environ.get(name, "").strip().lower() in _TRUTHY_CI_VALUES:
            return True
    return bool(os.environ.get("JENKINS_URL", "").strip())


def orchestrate_check(
    config: Config,
    config_path: Path,
    *,
    base_ref: str | None = None,
    scenario_file: Path | None = None,
    selective: bool = True,
    require_baseline: bool | None = None,
    missing_tests_policy: Literal["warn", "fail"] | None = None,
) -> tuple[RegressionReport, ImpactRadiusReport]:
    if base_ref and base_ref.startswith("-"):
        raise ConfigError("Git base refs must not start with '-'.")
    git = GitContext(root=config_path.parent)
    changed_files = git.get_changed_files(base_ref=base_ref)

    active_config, scenario_metadata = resolve_suite(config, config_path, scenario_file)
    tests = active_config.tests

    # Validate the baseline before making potentially billable provider calls.
    baseline_path = config.resolve_path(config_path, config.baseline.path)
    strict_baseline = is_ci_environment() if require_baseline is None else require_baseline
    if strict_baseline:
        try:
            baseline = load_baseline(baseline_path)
        except BaselineError as exc:
            if not baseline_path.is_file():
                reason = (
                    "Strict baseline validation is enabled (--require-baseline)."
                    if require_baseline
                    else "Strict baseline validation is enforced in CI environments."
                )
                raise BaselineError(f"{exc} {reason}") from exc
            raise
    else:
        baseline = load_baseline(baseline_path) if baseline_path.exists() else None

    # Selective scenario execution if git changed files are available
    selected_tests = tests
    skipped_ids: set[str] = set()
    repo_root = git.get_repo_root()
    changed_paths = {(repo_root / item).resolve() for item in changed_files} if repo_root else set()
    prompt_paths_by_id = {
        test.id: config.resolve_path(config_path, test.prompt).resolve()
        for test in tests
        if test.prompt is not None
    }
    # Git paths are worktree-relative; prompts are config-relative, as in the runner.
    # Only select cases when every change maps to a known prompt. Otherwise run all.
    if selective and changed_paths and changed_paths <= set(prompt_paths_by_id.values()):
        affected: list[TestCase] = [
            test for test in tests if prompt_paths_by_id.get(test.id) in changed_paths
        ]
        skipped_ids = {t.id for t in tests} - {t.id for t in affected}
        selected_tests = affected

    active_config.tests = selected_tests

    # If no tests exist to run, raise or return empty
    report = run_suite(active_config, config_path)

    if baseline is not None:
        report.baseline_path = str(baseline_path)

    current_git_sha = git.get_head_sha()
    prompt_paths = [
        config.resolve_path(config_path, t.prompt) for t in tests if t.prompt is not None
    ]
    current_prompt_hash = git.compute_prompt_hash(prompt_paths)

    resolved_missing_tests_policy: Literal["warn", "fail"] = missing_tests_policy or (
        config.policy.missing_tests if config.policy else "warn"
    )
    impact = calculate_impact_radius(
        report,
        baseline,
        scenario_metadata=scenario_metadata,
        skipped_ids=skipped_ids,
        current_git_sha=current_git_sha,
        current_prompt_hash=current_prompt_hash,
        missing_tests_policy=resolved_missing_tests_policy,
    )
    active_config, _ = resolve_suite(config, config_path, scenario_file)
    save_snapshot(
        snapshot_from_report(
            report,
            active_config,
            [test.id for test in active_config.tests],
            source="check",
        ),
        config_path,
    )
    return report, impact
