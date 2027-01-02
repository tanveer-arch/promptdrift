"""Offline profile for large suites (issue #169).

Builds a synthetic suite (500 cases by default, mock provider, temp git
repo with one prompt changed) and reports median timings plus git
subprocess counts for monitor, check, and repeated changed-files queries.

Usage: python scripts/profile_large_suite.py [--cases 500] [--reps 3]
Requires promptdrift installed (pip install -e .). No network calls.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from promptdrift.engine.baseline import write_baseline
from promptdrift.engine.check import orchestrate_check
from promptdrift.engine.monitor import monitor_suite
from promptdrift.engine.runner import run_suite
from promptdrift.git import GitContext
from promptdrift.models import Config


def build_suite(cases: int) -> tuple[Config, Path]:
    tmp = Path(tempfile.mkdtemp(prefix="promptdrift-profile-"))
    subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
    subprocess.run(["git", "config", "user.email", "profile@example.invalid"], cwd=tmp, check=True)
    subprocess.run(["git", "config", "user.name", "profile"], cwd=tmp, check=True)
    (tmp / "prompts").mkdir()
    tests = []
    for i in range(cases):
        (tmp / "prompts" / f"p{i}.txt").write_text(f"Case {i}: answer ok {i}", encoding="utf-8")
        tests.append(
            {
                "id": f"case-{i}",
                "prompt": f"prompts/p{i}.txt",
                "assertions": [{"type": "contains", "value": f"ok {i}"}],
            }
        )
    config = Config.model_validate({"provider": {"type": "mock", "model": "echo"}, "tests": tests})
    path = tmp / "promptdrift.yaml"
    path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=tmp, check=True)
    (tmp / "prompts" / "p0.txt").write_text("Case 0: answer ok 0 changed", encoding="utf-8")
    write_baseline(tmp / config.baseline.path, run_suite(config, path))
    return config, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    config, path = build_suite(args.cases)
    tmp = path.parent

    real_run = subprocess.run
    git_calls = {"count": 0}

    def counting(*a, **kwargs):
        if a and isinstance(a[0], (list, tuple)) and a[0] and a[0][0] == "git":
            git_calls["count"] += 1
        return real_run(*a, **kwargs)

    subprocess.run = counting  # type: ignore[misc]

    def timed(label, fn):
        times = []
        calls = 0
        for _ in range(args.reps):
            git_calls["count"] = 0
            start = time.perf_counter()
            fn()
            times.append((time.perf_counter() - start) * 1000)
            calls = git_calls["count"]
        median = sorted(times)[len(times) // 2]
        print(f"{label}: median {median:.1f} ms, git subprocesses per run {calls}")

    print(f"Synthetic suite: {args.cases} cases, mock provider, reps {args.reps}")
    timed(
        "monitor(samples=1)", lambda: monitor_suite(config, path, samples=1, persist_snapshot=False)
    )
    timed("check(selective)", lambda: orchestrate_check(config, path))
    timed("check(full)", lambda: orchestrate_check(config, path, selective=False))

    def repeated_changed_files():
        ctx = GitContext(root=tmp)
        return [ctx.get_changed_files() for _ in range(20)]

    def repeated_has_uncommitted():
        ctx = GitContext(root=tmp)
        return [
            ctx.has_uncommitted_prompt_changes([tmp / "prompts" / f"p{i}.txt"]) for i in range(20)
        ]

    timed("get_changed_files x20 same context", repeated_changed_files)
    timed("has_uncommitted_prompt_changes x20", repeated_has_uncommitted)


if __name__ == "__main__":
    main()
