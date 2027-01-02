"""Regression tests for the issue #169 profiling fixes.

Profiling a synthetic 500-case suite showed two repeated costs: every
get_changed_files() call respawned five git subprocesses, and every prompt
render rebuilt a Jinja environment and recompiled the template. These tests
pin the caching behaviour that removes both.
"""

from __future__ import annotations

import os
import subprocess
from unittest.mock import patch

import pytest

from promptdrift.errors import TemplateError
from promptdrift.git import GitContext
from promptdrift.templates import _compiled, render_prompt, render_prompt_text


def _init_repo(path):
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"}
    }
    subprocess.run(
        ["git", "init", "-b", "main", str(path)], check=True, capture_output=True, env=env
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "init",
        ],
        check=True,
        capture_output=True,
        env=env,
    )
    return env


class TestChangedFilesCache:
    def test_repeated_calls_spawn_git_once(self, tmp_path):
        _init_repo(tmp_path)
        (tmp_path / "new.txt").write_text("hello", encoding="utf-8")
        ctx = GitContext(root=tmp_path)

        real_run = subprocess.run
        calls = []

        def counting(*args, **kwargs):
            calls.append(args[0])
            return real_run(*args, **kwargs)

        with patch("promptdrift.git.subprocess.run", counting):
            first = ctx.get_changed_files()
            calls_after_first = len(calls)
            for _ in range(10):
                assert ctx.get_changed_files() == first
            assert ctx.has_uncommitted_prompt_changes([tmp_path / "new.txt"])

        assert first == ["new.txt"]
        assert calls_after_first > 0
        assert len(calls) == calls_after_first

    def test_clear_cache_picks_up_new_changes(self, tmp_path):
        _init_repo(tmp_path)
        ctx = GitContext(root=tmp_path)
        assert ctx.get_changed_files() == []

        (tmp_path / "later.txt").write_text("hello", encoding="utf-8")
        # Run-scoped snapshot: still the cached answer until invalidated.
        assert ctx.get_changed_files() == []

        ctx.clear_cache()
        assert ctx.get_changed_files() == ["later.txt"]

    def test_caller_mutation_does_not_poison_cache(self, tmp_path):
        _init_repo(tmp_path)
        (tmp_path / "new.txt").write_text("hello", encoding="utf-8")
        ctx = GitContext(root=tmp_path)

        ctx.get_changed_files().append("injected.txt")
        assert ctx.get_changed_files() == ["new.txt"]

    def test_base_ref_is_a_separate_cache_key(self, tmp_path):
        env = _init_repo(tmp_path)
        (tmp_path / "tracked.txt").write_text("one", encoding="utf-8")
        subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True, env=env)
        subprocess.run(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-m",
                "add tracked",
            ],
            check=True,
            capture_output=True,
            env=env,
        )
        (tmp_path / "tracked.txt").write_text("two", encoding="utf-8")

        ctx = GitContext(root=tmp_path)
        assert ctx.get_changed_files() == ["tracked.txt"]
        assert ctx.get_changed_files(base_ref="HEAD") == []
        assert ctx.get_changed_files(base_ref="HEAD~1") == ["tracked.txt"]


class TestTemplateCache:
    def test_plain_prompt_renders_to_itself(self):
        assert render_prompt_text("Answer in one line.", {}) == "Answer in one line."
        assert render_prompt_text("Braces {like} this are fine.", {}) == (
            "Braces {like} this are fine."
        )

    def test_plain_prompt_newlines_match_jinja(self):
        # Fast path must preserve Jinja's CRLF/CR to LF conversion and
        # removal of one trailing newline, or provider inputs and
        # provenance hashes change for unchanged prompts.
        assert render_prompt_text("Answer.\n", {}) == "Answer."
        assert render_prompt_text("Answer.\r\n", {}) == "Answer."
        assert render_prompt_text("Answer.\r", {}) == "Answer."
        assert render_prompt_text("a\r\nb", {}) == "a\nb"
        assert render_prompt_text("a\rb", {}) == "a\nb"
        assert render_prompt_text("a\n\n", {}) == "a\n"

    def test_plain_prompt_file_newlines_match_jinja(self, tmp_path):
        prompt = tmp_path / "prompt.txt"
        prompt.write_bytes(b"Answer.\r\n")
        assert render_prompt(prompt, {}) == "Answer."
        prompt.write_bytes(b"a\r\nb\r\n")
        assert render_prompt(prompt, {}) == "a\nb"

    def test_repeated_source_reuses_compiled_template(self):
        _compiled.cache_clear()
        source = "Hello {{ name }}, ticket {{ ticket }}"
        assert render_prompt_text(source, {"name": "Ada", "ticket": 1}) == "Hello Ada, ticket 1"
        assert render_prompt_text(source, {"name": "Bob", "ticket": 2}) == "Hello Bob, ticket 2"
        info = _compiled.cache_info()
        assert info.misses == 1
        assert info.hits == 1

    def test_missing_variable_still_raises_with_cache(self):
        source = "Hello {{ name }}"
        assert render_prompt_text(source, {"name": "Ada"}) == "Hello Ada"
        with pytest.raises(TemplateError, match="Missing prompt variables: name"):
            render_prompt_text(source, {})
