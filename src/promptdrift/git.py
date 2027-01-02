"""Git integration layer to inspect changed files, branches, and merge bases."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


class GitContext:
    """Git queries for one run.

    Changed-files and repo-root results are cached on the instance: a
    context is a run-scoped snapshot, so repeated queries in one process
    (for example per case) do not respawn the same git subprocesses.
    Call clear_cache() before reusing a context after the worktree or
    HEAD may have changed; a fresh context always queries git again.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or self._find_git_root()
        self._is_git_repo_cache: bool | None = None
        self._repo_root_cache: Path | None = None
        self._repo_root_cached = False
        self._changed_files_cache: dict[str | None, tuple[str, ...]] = {}

    def clear_cache(self) -> None:
        """Drop cached git results so the next query re-reads the worktree."""
        self._is_git_repo_cache = None
        self._repo_root_cache = None
        self._repo_root_cached = False
        self._changed_files_cache.clear()

    @staticmethod
    def _find_git_root() -> Path:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
                check=True,
            )
            return Path(res.stdout.strip()).resolve()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return Path(".").resolve()

    def is_git_repo(self) -> bool:
        if self._is_git_repo_cache is not None:
            return self._is_git_repo_cache
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=self.root,
                capture_output=True,
                text=True,
            )
            self._is_git_repo_cache = res.returncode == 0 and res.stdout.strip() == "true"
        except (subprocess.CalledProcessError, FileNotFoundError):
            self._is_git_repo_cache = False
        return self._is_git_repo_cache

    def get_repo_root(self) -> Path | None:
        """Find the worktree root from this context, independently of the shell cwd."""
        if self._repo_root_cached:
            return self._repo_root_cache
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--show-toplevel"],
                cwd=self.root,
                capture_output=True,
                encoding="utf-8",
                check=True,
            )
            self._repo_root_cache = Path(res.stdout.strip()).resolve()
        except (subprocess.CalledProcessError, FileNotFoundError):
            self._repo_root_cache = None
        self._repo_root_cached = True
        return self._repo_root_cache

    def get_current_branch(self) -> str | None:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip() or None
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    def get_head_sha(self) -> str | None:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=True,
            )
            return res.stdout.strip() or None
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    def get_changed_files(self, base_ref: str | None = None) -> list[str]:
        """Return worktree-root-relative paths changed since base_ref, or staged/unstaged.

        Cached per base_ref on this instance; see the class docstring for
        the invalidation contract. A copy is returned so callers cannot
        mutate the cached result.
        """
        cached = self._changed_files_cache.get(base_ref)
        if cached is not None:
            return list(cached)
        if not self.is_git_repo():
            self._changed_files_cache[base_ref] = ()
            return []

        changed: set[str] = set()
        try:
            if base_ref:
                # Compare against base_ref
                res = subprocess.run(
                    ["git", "diff", "--no-relative", "--name-only", "-z", f"{base_ref}...HEAD"],
                    cwd=self.root,
                    capture_output=True,
                    encoding="utf-8",
                )
                if res.returncode == 0:
                    changed.update(path for path in res.stdout.split("\0") if path)
                else:
                    # Fallback to direct diff
                    res = subprocess.run(
                        ["git", "diff", "--no-relative", "--name-only", "-z", base_ref],
                        cwd=self.root,
                        capture_output=True,
                        encoding="utf-8",
                    )
                    if res.returncode == 0:
                        changed.update(path for path in res.stdout.split("\0") if path)
            else:
                # Check staged and unstaged changes against HEAD
                res_unstaged = subprocess.run(
                    ["git", "diff", "--no-relative", "--name-only", "-z"],
                    cwd=self.root,
                    capture_output=True,
                    encoding="utf-8",
                )
                if res_unstaged.returncode == 0:
                    changed.update(path for path in res_unstaged.stdout.split("\0") if path)

                res_staged = subprocess.run(
                    ["git", "diff", "--no-relative", "--name-only", "-z", "--cached"],
                    cwd=self.root,
                    capture_output=True,
                    encoding="utf-8",
                )
                if res_staged.returncode == 0:
                    changed.update(path for path in res_staged.stdout.split("\0") if path)

                # git diff never lists untracked files, so a newly added
                # prompt file would otherwise look unchanged. --exclude-standard
                # keeps .gitignore'd files out. Enumerate from the worktree
                # root (like the --no-relative diffs above) so paths stay
                # root-relative and files outside a config subdirectory are
                # not missed. Decode with os.fsdecode so a non-UTF-8 filename
                # elsewhere in the tree cannot abort the check.
                res_untracked = subprocess.run(
                    ["git", "ls-files", "--others", "--exclude-standard", "-z"],
                    cwd=self.get_repo_root() or self.root,
                    capture_output=True,
                )
                if res_untracked.returncode == 0:
                    changed.update(
                        os.fsdecode(path) for path in res_untracked.stdout.split(b"\0") if path
                    )
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass

        result = tuple(sorted(changed))
        self._changed_files_cache[base_ref] = result
        return list(result)

    def compute_prompt_hash(self, prompt_paths: list[Path]) -> str | None:
        """Compute deterministic SHA-256 hash of referenced prompt file contents.

        Only reads files that exist. Sorts by relative path for stability.
        """
        import hashlib

        contents = []
        for p in prompt_paths:
            # Resolve to absolute path, then try to make relative to root
            try:
                abs_p = p.resolve()
                rel_p = abs_p.relative_to(self.root)
            except ValueError:
                # Outside root or error, use name
                rel_p = Path(p.name)

            if p.is_file():
                try:
                    text = p.read_text(encoding="utf-8")
                    contents.append((str(rel_p.as_posix()), text))
                except OSError:
                    pass

        if not contents:
            return None

        contents.sort(key=lambda x: x[0])

        hasher = hashlib.sha256()
        for rel_path, text in contents:
            hasher.update(f"{rel_path}\x00{text}\x00".encode())

        return hasher.hexdigest()

    def has_uncommitted_prompt_changes(self, prompt_paths: list[Path]) -> bool:
        """Check if any of the referenced prompt files have uncommitted changes."""
        changed = set(self.get_changed_files())
        if not changed:
            return False

        for p in prompt_paths:
            try:
                abs_p = p.resolve()
                rel_p = abs_p.relative_to(self.root)
                if rel_p.as_posix() in changed:
                    return True
            except ValueError:
                pass

        return False
