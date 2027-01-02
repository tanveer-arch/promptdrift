"""Safe deterministic Jinja prompt template rendering."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import StrictUndefined, Template, meta
from jinja2.sandbox import SandboxedEnvironment

from .errors import TemplateError

# One shared environment: constructing a SandboxedEnvironment per case was
# pure overhead, and compiled templates are cached against it below.
_ENVIRONMENT = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)

# Jinja delimiters with the default syntax used by _ENVIRONMENT. A prompt
# containing none of them renders to itself, so it needs no parse/compile.
_DELIMITERS = ("{{", "{%", "{#")


@lru_cache(maxsize=512)
def _compiled(source: str) -> tuple[Template, frozenset[str]]:
    """Compile a template once per distinct source (bounded cache).

    Large suites repeat prompt sources across cases and across
    runner/monitor passes in one process; recompiling each time was the
    top per-case cost in profiling for issue #169.
    """
    parsed = _ENVIRONMENT.parse(source)
    undeclared = frozenset(meta.find_undeclared_variables(parsed))
    return _ENVIRONMENT.from_string(source), undeclared


def _normalize_newlines(source: str) -> str:
    """Match Jinja's default newline handling for the fast path.

    Jinja converts CRLF/CR to LF and drops one trailing newline
    (keep_trailing_newline=False). Skipping that would change provider
    inputs and provenance hashes for unchanged plain prompts.
    """
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    return normalized[:-1] if normalized.endswith("\n") else normalized


def _render(source: str, variables: dict[str, Any], label: str) -> str:
    if not any(delimiter in source for delimiter in _DELIMITERS):
        return _normalize_newlines(source)
    try:
        template, undeclared = _compiled(source)
        missing = sorted(undeclared - variables.keys())
        if missing:
            raise TemplateError("Missing prompt variables: " + ", ".join(missing))
        return template.render(**variables)
    except TemplateError:
        raise
    except Exception as exc:
        raise TemplateError(f"Unable to render {label}: {exc}") from exc


def render_prompt(path: Path, variables: dict[str, Any]) -> str:
    if not path.is_file():
        raise TemplateError(f"Prompt file not found: {path}")
    return _render(path.read_text(encoding="utf-8"), variables, path.name)


def render_prompt_text(source: str, variables: dict[str, Any]) -> str:
    """Render an inline Jinja2 prompt string using a sandboxed environment."""
    return _render(source, variables, "prompt text")
