"""Safe deterministic Jinja prompt template rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jinja2 import StrictUndefined, meta
from jinja2.sandbox import SandboxedEnvironment

from .errors import TemplateError

if TYPE_CHECKING:
    from .models.config import Config
    from .models.test import TestCase


@dataclass(frozen=True)
class RenderedInputs:
    prompt: str | None = None
    messages: list[dict[str, str]] | None = None
    turns: tuple[dict[str, str], ...] = ()


def render_template_string(
    source: str,
    variables: dict[str, Any],
    *,
    label: str = "template",
) -> str:
    environment = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)
    try:
        parsed = environment.parse(source)
        missing = sorted(meta.find_undeclared_variables(parsed) - variables.keys())
        if missing:
            raise TemplateError("Missing prompt variables: " + ", ".join(missing))
        return environment.from_string(source).render(**variables)
    except TemplateError:
        raise
    except Exception as exc:
        raise TemplateError(f"Unable to render {label}: {exc}") from exc


def render_prompt_text(source: str, variables: dict[str, Any]) -> str:
    """Render an inline Jinja2 prompt string using a sandboxed environment."""
    return render_template_string(source, variables, label="prompt text")


def render_prompt(path: Path, variables: dict[str, Any]) -> str:
    if not path.is_file():
        raise TemplateError(f"Prompt file not found: {path}")
    source = path.read_text(encoding="utf-8")
    return render_template_string(source, variables, label=path.name)


def _render_source(
    config: Config,
    config_path: Path,
    variables: dict[str, Any],
    *,
    content: str | None,
    template: str | None,
    label: str,
) -> str:
    if template is not None:
        return render_prompt(config.resolve_path(config_path, template), variables)
    assert content is not None
    return render_template_string(content, variables, label=label)


def render_test_inputs(config: Config, config_path: Path, test: TestCase) -> RenderedInputs:
    rendered_prompt: str | None = None
    rendered_messages: list[dict[str, str]] | None = None

    if test.prompt is not None:
        rendered_prompt = render_prompt(
            config.resolve_path(config_path, test.prompt), test.variables
        )
    elif test.prompt_text is not None:
        rendered_prompt = render_prompt_text(test.prompt_text, test.variables)
    elif test.messages is not None:
        rendered_messages = [
            {
                "role": message.role,
                "content": _render_source(
                    config,
                    config_path,
                    test.variables,
                    content=message.content,
                    template=message.template,
                    label=f"{test.id}.messages[{idx}]",
                ),
            }
            for idx, message in enumerate(test.messages)
        ]

    rendered_turns = tuple(
        {
            "role": turn.role,
            "content": _render_source(
                config,
                config_path,
                test.variables,
                content=turn.content,
                template=turn.template,
                label=f"{test.id}.turns[{idx}]",
            ),
        }
        for idx, turn in enumerate(test.turns)
    )
    return RenderedInputs(
        prompt=rendered_prompt,
        messages=rendered_messages,
        turns=rendered_turns,
    )


def test_template_paths(config: Config, config_path: Path, test: TestCase) -> list[Path]:
    paths: list[Path] = []
    if test.prompt is not None:
        paths.append(config.resolve_path(config_path, test.prompt).resolve())
    if test.messages is not None:
        paths.extend(
            config.resolve_path(config_path, message.template).resolve()
            for message in test.messages
            if message.template is not None
        )
    paths.extend(
        config.resolve_path(config_path, turn.template).resolve()
        for turn in test.turns
        if turn.template is not None
    )
    return paths
