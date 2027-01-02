"""Privacy redaction for captured interactions.

Built-in patterns for email, phone, and API-token-like strings.
Custom redaction callbacks supported. Text fields and the string values
inside captured template variables share the same rules.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from typing import Any

# Built-in redaction patterns
EMAIL_PATTERN = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
PHONE_PATTERN = r"\+?1?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"
API_TOKEN_PATTERN = r"(?:Bearer\s+|sk-|api[_-]?key[=:]\s*)[A-Za-z0-9_\-./]{8,}"

BUILTIN_PATTERNS = {
    "email": EMAIL_PATTERN,
    "phone": PHONE_PATTERN,
    "api_token": API_TOKEN_PATTERN,
}

_REDACTED = "[REDACTED]"


class RedactionWarning(UserWarning):
    """Warning emitted when a redaction rule or callback fails."""


def apply_redaction(
    text: str,
    patterns: list[str] | None = None,
    callback: Callable[[str], str] | None = None,
) -> str:
    """Apply regex patterns and optional callback to redact sensitive data.

    Args:
        text: The text to redact.
        patterns: List of regex pattern strings. Each can be a built-in
            name (``"email"``, ``"phone"``, ``"api_token"``) or a raw regex.
        callback: Optional custom redaction function applied after patterns.

    Returns:
        The redacted text.
    """
    if not text:
        return text

    result = text
    for pattern in patterns or []:
        # Resolve built-in pattern names
        resolved = BUILTIN_PATTERNS.get(pattern, pattern)
        try:
            result = re.sub(resolved, _REDACTED, result)
        except re.error as exc:
            warnings.warn(
                f"Skipping invalid redaction pattern '{pattern}': {exc}",
                RedactionWarning,
            )

    if callback is not None:
        try:
            result = callback(result)
        except Exception as exc:
            warnings.warn(
                f"Redaction callback raised {type(exc).__name__}: {exc}",
                RedactionWarning,
            )

    return result


def _redact_nested(
    value: Any,
    patterns: list[str] | None,
    callback: Callable[[str], str] | None,
) -> Any:
    if isinstance(value, str):
        return apply_redaction(value, patterns, callback)
    if isinstance(value, dict):
        return {key: _redact_nested(item, patterns, callback) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_nested(item, patterns, callback) for item in value]
    return value


def redact_variables(
    variables: dict[str, Any] | None,
    patterns: list[str] | None = None,
    callback: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Apply the redaction policy to string values inside template variables.

    Captured template variables are persisted with the interaction and later
    promoted into the committed scenario library, so they cross the same
    privacy boundary as the recorded input and output.

    Keys and non-string values are left untouched: template rendering and
    value types must survive redaction, and identifiers are not free text.

    Args:
        variables: Captured template variables, possibly nested.
        patterns: List of regex pattern strings, built-in names or raw regex.
        callback: Optional custom redaction function applied after patterns.

    Returns:
        A new mapping with redacted string values.
    """
    if not variables:
        return {}
    return _redact_nested(variables, patterns, callback)
