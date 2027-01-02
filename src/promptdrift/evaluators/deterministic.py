"""Deterministic behavioral contract evaluators."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from jsonschema import ValidationError, validate
from referencing import Registry
from referencing.exceptions import Unresolvable

from promptdrift.errors import EvaluationError
from promptdrift.models.result import EvaluationResult, ModelResponse
from promptdrift.models.test import Assertion


def _reject_json_constant(_token: str) -> Any:
    raise ValueError("non-standard JSON constant")


def _strict_json_loads(value: str) -> Any:
    return json.loads(value, parse_constant=_reject_json_constant)


def _contains_non_finite(value: Any) -> bool:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                return True
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return False


def _result(
    assertion: Assertion, passed: bool, expected: Any, actual: Any, reason: str
) -> EvaluationResult:
    return EvaluationResult(
        passed=passed,
        assertion=assertion.label,
        expected=expected,
        actual=actual,
        reason=reason,
        severity=assertion.severity,
    )


def evaluate_assertion(assertion: Assertion, response: ModelResponse) -> EvaluationResult:
    text = response.output
    kind, value = assertion.type, assertion.value
    if kind == "exact_match":
        passed = text == str(value)
        return _result(
            assertion,
            passed,
            value,
            text,
            "Output exactly matches expected value."
            if passed
            else "Output does not exactly match expected value.",
        )
    if kind == "contains":
        return _result(
            assertion,
            str(value) in text,
            value,
            text,
            "Required text appears in the output."
            if str(value) in text
            else "Required text does not appear in the output.",
        )
    if kind == "not_contains":
        return _result(
            assertion,
            str(value) not in text,
            value,
            text,
            "Forbidden text does not appear in the output."
            if str(value) not in text
            else "Forbidden text appears in the output.",
        )
    if kind == "contains_all":
        missing = [item for item in value if item not in text]
        return _result(
            assertion,
            not missing,
            value,
            text,
            f"Required text does not appear in the output: {missing[0]!r}."
            if missing
            else "All required texts appear in the output.",
        )
    if kind == "contains_any":
        found = next((item for item in value if item in text), None)
        return _result(
            assertion,
            found is not None,
            value,
            text,
            "None of the accepted texts appear in the output."
            if found is None
            else f"Accepted text appears in the output: {found!r}.",
        )
    if kind in {"regex", "not_regex"}:
        try:
            matched = re.search(str(value), text) is not None
        except re.error as exc:
            raise EvaluationError(f"Invalid regex in {assertion.label}: {exc}") from exc
        passed = matched if kind == "regex" else not matched
        return _result(
            assertion,
            passed,
            value,
            text,
            "Pattern condition satisfied." if passed else "Pattern condition was not satisfied.",
        )
    if kind in {"json_valid", "json_schema"}:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            return _result(assertion, False, "valid JSON", text, f"Invalid JSON: {exc.msg}")
        if kind == "json_valid":
            return _result(assertion, True, "valid JSON", text, "Output is valid JSON.")
        try:
            validate(payload, assertion.schema_, registry=Registry())
            return _result(
                assertion, True, assertion.schema_, payload, "JSON matches the required schema."
            )
        except ValidationError as exc:
            return _result(
                assertion, False, assertion.schema_, payload, f"JSON schema failed: {exc.message}"
            )
        except Unresolvable as exc:
            raise EvaluationError("JSON schema references could not be resolved locally.") from exc
    if kind == "tool_called":
        names = [call.name for call in response.tool_calls]
        passed = assertion.name in names
        return _result(
            assertion,
            passed,
            assertion.name,
            names,
            f"Tool '{assertion.name}' was called."
            if passed
            else f"Tool '{assertion.name}' was not called.",
        )
    if kind == "tool_arguments_schema":
        matching = [call for call in response.tool_calls if call.name == assertion.name]
        if not matching:
            return _result(
                assertion,
                False,
                assertion.name,
                [call.name for call in response.tool_calls],
                f"Tool '{assertion.name}' was not called.",
            )
        schema = assertion.schema_
        if schema is None:
            raise EvaluationError("tool_arguments_schema requires a schema")
        for call in matching:
            arguments: Any = call.arguments
            if isinstance(arguments, str):
                try:
                    arguments = _strict_json_loads(arguments)
                except (ValueError, RecursionError):
                    return _result(
                        assertion,
                        False,
                        schema,
                        {"tool": call.name, "argument_error": "malformed JSON"},
                        f"Tool '{call.name}' arguments are not valid JSON.",
                    )
            if not isinstance(arguments, dict):
                return _result(
                    assertion,
                    False,
                    schema,
                    {"tool": call.name, "argument_error": "type"},
                    f"Tool '{call.name}' arguments must be a JSON object.",
                )
            if _contains_non_finite(arguments):
                return _result(
                    assertion,
                    False,
                    schema,
                    {"tool": call.name, "argument_error": "non-finite number"},
                    f"Tool '{call.name}' arguments contain a non-finite number.",
                )
            try:
                validate(arguments, schema, registry=Registry())
            except ValidationError as exc:
                # Use the schema path, never the instance path: instance keys are
                # argument values and must not leak into reports or history.
                location = ".".join(str(item) for item in exc.absolute_schema_path) or "<root>"
                return _result(
                    assertion,
                    False,
                    schema,
                    {"tool": call.name, "argument_error": exc.validator},
                    f"Tool '{call.name}' arguments failed schema validation at "
                    f"{location}: {exc.validator}.",
                )
            except Unresolvable as exc:
                raise EvaluationError(
                    "Tool argument schema references could not be resolved locally."
                ) from exc
        return _result(
            assertion,
            True,
            schema,
            {"tool": assertion.name, "call_count": len(matching)},
            f"Arguments for tool '{assertion.name}' match the required schema.",
        )
    if kind == "no_tool_called":
        names = [call.name for call in response.tool_calls]
        return _result(
            assertion,
            not names,
            [],
            names,
            "No tools were called." if not names else f"Unexpected tool calls: {names}.",
        )
    if kind in {"min_length", "max_length"}:
        actual, expected = len(text), int(value)
        passed = actual >= expected if kind == "min_length" else actual <= expected
        comparison = "at least" if kind == "min_length" else "at most"
        return _result(
            assertion,
            passed,
            expected,
            actual,
            f"Output length is {comparison} {expected}."
            if passed
            else f"Output length must be {comparison} {expected} characters.",
        )
    if kind == "max_tokens":
        if response.output_tokens is None:
            return _result(assertion, False, int(value), None, "Output token usage is unavailable.")
        actual, expected = response.output_tokens, int(value)
        return _result(
            assertion,
            actual <= expected,
            expected,
            actual,
            "Output token limit met." if actual <= expected else "Output token limit exceeded.",
        )
    if kind == "latency_ms":
        actual, expected = response.latency_ms, float(value)
        tolerance = assertion.tolerance_percent
        upper_bound = expected * (1 + tolerance / 100) if tolerance is not None else expected
        passed = actual <= upper_bound
        within_tolerance = passed and actual > expected and tolerance is not None

        if within_tolerance:
            reason = (
                f"Latency {actual:g}ms passed (within {tolerance:g}% tolerance of {expected:g}ms)."
            )
        else:
            reason = "Latency limit met." if passed else "Latency limit exceeded."

        return _result(assertion, passed, expected, actual, reason)
    if kind == "max_ttft_ms":
        if response.ttft_ms is None:
            return _result(
                assertion, False, float(value), None, "Time to first token (TTFT) is unavailable."
            )
        actual_val = response.ttft_ms
        expected_val = float(value)
        tolerance = assertion.tolerance_percent
        upper_bound = (
            expected_val * (1 + tolerance / 100) if tolerance is not None else expected_val
        )
        passed = actual_val <= (upper_bound + 1e-9)
        within_tolerance = passed and actual_val > expected_val and tolerance is not None

        if within_tolerance:
            reason = f"TTFT {actual_val:g}ms passed (within {tolerance:g}% tolerance of {expected_val:g}ms)."
        else:
            reason = "TTFT limit met." if passed else "TTFT limit exceeded."

        return _result(assertion, passed, expected_val, actual_val, reason)
    if kind == "cost_usd":
        if response.estimated_cost_usd is None:
            return _result(assertion, False, float(value), None, "Estimated cost is unavailable.")
        actual, expected = response.estimated_cost_usd, float(value)
        tolerance = assertion.tolerance_percent
        upper_bound = expected * (1 + tolerance / 100) if tolerance is not None else expected
        passed = actual <= upper_bound
        within_tolerance = passed and actual > expected and tolerance is not None

        if within_tolerance:
            reason = (
                f"Estimated cost ${actual:g} passed "
                f"(within {tolerance:g}% tolerance of ${expected:g})."
            )
        else:
            reason = "Estimated cost limit met." if passed else "Estimated cost limit exceeded."

        return _result(assertion, passed, expected, actual, reason)
    raise EvaluationError(f"Unsupported assertion type: {kind}")
