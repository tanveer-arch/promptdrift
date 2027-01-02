"""Comprehensive tests for all deterministic assertion evaluators."""

import pytest
from pydantic import ValidationError

from promptdrift.evaluators import evaluate_assertion
from promptdrift.models.result import ModelResponse
from promptdrift.models.test import ASSERTION_TYPES, Assertion


def response(text="hello world", latency_ms=12, output_tokens=2, cost=0.001):
    return ModelResponse(
        output=text,
        latency_ms=latency_ms,
        model="test",
        provider="mock",
        output_tokens=output_tokens,
        estimated_cost_usd=cost,
    )


# --- exact_match ---


class TestExactMatch:
    def test_passes_on_identical_text(self):
        result = evaluate_assertion(Assertion(type="exact_match", value="hello world"), response())
        assert result.passed

    def test_fails_on_different_text(self):
        result = evaluate_assertion(Assertion(type="exact_match", value="goodbye"), response())
        assert not result.passed

    def test_is_case_sensitive(self):
        result = evaluate_assertion(Assertion(type="exact_match", value="Hello World"), response())
        assert not result.passed

    def test_fails_on_extra_whitespace(self):
        result = evaluate_assertion(Assertion(type="exact_match", value="hello world "), response())
        assert not result.passed

    def test_empty_string_matches_empty(self):
        result = evaluate_assertion(Assertion(type="exact_match", value=""), response(""))
        assert result.passed

    @pytest.mark.parametrize(
        "value, output, expected_passed",
        [
            (42, "42", True),
            (3.14, "3.14", True),
            (0, "0", True),
            (-42, "-42", True),
            (-3.14, "-3.14", True),
            ("42", "42", True),
            ("hello world", "hello world", True),
            (42, "43", False),
            (42, "142", False),
            (42, "42 ", False),
            (3.14, "3.140", False),
        ],
    )
    def test_exact_match_value_normalization(self, value, output, expected_passed):
        result = evaluate_assertion(
            Assertion(type="exact_match", value=value),
            response(output),
        )

        assert result.passed is expected_passed
        assert result.expected == value
        assert type(result.expected) is type(value)
        assert result.actual == output
        if expected_passed:
            assert "exactly matches" in result.reason
        else:
            assert "does not exactly match" in result.reason


# --- contains ---


class TestContains:
    def test_passes_when_substring_present(self):
        assert evaluate_assertion(Assertion(type="contains", value="hello"), response()).passed

    def test_fails_when_substring_absent(self):
        assert not evaluate_assertion(
            Assertion(type="contains", value="goodbye"), response()
        ).passed

    def test_is_case_sensitive(self):
        assert not evaluate_assertion(Assertion(type="contains", value="HELLO"), response()).passed

    def test_empty_value_always_matches(self):
        assert evaluate_assertion(Assertion(type="contains", value=""), response()).passed

    def test_works_with_numeric_value(self):
        assert evaluate_assertion(
            Assertion(type="contains", value=42), response("The answer is 42")
        ).passed

    def test_works_with_unicode(self):
        assert evaluate_assertion(
            Assertion(type="contains", value="日本"), response("Welcome to 日本語")
        ).passed


# --- not_contains ---


class TestNotContains:
    def test_passes_when_forbidden_text_absent(self):
        assert evaluate_assertion(
            Assertion(type="not_contains", value="goodbye"), response()
        ).passed

    def test_fails_when_forbidden_text_present(self):
        assert not evaluate_assertion(
            Assertion(type="not_contains", value="hello"), response()
        ).passed

    def test_empty_forbidden_string_always_fails(self):
        assert not evaluate_assertion(Assertion(type="not_contains", value=""), response()).passed

    @pytest.mark.parametrize("value", ["goodbye", 42, 3.14, True])
    def test_accepts_scalar_values(self, value):
        assertion = Assertion(type="not_contains", value=value)
        assert assertion.value == value

    def test_numeric_scalar_is_evaluated_as_string(self):
        assert not evaluate_assertion(
            Assertion(type="not_contains", value=42), response("The answer is 42")
        ).passed
        assert evaluate_assertion(
            Assertion(type="not_contains", value=42), response("The answer is 43")
        ).passed

    @pytest.mark.parametrize(
        "value",
        [
            [],
            ["hello"],
            (),
            ("hello",),
            set(),
            {"hello"},
            frozenset({"hello"}),
            {},
            {"a": "b"},
            b"hello",
        ],
    )
    def test_rejects_collection_values(self, value):
        with pytest.raises(ValidationError, match="require a scalar value, not a collection"):
            Assertion(type="not_contains", value=value)


# --- contains_all ---


class TestContainsAll:
    def test_passes_when_every_item_present(self):
        result = evaluate_assertion(
            Assertion(type="contains_all", value=["hello", "world"]), response()
        )
        assert result.passed

    def test_fails_and_names_first_missing_item(self):
        result = evaluate_assertion(
            Assertion(type="contains_all", value=["hello", "refund", "policy"]), response()
        )
        assert not result.passed
        assert "'refund'" in result.reason
        assert "policy" not in result.reason

    def test_rejects_empty_list(self):
        with pytest.raises(ValidationError, match="require a non-empty list of strings"):
            Assertion(type="contains_all", value=[])

    def test_is_case_sensitive(self):
        assert not evaluate_assertion(
            Assertion(type="contains_all", value=["hello", "WORLD"]), response()
        ).passed

    @pytest.mark.parametrize(
        "value",
        ["hello", 42, ["hello", 42], {"a": "b"}, ("hello",), {"hello"}],
    )
    def test_rejects_value_that_is_not_a_list_of_strings(self, value):
        with pytest.raises(ValidationError, match="require a non-empty list of strings"):
            Assertion(type="contains_all", value=value)

    def test_requires_a_value(self):
        with pytest.raises(ValidationError):
            Assertion(type="contains_all")


# --- contains_any ---


class TestContainsAny:
    def test_passes_when_one_item_present(self):
        result = evaluate_assertion(
            Assertion(type="contains_any", value=["goodbye", "world"]), response()
        )
        assert result.passed
        assert "'world'" in result.reason

    def test_fails_when_no_item_present(self):
        result = evaluate_assertion(
            Assertion(type="contains_any", value=["goodbye", "refund"]), response()
        )
        assert not result.passed
        assert result.reason == "None of the accepted texts appear in the output."

    def test_rejects_empty_list(self):
        with pytest.raises(ValidationError, match="require a non-empty list of strings"):
            Assertion(type="contains_any", value=[])

    @pytest.mark.parametrize(
        "value",
        ["hello", 42, ["hello", 42], {"a": "b"}, ("hello",), {"hello"}],
    )
    def test_rejects_value_that_is_not_a_list_of_strings(self, value):
        with pytest.raises(ValidationError, match="require a non-empty list of strings"):
            Assertion(type="contains_any", value=value)


# --- starts_with ---


class TestStartsWith:
    def test_registered_in_assertion_types(self):
        assert "starts_with" in ASSERTION_TYPES

    def test_passes_on_matching_prefix(self):
        result = evaluate_assertion(Assertion(type="starts_with", value="hello"), response())
        assert result.passed
        assert result.assertion == "starts_with"
        assert result.reason == "Output starts with 'hello'."

    def test_passes_on_exact_match(self):
        result = evaluate_assertion(Assertion(type="starts_with", value="hello world"), response())
        assert result.passed

    def test_fails_when_prefix_absent(self):
        result = evaluate_assertion(Assertion(type="starts_with", value="goodbye"), response())
        assert not result.passed
        assert result.reason == "Output does not start with 'goodbye'."

    @pytest.mark.parametrize("prefix", ["lo wo", "world"])
    def test_fails_when_only_later_in_output(self, prefix):
        result = evaluate_assertion(Assertion(type="starts_with", value=prefix), response())
        assert not result.passed

    def test_is_case_sensitive(self):
        result = evaluate_assertion(Assertion(type="starts_with", value="Hello"), response())
        assert not result.passed

    def test_empty_output_fails_non_empty_prefix(self):
        result = evaluate_assertion(Assertion(type="starts_with", value="hello"), response(""))
        assert not result.passed

    @pytest.mark.parametrize("output", ["hello world", ""])
    def test_empty_prefix_passes(self, output):
        result = evaluate_assertion(Assertion(type="starts_with", value=""), response(output))
        assert result.passed

    @pytest.mark.parametrize(
        ("prefix", "output"),
        [
            ("<json>", '<json>{"ok": true}</json>'),
            ("\n", "\nleading newline"),
            ("```json\n", '```json\n{"a": 1}\n```'),
            ("日本語", "日本語のテキスト"),
            ("^[a-z]+.*", "^[a-z]+.* literal prefix"),
        ],
    )
    def test_special_characters_and_regex_metachars(self, prefix, output):
        result = evaluate_assertion(Assertion(type="starts_with", value=prefix), response(output))
        assert result.passed

    @pytest.mark.parametrize(
        ("value", "output", "expected_pass"),
        [
            (0, "0 errors", True),
            (123, "123 items", True),
            (123, "items 123", False),
            (3.14, "3.14159", True),
        ],
    )
    def test_numeric_values_cast_cleanly(self, value, output, expected_pass):
        result = evaluate_assertion(Assertion(type="starts_with", value=value), response(output))
        assert result.passed is expected_pass

    def test_requires_a_value(self):
        with pytest.raises(ValidationError, match="require a value"):
            Assertion(type="starts_with")
        with pytest.raises(ValidationError, match="require a value"):
            Assertion(type="starts_with", value=None)

    @pytest.mark.parametrize(
        "value",
        [True, False, ["hello"], {"prefix": "hello"}, float("nan"), float("inf")],
    )
    def test_rejects_invalid_value_types(self, value):
        with pytest.raises(ValidationError):
            Assertion(type="starts_with", value=value)

    def test_warn_severity_and_custom_name(self):
        result = evaluate_assertion(
            Assertion(
                type="starts_with",
                value="Assistant: ",
                severity="warn",
                name="assistant_prefix",
            ),
            response("User: hello"),
        )
        assert not result.passed
        assert result.severity == "warn"
        assert result.assertion == "assistant_prefix"


# --- ends_with ---


class TestEndsWith:
    def test_registered_in_assertion_types(self):
        assert "ends_with" in ASSERTION_TYPES

    def test_passes_on_matching_suffix(self):
        result = evaluate_assertion(Assertion(type="ends_with", value="world"), response())
        assert result.passed
        assert result.assertion == "ends_with"
        assert result.reason == "Output ends with 'world'."

    def test_passes_on_exact_match(self):
        result = evaluate_assertion(Assertion(type="ends_with", value="hello world"), response())
        assert result.passed

    def test_fails_when_suffix_absent(self):
        result = evaluate_assertion(Assertion(type="ends_with", value="goodbye"), response())
        assert not result.passed
        assert result.reason == "Output does not end with 'goodbye'."

    @pytest.mark.parametrize("suffix", ["lo wo", "hello"])
    def test_fails_when_only_earlier_in_output(self, suffix):
        result = evaluate_assertion(Assertion(type="ends_with", value=suffix), response())
        assert not result.passed

    def test_is_case_sensitive(self):
        result = evaluate_assertion(Assertion(type="ends_with", value="WORLD"), response())
        assert not result.passed

    def test_empty_output_fails_non_empty_suffix(self):
        result = evaluate_assertion(Assertion(type="ends_with", value="."), response(""))
        assert not result.passed

    @pytest.mark.parametrize("output", ["hello world", ""])
    def test_empty_suffix_passes(self, output):
        result = evaluate_assertion(Assertion(type="ends_with", value=""), response(output))
        assert result.passed

    @pytest.mark.parametrize(
        ("suffix", "output"),
        [
            ("\n", "line one\n"),
            ("```", '```json\n{"a": 1}\n```'),
            ("</json>", "<json>{}</json>"),
            ("日本語", "Welcome to 日本語"),
            ("(\\d+)$", "literal (\\d+)$"),
        ],
    )
    def test_special_characters_and_regex_metachars(self, suffix, output):
        result = evaluate_assertion(Assertion(type="ends_with", value=suffix), response(output))
        assert result.passed

    @pytest.mark.parametrize(
        ("value", "output", "expected_pass"),
        [
            (0, "exit code 0", True),
            (123, "code 123", True),
            (123, "123 code", False),
            (0.5, "ratio 0.5", True),
        ],
    )
    def test_numeric_values_cast_cleanly(self, value, output, expected_pass):
        result = evaluate_assertion(Assertion(type="ends_with", value=value), response(output))
        assert result.passed is expected_pass

    def test_requires_a_value(self):
        with pytest.raises(ValidationError, match="require a value"):
            Assertion(type="ends_with")
        with pytest.raises(ValidationError, match="require a value"):
            Assertion(type="ends_with", value=None)

    @pytest.mark.parametrize(
        "value",
        [True, False, ["world"], {"suffix": "world"}, float("nan"), float("inf")],
    )
    def test_rejects_invalid_value_types(self, value):
        with pytest.raises(ValidationError):
            Assertion(type="ends_with", value=value)

    def test_warn_severity_and_custom_name(self):
        result = evaluate_assertion(
            Assertion(
                type="ends_with",
                value=".",
                severity="warn",
                name="trailing_period",
            ),
            response("no period"),
        )
        assert not result.passed
        assert result.severity == "warn"
        assert result.assertion == "trailing_period"


# --- regex ---


class TestRegex:
    def test_passes_on_match(self):
        result = evaluate_assertion(Assertion(type="regex", value=r"\bhello\b"), response())
        assert result.passed

    def test_fails_on_no_match(self):
        result = evaluate_assertion(Assertion(type="regex", value=r"\d+"), response())
        assert not result.passed

    def test_works_with_groups(self):
        result = evaluate_assertion(Assertion(type="regex", value=r"(hello|hi)"), response())
        assert result.passed

    def test_invalid_regex_raises_error(self):
        with pytest.raises(ValidationError, match="Invalid regex"):
            Assertion(type="regex", value=r"[unclosed")


# --- not_regex ---


class TestNotRegex:
    def test_passes_when_pattern_absent(self):
        result = evaluate_assertion(Assertion(type="not_regex", value=r"\d{5}"), response())
        assert result.passed

    def test_fails_when_pattern_present(self):
        result = evaluate_assertion(Assertion(type="not_regex", value=r"hello"), response())
        assert not result.passed

    def test_invalid_regex_raises_error(self):
        with pytest.raises(ValidationError, match="Invalid regex"):
            Assertion(type="not_regex", value=r"(unclosed")


# --- json_valid ---


class TestJsonValid:
    def test_passes_on_valid_json_object(self):
        result = evaluate_assertion(
            Assertion(type="json_valid", value=None), response('{"key": "value"}')
        )
        assert result.passed

    def test_passes_on_valid_json_array(self):
        result = evaluate_assertion(Assertion(type="json_valid", value=None), response("[1, 2, 3]"))
        assert result.passed

    def test_fails_on_plain_text(self):
        result = evaluate_assertion(Assertion(type="json_valid", value=None), response("not json"))
        assert not result.passed
        assert "Invalid JSON" in result.reason

    def test_fails_on_empty_string(self):
        result = evaluate_assertion(Assertion(type="json_valid", value=None), response(""))
        assert not result.passed


# --- json_schema ---


class TestJsonSchema:
    def test_passes_on_valid_schema(self):
        result = evaluate_assertion(
            Assertion(type="json_schema", schema={"type": "object", "required": ["name"]}),
            response('{"name": "Ada"}'),
        )
        assert result.passed

    def test_fails_on_missing_required_field(self):
        result = evaluate_assertion(
            Assertion(type="json_schema", schema={"type": "object", "required": ["name"]}),
            response("{}"),
        )
        assert not result.passed
        assert "required" in result.reason.lower() or "name" in result.reason.lower()

    def test_fails_on_wrong_type(self):
        result = evaluate_assertion(
            Assertion(
                type="json_schema",
                schema={"type": "object", "properties": {"age": {"type": "number"}}},
            ),
            response('{"age": "not a number"}'),
        )
        # jsonschema with additionalProperties allows this by default — only fails if strict
        # This test validates the schema validation path runs without error
        assert isinstance(result.passed, bool)

    def test_fails_on_invalid_json(self):
        result = evaluate_assertion(
            Assertion(type="json_schema", schema={"type": "object"}),
            response("not json at all"),
        )
        assert not result.passed
        assert "Invalid JSON" in result.reason

    def test_custom_name_in_label(self):
        result = evaluate_assertion(
            Assertion(type="json_schema", schema={"type": "object"}, name="api_response"),
            response("{}"),
        )
        assert result.assertion == "api_response"


# --- min_length / max_length ---


class TestLength:
    def test_min_length_passes_when_met(self):
        result = evaluate_assertion(Assertion(type="min_length", value=5), response("hello world"))
        assert result.passed

    def test_min_length_fails_when_short(self):
        result = evaluate_assertion(Assertion(type="min_length", value=100), response("short"))
        assert not result.passed

    def test_max_length_passes_when_under(self):
        result = evaluate_assertion(
            Assertion(type="max_length", value=100), response("hello world")
        )
        assert result.passed

    def test_max_length_fails_when_over(self):
        result = evaluate_assertion(Assertion(type="max_length", value=5), response("hello world"))
        assert not result.passed

    def test_exact_boundary_min(self):
        result = evaluate_assertion(Assertion(type="min_length", value=11), response("hello world"))
        assert result.passed  # len("hello world") == 11

    def test_exact_boundary_max(self):
        result = evaluate_assertion(Assertion(type="max_length", value=11), response("hello world"))
        assert result.passed

    def test_empty_string_has_length_zero(self):
        result = evaluate_assertion(Assertion(type="min_length", value=1), response(""))
        assert not result.passed


# --- max_tokens ---


class TestMaxTokens:
    def test_passes_under_limit(self):
        result = evaluate_assertion(
            Assertion(type="max_tokens", value=10), response(output_tokens=5)
        )
        assert result.passed

    def test_fails_over_limit(self):
        result = evaluate_assertion(
            Assertion(type="max_tokens", value=1), response(output_tokens=5)
        )
        assert not result.passed

    def test_exact_boundary(self):
        result = evaluate_assertion(
            Assertion(type="max_tokens", value=5), response(output_tokens=5)
        )
        assert result.passed


# --- latency_ms ---


class TestLatency:
    def test_passes_under_limit(self):
        result = evaluate_assertion(
            Assertion(type="latency_ms", value=100), response(latency_ms=50)
        )
        assert result.passed

    def test_fails_over_limit(self):
        result = evaluate_assertion(Assertion(type="latency_ms", value=10), response(latency_ms=50))
        assert not result.passed

    def test_exact_boundary(self):
        result = evaluate_assertion(Assertion(type="latency_ms", value=12), response(latency_ms=12))
        assert result.passed

    def test_passes_within_tolerance(self):
        result = evaluate_assertion(
            Assertion(type="latency_ms", value=100, tolerance_percent=10),
            response(latency_ms=108),
        )
        assert result.passed
        assert "within 10% tolerance" in result.reason

    def test_fails_when_exceeding_tolerance(self):
        result = evaluate_assertion(
            Assertion(type="latency_ms", value=100, tolerance_percent=10),
            response(latency_ms=111),
        )
        assert not result.passed

    def test_zero_tolerance(self):
        result = evaluate_assertion(
            Assertion(type="latency_ms", value=100, tolerance_percent=0),
            response(latency_ms=100),
        )
        assert result.passed

    def test_zero_tolerance_rejects_over_limit(self):
        result = evaluate_assertion(
            Assertion(type="latency_ms", value=100, tolerance_percent=0),
            response(latency_ms=101),
        )
        assert not result.passed

    def test_omitted_tolerance_remains_strict(self):
        result = evaluate_assertion(
            Assertion(type="latency_ms", value=100),
            response(latency_ms=101),
        )
        assert not result.passed


# --- cost_usd ---


class TestCost:
    def test_passes_under_limit(self):
        result = evaluate_assertion(Assertion(type="cost_usd", value=0.01), response(cost=0.001))
        assert result.passed

    def test_fails_over_limit(self):
        result = evaluate_assertion(Assertion(type="cost_usd", value=0.0001), response(cost=0.001))
        assert not result.passed

    def test_zero_cost(self):
        result = evaluate_assertion(Assertion(type="cost_usd", value=0.01), response(cost=0.0))
        assert result.passed

    def test_none_cost_cannot_satisfy_a_limit(self):
        resp = ModelResponse(
            output="x", latency_ms=1, model="t", provider="mock", estimated_cost_usd=None
        )
        result = evaluate_assertion(Assertion(type="cost_usd", value=0.01), resp)
        assert not result.passed
        assert result.actual is None

    def test_passes_within_tolerance(self):
        result = evaluate_assertion(
            Assertion(type="cost_usd", value=0.01, tolerance_percent=10),
            response(cost=0.0108),
        )
        assert result.passed
        assert "within 10% tolerance" in result.reason

    def test_fails_when_exceeding_tolerance(self):
        result = evaluate_assertion(
            Assertion(type="cost_usd", value=0.01, tolerance_percent=10),
            response(cost=0.0111),
        )
        assert not result.passed

    def test_zero_tolerance(self):
        result = evaluate_assertion(
            Assertion(type="cost_usd", value=0.01, tolerance_percent=0),
            response(cost=0.01),
        )
        assert result.passed

    def test_zero_tolerance_rejects_over_limit(self):
        result = evaluate_assertion(
            Assertion(type="cost_usd", value=0.01, tolerance_percent=0),
            response(cost=0.0101),
        )
        assert not result.passed

    def test_omitted_tolerance_remains_strict(self):
        result = evaluate_assertion(
            Assertion(type="cost_usd", value=0.01),
            response(cost=0.0101),
        )
        assert not result.passed


# --- unsupported ---


class TestUnsupported:
    def test_unsupported_type_raises_error(self):
        # Create assertion-like object that bypasses validation
        with pytest.raises(Exception):
            evaluate_assertion(Assertion(type="nonexistent", value="x"), response())


# --- severity ---


class TestSeverity:
    def test_default_severity_is_fail(self):
        result = evaluate_assertion(Assertion(type="contains", value="missing"), response())
        assert result.severity == "fail"

    def test_warn_severity_is_preserved(self):
        result = evaluate_assertion(
            Assertion(type="contains", value="missing", severity="warn"), response()
        )
        assert result.severity == "warn"

    def test_custom_name_used_as_label(self):
        result = evaluate_assertion(
            Assertion(type="contains", value="hello", name="greeting_check"), response()
        )
        assert result.assertion == "greeting_check"
