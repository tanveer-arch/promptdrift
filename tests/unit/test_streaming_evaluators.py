"""Unit tests for max_ttft_ms deterministic assertion evaluations."""

import pytest
from pydantic import ValidationError

from promptdrift.evaluators.deterministic import evaluate_assertion
from promptdrift.models.result import ModelResponse
from promptdrift.models.test import Assertion


def test_max_ttft_ms_passes_when_under_limit():
    assertion = Assertion(type="max_ttft_ms", value=200.0)
    response = ModelResponse(
        output="test output",
        latency_ms=300.0,
        ttft_ms=150.0,
        model="mock",
        provider="mock",
    )
    result = evaluate_assertion(assertion, response)
    assert result.passed is True
    assert result.actual == 150.0
    assert result.expected == 200.0
    assert "TTFT limit met" in result.reason


def test_max_ttft_ms_fails_when_exceeding_limit():
    assertion = Assertion(type="max_ttft_ms", value=100.0)
    response = ModelResponse(
        output="test output",
        latency_ms=400.0,
        ttft_ms=250.0,
        model="mock",
        provider="mock",
    )
    result = evaluate_assertion(assertion, response)
    assert result.passed is False
    assert result.actual == 250.0
    assert result.expected == 100.0
    assert "TTFT limit exceeded" in result.reason


def test_max_ttft_ms_passes_within_tolerance():
    assertion = Assertion(type="max_ttft_ms", value=100.0, tolerance_percent=20.0)
    response = ModelResponse(
        output="test output",
        latency_ms=200.0,
        ttft_ms=115.0,
        model="mock",
        provider="mock",
    )
    result = evaluate_assertion(assertion, response)
    assert result.passed is True
    assert "within 20% tolerance of 100ms" in result.reason


def test_max_ttft_ms_passes_on_exact_float_tolerance_boundary():
    assertion = Assertion(type="max_ttft_ms", value=100.0, tolerance_percent=15.0)
    response = ModelResponse(
        output="boundary test",
        latency_ms=200.0,
        ttft_ms=115.0,
        model="mock",
        provider="mock",
    )
    result = evaluate_assertion(assertion, response)
    assert result.passed is True


def test_max_ttft_ms_fails_when_ttft_unavailable():
    assertion = Assertion(type="max_ttft_ms", value=100.0)
    response = ModelResponse(
        output="non-streaming response",
        latency_ms=200.0,
        ttft_ms=None,
        model="mock",
        provider="mock",
    )
    result = evaluate_assertion(assertion, response)
    assert result.passed is False
    assert result.actual is None
    assert "unavailable" in result.reason


def test_max_ttft_ms_rejects_negative_value():
    with pytest.raises(ValidationError):
        Assertion(type="max_ttft_ms", value=-50.0)


def test_max_ttft_ms_rejects_non_numeric_value():
    with pytest.raises(ValidationError):
        Assertion(type="max_ttft_ms", value="fast")
