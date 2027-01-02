"""Offline coverage for structured tool-calling contracts (#72)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from promptdrift.engine.baseline import write_baseline
from promptdrift.engine.monitor import monitor_suite
from promptdrift.engine.runner import run_suite
from promptdrift.errors import ProviderResponseError
from promptdrift.evaluators import evaluate_assertion
from promptdrift.models import Config, ProviderConfig, RegressionReport, TestRun, ToolCall
from promptdrift.models import TestCase as DriftTestCase
from promptdrift.models.result import ModelResponse
from promptdrift.models.test import Assertion
from promptdrift.providers.anthropic import AnthropicProvider
from promptdrift.providers.base import normalize_tool_arguments
from promptdrift.providers.mock import MockProvider
from promptdrift.providers.openai import OpenAIProvider
from promptdrift.storage.history import history_path, load_monitor_history, save_monitor_report
from promptdrift.storage.snapshots import snapshot_directory, snapshot_from_report
from promptdrift.storage.sqlite import record_report

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "tools"
ORDER_SCHEMA = {
    "type": "object",
    "required": ["order_id"],
    "properties": {"order_id": {"type": "string"}},
}


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def response(text: str = "", tool_calls: list[ToolCall] | None = None) -> ModelResponse:
    return ModelResponse(
        output=text,
        latency_ms=1,
        model="test",
        provider="mock",
        tool_calls=tool_calls or [],
    )


def call_openai(monkeypatch, payload: dict) -> ModelResponse:
    def fake_post(url, **kwargs):
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setenv("TEST_TOOL_KEY", "test-key")
    monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_post)
    provider = OpenAIProvider(
        ProviderConfig(type="openai", model="gpt-test-tools", api_key_env="TEST_TOOL_KEY")
    )
    return provider.complete("test", temperature=0, max_output_tokens=10)


def openai_response(monkeypatch, fixture: str) -> ModelResponse:
    return call_openai(monkeypatch, load_fixture(fixture))


def call_anthropic(monkeypatch, payload: dict) -> ModelResponse:
    def fake_post(url, **kwargs):
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "test-key")
    monkeypatch.setattr("promptdrift.providers.anthropic.httpx.post", fake_post)
    provider = AnthropicProvider(
        ProviderConfig(
            type="anthropic", model="claude-test-tools", api_key_env="TEST_ANTHROPIC_KEY"
        )
    )
    return provider.complete("test", temperature=0, max_output_tokens=10)


class TestOpenAIProviderToolCalls:
    def test_extracts_single_call_without_text(self, monkeypatch):
        result = openai_response(monkeypatch, "openai_single_call.json")
        assert result.output == ""
        assert result.tool_calls == [
            ToolCall(id="call_single_1", name="lookup_order", arguments={"order_id": "ORDER-1001"})
        ]

    def test_extracts_multiple_calls_and_preserves_malformed_arguments(self, monkeypatch):
        result = openai_response(monkeypatch, "openai_multiple_calls.json")
        assert result.output == "Checking that order now."
        assert [call.name for call in result.tool_calls] == ["lookup_order", "search"]
        assert result.tool_calls[0].arguments == {"order_id": "ORDER-1002"}
        assert result.tool_calls[1].arguments == "{malformed"

    def test_keeps_text_only_responses_unchanged(self, monkeypatch):
        result = openai_response(monkeypatch, "openai_zero_calls.json")
        assert result.tool_calls == []
        assert result.output == "I can answer without calling a tool."

    def test_parses_custom_tool_calls(self, monkeypatch):
        result = call_openai(
            monkeypatch,
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_custom",
                                    "type": "custom",
                                    "custom": {"name": "run_code", "input": "print(1)"},
                                }
                            ],
                        }
                    }
                ],
                "usage": {},
            },
        )
        assert result.output == ""
        assert result.tool_calls == [
            ToolCall(id="call_custom", name="run_code", arguments="print(1)")
        ]

    def test_parses_legacy_function_call(self, monkeypatch):
        result = call_openai(
            monkeypatch,
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "function_call": {
                                "name": "lookup_order",
                                "arguments": '{"order_id":"ORDER-1006"}',
                            },
                        }
                    }
                ],
                "usage": {},
            },
        )
        assert result.tool_calls == [
            ToolCall(id="", name="lookup_order", arguments={"order_id": "ORDER-1006"})
        ]

    @pytest.mark.parametrize(
        "tool_calls",
        [
            [{"id": "call_1", "type": "function", "function": {"arguments": "{}"}}],
            ["not-a-dict"],
            {"unexpected": "shape"},
        ],
    )
    def test_unparseable_tool_calls_raise_instead_of_disappearing(self, monkeypatch, tool_calls):
        payload = {"choices": [{"message": {"content": "text", "tool_calls": tool_calls}}]}
        with pytest.raises(ProviderResponseError):
            call_openai(monkeypatch, payload)

    def test_custom_and_legacy_calls_fail_no_tool_called(self, monkeypatch):
        payloads = [
            {
                "choices": [
                    {
                        "message": {
                            "content": "text",
                            "tool_calls": [
                                {
                                    "id": "call_custom",
                                    "type": "custom",
                                    "custom": {"name": "run_code", "input": "print(1)"},
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": "text",
                            "function_call": {"name": "lookup_order", "arguments": "{}"},
                        }
                    }
                ]
            },
        ]
        for payload in payloads:
            result = call_openai(monkeypatch, payload)
            assert not evaluate_assertion(Assertion(type="no_tool_called"), result).passed

    def test_async_extracts_tool_calls(self, monkeypatch):
        payload = load_fixture("openai_single_call.json")

        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=payload)

        transport = httpx.MockTransport(handler)
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        provider = OpenAIProvider(ProviderConfig(type="openai", model="gpt-test-tools"))

        async def _run():
            with patch("httpx.AsyncClient", return_value=httpx.AsyncClient(transport=transport)):
                result = await provider.acomplete("test", temperature=0, max_output_tokens=10)
                assert result.tool_calls[0].name == "lookup_order"
                assert result.tool_calls[0].arguments == {"order_id": "ORDER-1001"}

        asyncio.run(_run())


class TestAnthropicProviderToolCalls:
    def test_extracts_tool_use_blocks_with_text(self, monkeypatch):
        payload = load_fixture("anthropic_tool_use.json")
        result = call_anthropic(monkeypatch, payload)
        assert result.output == "Looking up your order."
        assert result.tool_calls == [
            ToolCall(id="toolu_1", name="lookup_order", arguments={"order_id": "ORDER-1003"})
        ]

    def test_extracts_tool_use_blocks_without_text(self, monkeypatch):
        result = call_anthropic(
            monkeypatch,
            {
                "model": "claude-test-tools",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_2",
                        "name": "lookup_order",
                        "input": {"order_id": "ORDER-1005"},
                    }
                ],
                "usage": {},
            },
        )
        assert result.output == ""
        assert result.tool_calls[0].name == "lookup_order"

    def test_parses_server_tool_use_blocks(self, monkeypatch):
        result = call_anthropic(
            monkeypatch,
            {
                "content": [
                    {
                        "type": "server_tool_use",
                        "id": "srv_1",
                        "name": "web_search",
                        "input": {"query": "order status"},
                    }
                ],
                "usage": {},
            },
        )
        assert result.tool_calls == [
            ToolCall(id="srv_1", name="web_search", arguments={"query": "order status"})
        ]

    def test_nameless_tool_use_raises_instead_of_disappearing(self, monkeypatch):
        with pytest.raises(ProviderResponseError):
            call_anthropic(
                monkeypatch,
                {
                    "content": [{"type": "tool_use", "id": "toolu_3", "name": "", "input": {}}],
                    "usage": {},
                },
            )


class TestMockProviderToolCalls:
    def test_scripted_fixture_returns_output_and_calls(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        result = provider.complete(
            json.dumps(load_fixture("mock_tool_calls.json")),
            temperature=0,
            max_output_tokens=500,
        )
        assert result.output == "Checking that order now."
        assert result.tool_calls == [
            ToolCall(id="call_mock_1", name="lookup_order", arguments={"order_id": "ORDER-1004"})
        ]

    def test_plain_prompt_still_echoes(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        result = provider.complete("  hello   world  ", temperature=0, max_output_tokens=500)
        assert result.output == "hello world"
        assert result.tool_calls == []

    def test_json_decoding_limit_falls_back_to_echo(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        prompt = "9" * 4301
        result = provider.complete(prompt, temperature=0, max_output_tokens=5000)
        assert result.output == prompt
        assert result.tool_calls == []

    def test_deeply_nested_json_falls_back_to_echo(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        prompt = "[" * 5000 + "]" * 5000
        result = provider.complete(prompt, temperature=0, max_output_tokens=10)
        assert result.output == prompt[:40]
        assert result.tool_calls == []

    def test_scripted_fixture_rejects_nameless_tool_call(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        prompt = json.dumps({"tool_calls": [{"id": "1", "arguments": {}}]})
        with pytest.raises(ProviderResponseError):
            provider.complete(prompt, temperature=0, max_output_tokens=500)

    def test_scripted_fixture_rejects_malformed_tool_call(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        prompt = json.dumps({"tool_calls": ["not-a-dict"]})
        with pytest.raises(ProviderResponseError):
            provider.complete(prompt, temperature=0, max_output_tokens=500)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"order_id": "A-1"}, {"order_id": "A-1"}),
        ('{"order_id":"A-1"}', {"order_id": "A-1"}),
        ("{malformed", "{malformed"),
        ('{"value":NaN}', '{"value":NaN}'),
        ('{"value":Infinity}', '{"value":Infinity}'),
        ("[1,2]", "[1,2]"),
        ("42", "42"),
        ("null", "null"),
        (None, "null"),
        (["item"], '["item"]'),
        (42, "42"),
        (True, "true"),
    ],
)
def test_normalize_tool_arguments_preserves_non_object_payloads(arguments, expected):
    assert normalize_tool_arguments(arguments) == expected


def test_normalize_tool_arguments_preserves_decoder_recursion_payload():
    arguments = "[" * 5000 + "]" * 5000
    assert normalize_tool_arguments(arguments) == arguments


class TestToolAssertionEvaluators:
    def test_tool_called_matches_any_call(self):
        result = evaluate_assertion(
            Assertion(type="tool_called", name="lookup_order"),
            response(
                tool_calls=[
                    ToolCall(id="1", name="search", arguments={}),
                    ToolCall(id="2", name="lookup_order", arguments={"order_id": "A-1"}),
                ]
            ),
        )
        assert result.passed
        assert result.actual == ["search", "lookup_order"]

    def test_tool_called_fails_for_wrong_name(self):
        result = evaluate_assertion(
            Assertion(type="tool_called", name="lookup_order"),
            response(tool_calls=[ToolCall(id="1", name="cancel_order", arguments={})]),
        )
        assert not result.passed
        assert "was not called" in result.reason

    def test_tool_arguments_schema_accepts_valid_nested_arguments(self):
        result = evaluate_assertion(
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={
                    "type": "object",
                    "required": ["order_id", "filters"],
                    "properties": {
                        "order_id": {"type": "string"},
                        "filters": {
                            "type": "object",
                            "required": ["statuses"],
                            "properties": {
                                "statuses": {"type": "array", "items": {"type": "string"}}
                            },
                        },
                    },
                },
            ),
            response(
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="lookup_order",
                        arguments={"order_id": "A-1", "filters": {"statuses": ["open"]}},
                    )
                ]
            ),
        )
        assert result.passed
        assert result.actual == {"tool": "lookup_order", "call_count": 1}

    @pytest.mark.parametrize(
        "arguments",
        [{}, {"order_id": 42}, '{"order_id":"PRIVATE_TOOL_ARGUMENT"', "PRIVATE_TOOL_ARGUMENT"],
    )
    def test_tool_arguments_schema_fails_without_leaking_values(self, arguments):
        result = evaluate_assertion(
            Assertion(type="tool_arguments_schema", name="lookup_order", schema=ORDER_SCHEMA),
            response(tool_calls=[ToolCall(id="1", name="lookup_order", arguments=arguments)]),
        )
        assert not result.passed
        assert "PRIVATE_TOOL_ARGUMENT" not in result.model_dump_json()

    def test_schema_failure_does_not_leak_argument_keys(self):
        result = evaluate_assertion(
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={"type": "object", "additionalProperties": {"type": "integer"}},
            ),
            response(
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="lookup_order",
                        arguments={"alice@secret.com": "not-an-integer"},
                    )
                ]
            ),
        )
        assert not result.passed
        serialized = result.model_dump_json()
        assert "alice@secret.com" not in serialized
        assert "alice" not in result.reason
        # The path must come from the schema, not the argument payload.
        assert "additionalProperties" in result.reason

    def test_tool_arguments_schema_fails_when_tool_was_not_called(self):
        result = evaluate_assertion(
            Assertion(type="tool_arguments_schema", name="lookup_order", schema=ORDER_SCHEMA),
            response(),
        )
        assert not result.passed
        assert "was not called" in result.reason

    @pytest.mark.parametrize("arguments", ["[1]", "42", "true", "null"])
    def test_object_schema_rejects_non_object_argument_strings(self, arguments):
        result = evaluate_assertion(
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={"type": "object"},
            ),
            response(tool_calls=[ToolCall(id="1", name="lookup_order", arguments=arguments)]),
        )
        assert not result.passed

    @pytest.mark.parametrize("arguments", ["[]", "null", "42", '"text"'])
    def test_non_object_arguments_fail_even_with_permissive_schema(self, arguments):
        result = evaluate_assertion(
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={"required": ["order_id"]},
            ),
            response(tool_calls=[ToolCall(id="1", name="lookup_order", arguments=arguments)]),
        )
        assert not result.passed
        assert "must be a JSON object" in result.reason

    def test_non_standard_json_constants_are_rejected(self):
        result = evaluate_assertion(
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={
                    "type": "object",
                    "properties": {"value": {"type": "number", "minimum": 0, "maximum": 100}},
                },
            ),
            response(tool_calls=[ToolCall(id="1", name="lookup_order", arguments='{"value":NaN}')]),
        )
        assert not result.passed
        assert "not valid JSON" in result.reason

    def test_native_non_finite_arguments_are_rejected(self):
        result = evaluate_assertion(
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={"type": "object", "properties": {"value": {"type": "number"}}},
            ),
            response(
                tool_calls=[
                    ToolCall(id="1", name="lookup_order", arguments={"value": float("nan")})
                ]
            ),
        )
        assert not result.passed
        assert "non-finite" in result.reason

    def test_deeply_nested_non_finite_arguments_do_not_exhaust_recursion(self):
        nested: dict = {}
        current = nested
        for _ in range(1500):
            child: dict = {}
            current["child"] = child
            current = child
        current["value"] = float("nan")

        result = evaluate_assertion(
            Assertion(type="tool_arguments_schema", name="lookup_order", schema={}),
            response(tool_calls=[ToolCall(id="1", name="lookup_order", arguments=nested)]),
        )
        assert not result.passed
        assert "non-finite" in result.reason

    def test_argument_json_decoder_recursion_fails_safely(self, monkeypatch):
        def raise_recursion(_value: str):
            raise RecursionError("decoder limit")

        monkeypatch.setattr(
            "promptdrift.evaluators.deterministic._strict_json_loads", raise_recursion
        )
        result = evaluate_assertion(
            Assertion(type="tool_arguments_schema", name="lookup_order", schema={"type": "object"}),
            response(
                tool_calls=[ToolCall(id="1", name="lookup_order", arguments='{"order_id":"A-1"}')]
            ),
        )
        assert not result.passed
        assert "not valid JSON" in result.reason

    def test_no_tool_called_passes_and_fails(self):
        assertion = Assertion(type="no_tool_called")
        assert evaluate_assertion(assertion, response()).passed
        result = evaluate_assertion(
            assertion,
            response(tool_calls=[ToolCall(id="1", name="lookup_order", arguments={})]),
        )
        assert not result.passed
        assert "Unexpected tool calls" in result.reason

    def test_tool_assertions_have_distinct_labels(self):
        called = Assertion(type="tool_called", name="lookup_order")
        schema = Assertion(type="tool_arguments_schema", name="lookup_order", schema=ORDER_SCHEMA)
        assert called.label == "tool_called:lookup_order"
        assert schema.label == "tool_arguments_schema:lookup_order"


class TestToolAssertionValidation:
    def test_tool_called_requires_a_name(self):
        with pytest.raises(ValidationError, match="require a tool name"):
            Assertion(type="tool_called")

    def test_tool_called_rejects_unused_fields(self):
        with pytest.raises(ValidationError, match="only accept a name"):
            Assertion(type="tool_called", name="lookup_order", value="unused")

    def test_tool_arguments_schema_requires_name_and_schema(self):
        with pytest.raises(ValidationError, match="require a tool name"):
            Assertion(type="tool_arguments_schema", schema=ORDER_SCHEMA)
        with pytest.raises(ValidationError, match="require a schema"):
            Assertion(type="tool_arguments_schema", name="lookup_order")

    def test_tool_arguments_schema_rejects_invalid_schema(self):
        with pytest.raises(ValidationError, match="Invalid JSON schema"):
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={"type": "not-a-real-type"},
            )

    def test_tool_arguments_schema_rejects_remote_references(self):
        with pytest.raises(ValidationError, match="local fragments"):
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={"$ref": "https://example.test/schema.json"},
            )

    def test_literal_ref_data_in_schema_is_not_treated_as_reference(self):
        assertion = Assertion(
            type="tool_arguments_schema",
            name="lookup_order",
            schema={"type": "object", "const": {"$ref": "https://example.test/document"}},
        )
        result = evaluate_assertion(
            assertion,
            response(
                tool_calls=[
                    ToolCall(
                        id="1",
                        name="lookup_order",
                        arguments={"$ref": "https://example.test/document"},
                    )
                ]
            ),
        )
        assert result.passed

    def test_local_reference_targets_are_checked_for_remote_references(self):
        with pytest.raises(ValidationError, match="local fragments"):
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={
                    "type": "object",
                    "properties": {"x": {"$ref": "#/examples/0"}},
                    "examples": [{"$ref": "https://example.test/remote"}],
                },
            )

    def test_local_reference_cycles_do_not_recurse_forever(self):
        Assertion(
            type="tool_arguments_schema",
            name="lookup_order",
            schema={"$defs": {"node": {"$ref": "#/$defs/node"}}},
        )

    def test_draft3_extends_is_checked_for_remote_references(self):
        with pytest.raises(ValidationError, match="local fragments"):
            Assertion(
                type="tool_arguments_schema",
                name="lookup_order",
                schema={
                    "$schema": "http://json-schema.org/draft-03/schema#",
                    "extends": {"$ref": "https://example.test/remote"},
                },
            )

    def test_no_tool_called_rejects_configuration(self):
        with pytest.raises(ValidationError, match="do not accept"):
            Assertion(type="no_tool_called", name="lookup_order")


def test_tool_contracts_end_to_end_without_argument_persistence():
    fixture = load_fixture("mock_tool_calls.json")
    config = Config(
        provider={"type": "mock", "model": "local-echo"},
        tests=[
            DriftTestCase(
                id="tool-case",
                prompt_text=json.dumps(fixture),
                assertions=[
                    Assertion(type="tool_called", name="lookup_order"),
                    Assertion(
                        type="tool_arguments_schema",
                        name="lookup_order",
                        schema=ORDER_SCHEMA,
                    ),
                ],
            )
        ],
    )

    report = run_suite(config, Path("promptdrift.yaml"))
    run = report.tests[0]
    assert run.status == "PASS"
    assert run.output == "Checking that order now."
    assert "tool_calls" not in run.model_dump()
    evaluations = json.dumps([item.model_dump() for item in run.evaluations])
    assert "ORDER-1004" not in evaluations

    snapshot = snapshot_from_report(report, config, ["tool-case"], source="check")
    assert "ORDER-1004" not in snapshot.model_dump_json()


def test_sqlite_history_does_not_persist_tool_argument_values(tmp_path):
    secret = "PRIVATE_TOOL_ARGUMENT"
    assertion = Assertion(
        type="tool_arguments_schema",
        name="lookup_order",
        schema={**ORDER_SCHEMA, "additionalProperties": False},
    )
    failed = response(
        "ok",
        tool_calls=[
            ToolCall(
                id="1",
                name="lookup_order",
                arguments={"order_id": 42, "alice@secret.com": secret},
            )
        ],
    )
    evaluation = evaluate_assertion(assertion, failed)
    assert not evaluation.passed
    report = RegressionReport(
        provider="mock",
        model="echo",
        tests=[
            TestRun(
                test_id="tool-case",
                provider="mock",
                model="echo",
                input="prompt without tool arguments",
                output="ok",
                latency_ms=1,
                evaluations=[evaluation],
            )
        ],
    )

    for store_raw_output in (False, True):
        db_path = tmp_path / f"runs-{store_raw_output}.sqlite3"
        record_report(report, db_path, store_raw_output=store_raw_output)
        with sqlite3.connect(db_path) as db:
            stored = db.execute("SELECT report_json FROM runs").fetchone()[0]
        assert secret not in stored
        assert "alice@secret.com" not in stored


def test_monitor_artifacts_do_not_persist_tool_argument_values(tmp_path, monkeypatch):
    secret = "PRIVATE_TOOL_ARGUMENT"
    fixture = {
        "output": "ok",
        "tool_calls": [{"id": "1", "name": "lookup_order", "arguments": {"order_id": "ORDER-1"}}],
    }
    config = Config(
        provider={"type": "mock", "model": "echo"},
        tests=[
            DriftTestCase(
                id="tool-case",
                prompt_text=json.dumps(fixture),
                assertions=[
                    Assertion(
                        type="tool_arguments_schema",
                        name="lookup_order",
                        schema=ORDER_SCHEMA,
                    )
                ],
            )
        ],
    )
    path = tmp_path / "promptdrift.yaml"
    path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    write_baseline(tmp_path / config.baseline.path, run_suite(config, path))

    def fake_complete(self, prompt, *, temperature, max_output_tokens):
        return ModelResponse(
            output="ok",
            latency_ms=1,
            model="echo",
            provider="mock",
            tool_calls=[
                ToolCall(
                    id="1",
                    name="lookup_order",
                    arguments={"order_id": 42, "alice@secret.com": secret},
                )
            ],
        )

    monkeypatch.setattr(MockProvider, "complete", fake_complete)

    report = monitor_suite(config, path, samples=2)
    report_json = report.model_dump_json()
    assert secret not in report_json
    assert "alice@secret.com" not in report_json

    snapshots = sorted(snapshot_directory(path).glob("*.json"))
    assert snapshots
    snapshot_json = snapshots[-1].read_text(encoding="utf-8")
    assert secret not in snapshot_json
    assert "alice@secret.com" not in snapshot_json

    save_monitor_report(report, history_path(path))
    history_json = json.dumps(load_monitor_history(history_path(path)))
    assert secret not in history_json
    assert "alice@secret.com" not in history_json
