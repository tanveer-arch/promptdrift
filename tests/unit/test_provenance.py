"""Request-envelope provenance: deterministic, credential-safe, component-attributed."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from promptdrift.engine.baseline import load_baseline, write_baseline
from promptdrift.engine.monitor import monitor_suite
from promptdrift.engine.provenance import envelope_hashes, fingerprint, strip_credentials
from promptdrift.engine.runner import run_suite
from promptdrift.models import Config
from promptdrift.models.test import RequestEnvelope


def envelope(**overrides):
    data = {
        "version": 1,
        "system": "You are a support agent.",
        "tools": [
            {
                "name": "lookup_order",
                "description": "Find an order by id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "max_tokens": {"type": "integer"},
                    },
                    "required": ["order_id"],
                },
            }
        ],
        "retrieval_context": {"policy": {"refund_days": 30, "region": "EU"}, "faq": ["a", "b"]},
        "uncaptured": [],
    }
    data.update(overrides)
    return RequestEnvelope.model_validate(data)


def configured(tmp_path, request_envelope=None):
    test = {
        "id": "policy",
        "prompt": "policy.txt",
        "variables": {"days": 30},
        "assertions": [{"type": "contains", "value": "30 days"}],
    }
    if request_envelope is not None:
        test["request_envelope"] = request_envelope
    config = Config.model_validate({"provider": {"type": "mock", "model": "echo"}, "tests": [test]})
    (tmp_path / "policy.txt").write_text("Refunds: {{ days }} days", encoding="utf-8")
    path = tmp_path / "promptdrift.yaml"
    path.write_text(json.dumps(config.model_dump(mode="json")), encoding="utf-8")
    return config, path


def test_hashes_ignore_key_order_including_nested():
    first = envelope()
    second = RequestEnvelope.model_validate(
        {
            "retrieval_context": {"faq": ["a", "b"], "policy": {"region": "EU", "refund_days": 30}},
            "tools": [
                {
                    "parameters": {
                        "required": ["order_id"],
                        "properties": {
                            "max_tokens": {"type": "integer"},
                            "order_id": {"type": "string"},
                        },
                        "type": "object",
                    },
                    "description": "Find an order by id.",
                    "name": "lookup_order",
                }
            ],
            "system": "You are a support agent.",
        }
    )
    assert envelope_hashes(first) == envelope_hashes(second)


@pytest.mark.parametrize(
    ("component", "value"),
    [
        ("system", "You are a billing agent."),
        ("tools", [{"name": "lookup_order", "description": "Find an order."}]),
        ("retrieval_context", {"policy": {"refund_days": 14, "region": "EU"}, "faq": ["a", "b"]}),
        ("uncaptured", ["vector_db_partition"]),
    ],
)
def test_each_component_changes_only_its_own_hash(component, value):
    before = envelope_hashes(envelope())
    after = envelope_hashes(envelope(**{component: value}))
    assert {name for name in before if before[name] != after[name]} == {component}


def test_credentials_do_not_affect_hashes():
    def with_secrets(key, bearer):
        return envelope(
            tools=[
                {
                    "name": "lookup_order",
                    "parameters": {"api_key": key, "headers": {"Authorization": bearer}},
                }
            ],
            retrieval_context={"X-API-Key": key, "notes": f"use {key} here", "source": "kb"},
        )

    first = with_secrets("sk-" + "a" * 32, "Bearer " + "b" * 32)
    second = with_secrets("sk-" + "c" * 32, "Bearer " + "d" * 32)
    assert envelope_hashes(first) == envelope_hashes(second)
    stripped = json.dumps(strip_credentials(first.model_dump(mode="json")))
    assert "a" * 32 not in stripped and "b" * 32 not in stripped
    assert "api_key" not in stripped and "Authorization" not in stripped


@pytest.mark.parametrize(
    "key", ["password", "privateKey", "refresh_token", "session-token", "cookie", "Set-Cookie"]
)
def test_sensitive_keys_are_removed_case_and_separator_insensitively(key):
    assert strip_credentials({key: "value", "kept": 1}) == {"kept": 1}


def test_schema_property_named_like_a_credential_still_counts():
    def password_tool(kind):
        return envelope(
            tools=[{"name": "login", "parameters": {"properties": {"password": {"type": kind}}}}]
        )

    assert envelope_hashes(password_tool("string")) != envelope_hashes(password_tool("integer"))
    assert strip_credentials({"max_tokens": 5}) == {"max_tokens": 5}


@pytest.mark.parametrize("text", ["risk-assessment", "task-scheduler.v2"])
def test_ordinary_text_is_never_redacted(text):
    assert strip_credentials(text) == text


def test_editing_a_risk_description_changes_the_tools_hash():
    def described(text):
        return envelope(tools=[{"name": "triage", "description": text}])

    before = envelope_hashes(described("Run the risk-assessment workflow."))
    after = envelope_hashes(described("Run the risk-evaluation workflow."))
    assert before["tools"] != after["tools"]


TOOLS = [
    {"name": "lookup_order", "description": "Find an order.", "parameters": {"type": "object"}},
    {"name": "refund_order", "description": "Refund an order.", "parameters": {"type": "object"}},
]


def test_tool_declaration_order_does_not_change_tools_hash():
    declared = envelope(tools=TOOLS)
    reordered = envelope(tools=list(reversed(TOOLS)))
    assert envelope_hashes(declared) == envelope_hashes(reordered)
    # Sorting happens only while hashing; the model keeps the declared order.
    assert [tool.name for tool in reordered.tools] == ["refund_order", "lookup_order"]


@pytest.mark.parametrize(
    "change",
    [
        {"name": "cancel_order"},
        {"description": "Find an order by id."},
        {"parameters": {"type": "object", "required": ["order_id"]}},
    ],
)
def test_changing_a_tool_changes_tools_hash(change):
    changed = [{**TOOLS[0], **change}, TOOLS[1]]
    assert (
        envelope_hashes(envelope(tools=TOOLS))["tools"]
        != (envelope_hashes(envelope(tools=changed))["tools"])
    )


def test_lists_inside_tool_parameters_keep_declared_order():
    def tool(required):
        return envelope(tools=[{"name": "t", "parameters": {"required": required}}])

    assert envelope_hashes(tool(["a", "b"]))["tools"] != envelope_hashes(tool(["b", "a"]))["tools"]


def test_duplicate_tool_names_are_rejected():
    with pytest.raises(ValidationError, match="unique"):
        envelope(tools=[{"name": "a"}, {"name": "a"}])


def test_case_without_envelope_keeps_previous_provenance(tmp_path):
    config, path = configured(tmp_path)
    provenance = fingerprint(config, config.tests[0], "Refunds: 30 days")
    assert provenance.envelope_hashes is None
    assert set(json.loads(provenance.model_dump_json())) == {
        "input_hash",
        "configuration_hash",
        "contract_hash",
        "provider_hash",
        "engine_version",
        "response_model_hash",
        "system_fingerprint_hash",
    }
    with_envelope = config.tests[0].model_copy(
        update={"request_envelope": RequestEnvelope(system="x")}
    )
    other = fingerprint(config, with_envelope, "Refunds: 30 days")
    assert other.model_dump(exclude={"envelope_hashes"}) == provenance.model_dump(
        exclude={"envelope_hashes"}
    )


def test_old_baseline_without_envelope_loads_and_reports_no_envelope_drift(tmp_path):
    config, path = configured(tmp_path)
    baseline_path = tmp_path / config.baseline.path
    write_baseline(baseline_path, run_suite(config, path))
    assert "envelope_hashes" not in baseline_path.read_text(encoding="utf-8")
    assert load_baseline(baseline_path).tests["policy"].provenance.envelope_hashes is None
    case = monitor_suite(config, path, samples=2).tests[0]
    assert case.diagnosis == "stable"
    assert not any("request_envelope" in item for item in case.evidence)


def test_envelope_hashes_round_trip_through_baseline(tmp_path):
    config, path = configured(tmp_path, envelope().model_dump(mode="json"))
    baseline_path = tmp_path / config.baseline.path
    write_baseline(baseline_path, run_suite(config, path))
    stored = load_baseline(baseline_path).tests["policy"].provenance.envelope_hashes
    assert stored == envelope_hashes(envelope())
    assert monitor_suite(config, path, samples=2).tests[0].diagnosis == "stable"


def test_monitor_evidence_names_the_drifted_component(tmp_path):
    config, path = configured(tmp_path, envelope().model_dump(mode="json"))
    write_baseline(tmp_path / config.baseline.path, run_suite(config, path))
    config.tests[0].request_envelope = envelope(tools=[{"name": "refund_order"}])
    case = monitor_suite(config, path, samples=2).tests[0]
    assert case.diagnosis == "prompt_changed"
    envelope_evidence = [item for item in case.evidence if "request_envelope" in item]
    assert envelope_evidence == ["request_envelope.tools differs from the accepted baseline."]


def test_adding_an_envelope_after_baselining_is_reported(tmp_path):
    config, path = configured(tmp_path)
    write_baseline(tmp_path / config.baseline.path, run_suite(config, path))
    config.tests[0].request_envelope = envelope()
    case = monitor_suite(config, path, samples=2).tests[0]
    assert case.diagnosis == "prompt_changed"
    assert "request_envelope was added since the accepted baseline." in case.evidence


def test_uncaptured_declaration_order_does_not_affect_hash():
    first = envelope(uncaptured=["ranking_algorithm", "embedding_model"])
    second = envelope(uncaptured=["embedding_model", "ranking_algorithm"])
    assert envelope_hashes(first) == envelope_hashes(second)


def test_rag_retrieval_chunk_variations_alter_hash():
    kb_v1 = {"chunks": [{"id": "c1", "content": "Refund within 30 days."}]}
    kb_v2 = {"chunks": [{"id": "c1", "content": "Refund within 14 days."}]}
    h1 = envelope_hashes(envelope(retrieval_context=kb_v1))
    h2 = envelope_hashes(envelope(retrieval_context=kb_v2))
    assert h1["retrieval_context"] != h2["retrieval_context"]
    assert h1["tools"] == h2["tools"]
    assert h1["system"] == h2["system"]
    assert h1["uncaptured"] == h2["uncaptured"]


def test_monitor_evidence_reports_uncaptured_drift(tmp_path):
    config, path = configured(tmp_path, envelope(uncaptured=["a"]).model_dump(mode="json"))
    write_baseline(tmp_path / config.baseline.path, run_suite(config, path))
    config.tests[0].request_envelope = envelope(uncaptured=["b"])
    case = monitor_suite(config, path, samples=2).tests[0]
    assert case.diagnosis == "prompt_changed"
    envelope_evidence = [item for item in case.evidence if "request_envelope" in item]
    assert envelope_evidence == ["request_envelope.uncaptured differs from the accepted baseline."]


def test_monitor_evidence_reports_retrieval_context_drift(tmp_path):
    config, path = configured(
        tmp_path, envelope(retrieval_context={"doc": "v1"}).model_dump(mode="json")
    )
    write_baseline(tmp_path / config.baseline.path, run_suite(config, path))
    config.tests[0].request_envelope = envelope(retrieval_context={"doc": "v2"})
    case = monitor_suite(config, path, samples=2).tests[0]
    assert case.diagnosis == "prompt_changed"
    envelope_evidence = [item for item in case.evidence if "request_envelope" in item]
    assert envelope_evidence == [
        "request_envelope.retrieval_context differs from the accepted baseline."
    ]


def test_comparable_vs_confounded_drift_attribution(tmp_path):
    # Setup test with envelope
    env = envelope()
    config, path = configured(tmp_path, env.model_dump(mode="json"))
    write_baseline(tmp_path / config.baseline.path, run_suite(config, path))

    # Comparable run: envelope and prompt are identical
    comparable_case = monitor_suite(config, path, samples=2).tests[0]
    assert comparable_case.diagnosis == "stable"

    # Confounded run: tool signature changed
    config.tests[0].request_envelope = envelope(
        tools=[
            {
                "name": "lookup_order",
                "description": "Find order with customer ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "customer_id": {"type": "string"},
                    },
                },
            }
        ]
    )
    confounded_case = monitor_suite(config, path, samples=2).tests[0]
    assert confounded_case.diagnosis == "prompt_changed"
    assert "request_envelope.tools differs from the accepted baseline." in confounded_case.evidence


def test_unsupported_version_is_rejected_at_validation():
    with pytest.raises(ValidationError):
        RequestEnvelope.model_validate({"version": 2, "system": "You are a support agent."})

    with pytest.raises(ValidationError):
        RequestEnvelope(version=99)


def test_legacy_envelope_without_version_field_defaults_to_v1():
    legacy = RequestEnvelope.model_validate(
        {
            "system": "You are a support agent.",
            "tools": [{"name": "lookup_order"}],
            "retrieval_context": {"policy": "30 days"},
        }
    )
    assert legacy.version == 1
    assert envelope_hashes(legacy) is not None


@pytest.mark.parametrize("provider_type", ["anthropic", "gemini"])
def test_provider_system_prompt_affects_provider_hash_only(provider_type):
    base = Config.model_validate(
        {
            "provider": {"type": provider_type, "model": "test-model"},
            "tests": [{"id": "t1", "prompt_text": "Check policy"}],
        }
    )
    empty = base.model_copy(update={"provider": base.provider.model_copy(update={"system": ""})})
    with_system = base.model_copy(
        update={"provider": base.provider.model_copy(update={"system": "Return valid JSON."})}
    )
    changed_system = base.model_copy(
        update={"provider": base.provider.model_copy(update={"system": "Reply in prose."})}
    )

    p_base = fingerprint(base, base.tests[0], "Check policy")
    p_empty = fingerprint(empty, empty.tests[0], "Check policy")
    p_with = fingerprint(with_system, with_system.tests[0], "Check policy")
    p_changed = fingerprint(changed_system, changed_system.tests[0], "Check policy")

    # Unset and empty system prompts are not sent by adapters and keep identical hashes.
    assert p_empty == p_base
    # Adding or editing provider.system changes only provider_hash.
    assert p_with.provider_hash != p_base.provider_hash
    assert p_changed.provider_hash != p_with.provider_hash
    for unchanged in ("input_hash", "configuration_hash", "contract_hash", "engine_version"):
        assert getattr(p_with, unchanged) == getattr(p_base, unchanged)
        assert getattr(p_changed, unchanged) == getattr(p_with, unchanged)


@pytest.mark.parametrize("provider_type", ["openai", "ollama", "mock"])
def test_provider_system_prompt_ignored_in_hash_for_non_supporting_providers(provider_type):
    base = Config.model_validate(
        {
            "provider": {"type": provider_type, "model": "test-model"},
            "tests": [{"id": "t1", "prompt_text": "Check policy"}],
        }
    )
    with_system = base.model_copy(
        update={"provider": base.provider.model_copy(update={"system": "Return valid JSON."})}
    )
    changed_system = base.model_copy(
        update={"provider": base.provider.model_copy(update={"system": "Reply in prose."})}
    )

    p_base = fingerprint(base, base.tests[0], "Check policy")
    p_with = fingerprint(with_system, with_system.tests[0], "Check policy")
    p_changed = fingerprint(changed_system, changed_system.tests[0], "Check policy")

    assert p_with == p_base
    assert p_changed == p_base


def test_monitor_attributes_provider_system_change_instead_of_model_drift(tmp_path, monkeypatch):
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.anthropic import AnthropicProvider

    def fake_complete(self, prompt, *, temperature, max_output_tokens):
        out = '{"ok": true}' if self.config.system == "Return JSON." else "Plain text"
        return ModelResponse(
            output=out,
            latency_ms=5.0,
            model=self.config.model,
            provider="anthropic",
            input_tokens=4,
            output_tokens=2,
        )

    monkeypatch.setattr(AnthropicProvider, "complete", fake_complete)

    (tmp_path / "prompt.txt").write_text("Check policy", encoding="utf-8")
    cfg = Config.model_validate(
        {
            "version": 2,
            "provider": {
                "type": "anthropic",
                "model": "claude-3-5-sonnet-20241022",
                "system": "Return JSON.",
            },
            "tests": [
                {
                    "id": "format-check",
                    "prompt": "prompt.txt",
                    "assertions": [{"type": "json_valid"}],
                }
            ],
        }
    )
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(cfg.model_dump(mode="json")), encoding="utf-8")
    baseline_path = tmp_path / cfg.baseline.path
    write_baseline(baseline_path, run_suite(cfg, cfg_path))

    # Changing only provider.system must not trigger observed_model_drift.
    cfg.provider.system = "Reply in plain prose."
    report = monitor_suite(cfg, cfg_path, samples=2, persist_snapshot=False)
    case = report.tests[0]
    assert case.diagnosis == "provider_changed"
    assert "provider_hash differs from the accepted baseline." in case.evidence
    assert "Return JSON." not in baseline_path.read_text(encoding="utf-8")
    assert "Reply in plain prose." not in report.model_dump_json()


def test_monitor_attributes_removed_provider_system_prompt(tmp_path, monkeypatch):
    from promptdrift.models.result import ModelResponse
    from promptdrift.providers.gemini import GeminiProvider

    def fake_complete(self, prompt, *, temperature, max_output_tokens):
        out = '{"ok": true}' if self.config.system else "Plain text"
        return ModelResponse(
            output=out,
            latency_ms=5.0,
            model=self.config.model,
            provider="gemini",
            input_tokens=4,
            output_tokens=2,
        )

    monkeypatch.setattr(GeminiProvider, "complete", fake_complete)

    (tmp_path / "prompt.txt").write_text("Check policy", encoding="utf-8")
    cfg = Config.model_validate(
        {
            "version": 2,
            "provider": {
                "type": "gemini",
                "model": "gemini-2.0-flash",
                "system": "Return JSON.",
            },
            "tests": [
                {
                    "id": "format-check",
                    "prompt": "prompt.txt",
                    "assertions": [{"type": "json_valid"}],
                }
            ],
        }
    )
    cfg_path = tmp_path / "promptdrift.yaml"
    cfg_path.write_text(json.dumps(cfg.model_dump(mode="json")), encoding="utf-8")
    write_baseline(tmp_path / cfg.baseline.path, run_suite(cfg, cfg_path))

    cfg.provider.system = None
    case = monitor_suite(cfg, cfg_path, samples=2, persist_snapshot=False).tests[0]
    assert case.diagnosis == "provider_changed"
    assert "provider_hash differs from the accepted baseline." in case.evidence
