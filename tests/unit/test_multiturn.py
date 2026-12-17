"""Offline tests for multi-turn conversation inputs, providers, turn-scoped contracts, provenance, and privacy."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree as ET

import httpx
import pytest
from pydantic import ValidationError
from rich.console import Console

from promptdrift.config import load_config
from promptdrift.engine.baseline import (
    build_distribution,
    has_behavioral_failure,
    has_operational_failure,
    is_behavioral_outcome_resolved,
    load_baseline,
    write_baseline,
)
from promptdrift.engine.monitor import monitor_suite
from promptdrift.engine.provenance import digest, fingerprint
from promptdrift.engine.regression import compare_to_baseline
from promptdrift.engine.runner import run_suite
from promptdrift.errors import (
    ConfigError,
    ProviderBudgetExceededError,
    ProviderError,
    ProviderResponseError,
    TemplateError,
)
from promptdrift.impact import calculate_impact_radius
from promptdrift.models import Config
from promptdrift.models.config import ProviderConfig
from promptdrift.models.result import ModelResponse
from promptdrift.models.test import Assertion, ChatMessage, ScriptedTurn
from promptdrift.models.test import TestCase as DriftTestCase
from promptdrift.providers.anthropic import AnthropicProvider
from promptdrift.providers.mock import MockProvider
from promptdrift.providers.ollama import OllamaProvider
from promptdrift.providers.openai import OpenAIProvider
from promptdrift.reports import github_markdown, print_report, write_html_report, write_junit_xml
from promptdrift.storage.history import history_path, load_monitor_history, save_monitor_report
from promptdrift.storage.snapshots import load_snapshot, snapshot_directory
from promptdrift.storage.sqlite import record_report

OPENAI_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "openai"
ANTHROPIC_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "anthropic"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class TestMultiTurnSchemaValidation:
    def test_accepts_valid_messages_and_scripted_turns(self, tmp_path: Path):
        (tmp_path / "sys.txt").write_text("System for {{ org }}", encoding="utf-8")
        (tmp_path / "followup.txt").write_text("Follow up on {{ topic }}", encoding="utf-8")
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider:
  type: mock
  model: echo
tests:
  - id: multi_chat
    messages:
      - role: system
        template: sys.txt
      - role: user
        content: "Hi, I need help with {{ topic }}"
      - role: assistant
        content: "Sure, tell me more."
      - role: user
        content: "Here are details."
    turns:
      - role: user
        content: "Second turn question"
      - template: followup.txt
    variables:
      org: Acme
      topic: billing
    assertions:
      - type: contains
        value: details
        turn: 1
      - type: contains
        value: Second
        turn: 2
      - type: not_contains
        value: forbidden
        turn: all_turns
""",
            encoding="utf-8",
        )
        cfg, _ = load_config(cfg_file)
        case = cfg.tests[0]
        assert case.is_multi_turn is True
        assert len(case.messages) == 4
        assert len(case.turns) == 2
        assert case.turns[1].role == "user"
        assert [a.turn for a in case.assertions] == [1, 2, "all_turns"]

    def test_rejects_conflicting_prompt_and_messages(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock}
tests:
  - id: conflict
    prompt: p.txt
    messages:
      - role: user
        content: hello
""",
            encoding="utf-8",
        )
        with pytest.raises(
            ConfigError,
            match="Exactly one of 'prompt', 'prompt_text', or 'messages' must be provided",
        ):
            load_config(cfg_file)

    def test_rejects_missing_both_prompt_and_messages(self):
        with pytest.raises(
            ValidationError,
            match="Exactly one of 'prompt', 'prompt_text', or 'messages' must be provided",
        ):
            DriftTestCase(id="neither")

    def test_rejects_empty_messages_list(self):
        with pytest.raises(ValidationError, match="messages list cannot be empty"):
            DriftTestCase(id="empty", messages=[])

    @pytest.mark.parametrize(
        ("messages", "error_fragment"),
        [
            ([{"role": "system", "content": "only system"}], "at least one user message"),
            ([{"role": "assistant", "content": "hi"}], "expected role 'user'"),
            (
                [{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}],
                "expected role 'user'",
            ),
            (
                [
                    {"role": "user", "content": "u1"},
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u2"},
                ],
                "start of the conversation",
            ),
            (
                [{"role": "user", "content": "u1"}, {"role": "user", "content": "u2"}],
                "expected role 'assistant'",
            ),
            (
                [
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "assistant", "content": "a2"},
                    {"role": "user", "content": "u2"},
                ],
                "expected role 'user'",
            ),
            (
                [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}],
                "must end with a user message",
            ),
        ],
    )
    def test_rejects_invalid_role_sequences(self, messages, error_fragment):
        with pytest.raises(ValidationError, match=error_fragment):
            DriftTestCase(id="bad-seq", messages=messages)

    def test_extra_forbid_on_messages_turns_and_assertions(self):
        with pytest.raises(ValidationError):
            ChatMessage(role="user", content="hi", extra_key="nope")
        with pytest.raises(ValidationError):
            ScriptedTurn(role="user", content="hi", unknown=1)
        with pytest.raises(ValidationError):
            ScriptedTurn(role="assistant", content="invalid role")
        with pytest.raises(ValidationError):
            ChatMessage(role="user", content="a", template="b.txt")
        with pytest.raises(ValidationError):
            ChatMessage(role="user")
        with pytest.raises(ValidationError):
            ChatMessage(role="user", template="   ")
        with pytest.raises(ValidationError):
            Assertion(type="contains", value="x", unknown_field=True)

    @pytest.mark.parametrize("bad_turn", [0, -1, True, False, 1.5, "all", "turn_1"])
    def test_rejects_invalid_assertion_turn_values(self, bad_turn):
        with pytest.raises(ValidationError):
            Assertion(type="contains", value="x", turn=bad_turn)

    def test_rejects_assertion_turn_exceeding_total_turns(self):
        with pytest.raises(ValidationError, match="exceeds total assistant turns"):
            DriftTestCase(
                id="bad-turn-index",
                messages=[{"role": "user", "content": "hi"}],
                turns=[{"content": "follow up"}],
                assertions=[{"type": "contains", "value": "hi", "turn": 3}],
            )

    def test_ollama_rejected_at_config_load_time(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider:
  type: ollama
  model: llama3.2
tests:
  - id: chat
    messages:
      - role: user
        content: hello
""",
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="ollama"):
            load_config(cfg_file)

    def test_strict_jinja_undefined_variable_fails_before_provider_call(
        self, tmp_path: Path, monkeypatch
    ):
        called = False

        def fail_if_called(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("Provider must not be called when template rendering fails")

        monkeypatch.setattr(MockProvider, "complete_messages", fail_if_called)

        (tmp_path / "turn2.txt").write_text("Check {{ missing_var }}", encoding="utf-8")
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock}
tests:
  - id: missing_var_in_turn
    messages:
      - role: user
        content: "Hello {{ known }}"
    turns:
      - template: turn2.txt
    variables:
      known: world
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        with pytest.raises(TemplateError, match="missing_var"):
            run_suite(cfg, path)
        assert not called


class TestProviderMultiTurnAdapters:
    def test_openai_sends_rendered_messages_directly(self, monkeypatch):
        captured: dict = {}
        payload = _load_json(OPENAI_FIXTURES / "chat_completion_full.json")

        def fake_post(url, **kwargs):
            captured["url"] = url
            captured["json"] = kwargs["json"]
            return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

        monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test-key")
        monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_post)
        provider = OpenAIProvider(
            ProviderConfig(type="openai", model="gpt-4.1-mini", api_key_env="TEST_OPENAI_KEY")
        )
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Question 1"},
            {"role": "assistant", "content": "Answer 1"},
            {"role": "user", "content": "Question 2"},
        ]
        response = provider.complete_messages(messages, temperature=0, max_output_tokens=100)
        assert response.output == "Hello PRIVATE_OPENAI_OUTPUT_SENTINEL"
        assert captured["url"] == "https://api.openai.com/v1/chat/completions"
        assert captured["json"]["messages"] == messages

    def test_anthropic_maps_leading_system_turns_and_alternating_messages(self, monkeypatch):
        captured: dict = {}
        payload = _load_json(ANTHROPIC_FIXTURES / "success.json")

        def fake_post(url, **kwargs):
            captured["url"] = url
            captured["json"] = kwargs["json"]
            return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

        monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test-key")
        monkeypatch.setattr("promptdrift.providers.anthropic.httpx.post", fake_post)
        provider = AnthropicProvider(
            ProviderConfig(
                type="anthropic",
                model="claude-test-model",
                api_key_env="TEST_ANTHROPIC_KEY",
                system="Global rule.",
            )
        )
        messages = [
            {"role": "system", "content": "Persona rule."},
            {"role": "system", "content": "Tone rule."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Refund?"},
        ]
        response = provider.complete_messages(messages, temperature=0, max_output_tokens=50)
        assert response.output == "Hello PRIVATE_ANTHROPIC_OUTPUT_SENTINEL"
        assert captured["json"]["system"] == "Global rule.\n\nPersona rule.\n\nTone rule."
        assert captured["json"]["messages"] == [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Refund?"},
        ]

    @pytest.mark.parametrize(
        "bad_messages",
        [
            [],
            [{"role": "system", "content": "only system"}],
            [{"role": "assistant", "content": "starts assistant"}],
            [{"role": "user", "content": "u1"}, {"role": "system", "content": "mid system"}],
            [{"role": "user", "content": "u1"}, {"role": "user", "content": "u2"}],
        ],
    )
    def test_anthropic_rejects_invalid_sequences_before_network(self, monkeypatch, bad_messages):
        def fail_post(*args, **kwargs):
            raise AssertionError("Network call must not happen for invalid Anthropic messages")

        monkeypatch.setattr("promptdrift.providers.anthropic.httpx.post", fail_post)
        provider = AnthropicProvider(ProviderConfig(type="anthropic", model="claude-test-model"))
        with pytest.raises(ProviderResponseError):
            provider.complete_messages(bad_messages, temperature=0, max_output_tokens=50)

    def test_mock_echoes_final_turn_with_turn_count_metadata(self):
        provider = MockProvider(ProviderConfig(type="mock", model="local-echo"))
        messages = [
            {"role": "system", "content": "Secret system context"},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "  Final   turn   question  "},
        ]
        response = provider.complete_messages(messages, temperature=0, max_output_tokens=50)
        assert response.output == "Final turn question"
        assert response.metadata == {"turn_count": 4}
        assert response.provider == "mock"
        assert response.estimated_cost_usd == 0.0

    def test_ollama_fails_fast_without_network_call(self, monkeypatch):
        def fail_post(*args, **kwargs):
            raise AssertionError("Ollama must fail fast without making HTTP calls")

        monkeypatch.setattr("promptdrift.providers.ollama.httpx.post", fail_post)
        provider = OllamaProvider(ProviderConfig(type="ollama", model="llama3.2"))
        with pytest.raises(ProviderResponseError, match="/api/generate"):
            provider.complete_messages(
                [{"role": "user", "content": "hello"}],
                temperature=0,
                max_output_tokens=20,
            )


class TestTurnScopedContractsAndEarlyAbort:
    def test_turn_scoped_assertions_and_report_attribution(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider:
  type: mock
  model: local-echo
tests:
  - id: support_flow
    messages:
      - role: system
        content: "Support agent for {{ brand }}"
      - role: user
        content: "Order status for #101"
    turns:
      - role: user
        content: '{"decision": "approved", "days": 30}'
    variables:
      brand: Acme
    assertions:
      - type: contains
        value: "#101"
        turn: 1
      - type: json_schema
        turn: 2
        name: decision_schema
        schema:
          type: object
          required: [decision, days]
          properties:
            decision: {type: string}
            days: {type: integer}
      - type: not_contains
        value: "guaranteed"
        turn: all_turns
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        report = run_suite(cfg, path)
        assert report.counts == {"PASS": 1, "WARN": 0, "FAIL": 0}
        run = report.tests[0]
        assert len(run.turns) == 2
        assert run.turns[0].turn == 1
        assert run.turns[1].turn == 2
        assert [ev.turn for ev in run.evaluations] == [1, 1, 2, 2]
        assert run.evaluations[2].assertion == "turn 2: decision_schema"

        # Now cause a Turn 2 failure and check per-turn attribution across all report formats
        cfg.tests[0].assertions.append(Assertion(type="contains", value="MISSING_TOKEN", turn=2))
        failed_report = run_suite(cfg, path)
        assert failed_report.counts == {"PASS": 0, "WARN": 0, "FAIL": 1}
        failed_eval = next(e for e in failed_report.tests[0].evaluations if not e.passed)
        assert failed_eval.turn == 2
        assert failed_eval.assertion == "turn 2: contains"
        assert failed_eval.reason.startswith("Turn 2:")

        stream = StringIO()
        print_report(failed_report, Console(file=stream, color_system=None, width=120))
        assert "Turn 2:" in stream.getvalue()
        assert "Turn 2:" in github_markdown(failed_report)

        html_path = tmp_path / "report.html"
        write_html_report(failed_report, html_path)
        assert "Turn 2:" in html_path.read_text(encoding="utf-8")

        junit_path = tmp_path / "junit.xml"
        write_junit_xml(failed_report, junit_path)
        failure_el = ET.parse(junit_path).find(".//failure")
        assert failure_el is not None
        assert failure_el.attrib["type"] == "turn 2: contains"
        assert failure_el.attrib["message"].startswith("Turn 2:")

    def test_early_abort_on_fail_severity_saves_provider_budget(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider:
  type: mock
  model: local-echo
  request_budget: 3
tests:
  - id: abort_early
    messages:
      - role: user
        content: "Turn one input"
    turns:
      - content: "Turn two input"
      - content: "Turn three input"
    assertions:
      - type: contains
        value: "NEVER_PRESENT"
        turn: 1
      - type: contains
        value: "Turn two"
        turn: 2
""",
            encoding="utf-8",
        )
        calls: list[list[dict[str, str]]] = []
        orig = MockProvider.complete_messages

        def spy_complete(self, messages, *, temperature, max_output_tokens):
            calls.append(list(messages))
            return orig(
                self, messages, temperature=temperature, max_output_tokens=max_output_tokens
            )

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(MockProvider, "complete_messages", spy_complete)
            cfg, path = load_config(cfg_file)
            report = run_suite(cfg, path)

        assert len(calls) == 1
        assert len(report.tests[0].turns) == 1
        assert report.tests[0].status == "FAIL"
        assert [ev.assertion for ev in report.tests[0].evaluations] == ["turn 1: contains"]

    def test_warn_severity_does_not_abort_remaining_turns(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock}
tests:
  - id: warn_continues
    messages:
      - role: user
        content: "Turn one"
    turns:
      - content: "Turn two"
    assertions:
      - type: contains
        value: "MISSING_WARN"
        turn: 1
        severity: warn
      - type: contains
        value: "Turn two"
        turn: 2
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        report = run_suite(cfg, path)
        assert report.tests[0].status == "WARN"
        assert len(report.tests[0].turns) == 2

    def test_early_abort_on_provider_error_does_not_call_later_turns(
        self, tmp_path: Path, monkeypatch
    ):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock}
tests:
  - id: error_aborts
    messages:
      - role: user
        content: "Turn 1"
    turns:
      - content: "Turn 2"
      - content: "Turn 3"
""",
            encoding="utf-8",
        )
        calls = 0

        def fail_on_turn_2(self, messages, *, temperature, max_output_tokens):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ProviderError("transient failure")
            return ModelResponse(output="ok", latency_ms=1.0, model="mock", provider="mock")

        monkeypatch.setattr(MockProvider, "complete_messages", fail_on_turn_2)
        cfg, path = load_config(cfg_file)
        with pytest.raises(ProviderError):
            run_suite(cfg, path)
        assert calls == 2

    def test_request_budget_accounts_for_scripted_turns(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider:
  type: mock
  request_budget: 2
tests:
  - id: three_turns
    messages:
      - role: user
        content: "T1"
    turns:
      - content: "T2"
      - content: "T3"
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        with pytest.raises(
            ProviderBudgetExceededError,
            match=r"Planned requests \(3\) exceed request budget \(2\)",
        ):
            run_suite(cfg, path)


class TestMultiTurnProvenanceAndPrivacy:
    def _multi_turn_config(self, tmp_path: Path) -> tuple[Config, Path]:
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock, model: echo}
tests:
  - id: convo
    messages:
      - role: system
        content: "PRIVATE_SYSTEM_SECRET_999"
      - role: user
        content: "PRIVATE_USER_TURN1_111"
      - role: assistant
        content: "PRIVATE_ASSISTANT_CTX_222"
      - role: user
        content: "PRIVATE_USER_TURN2_333"
    turns:
      - content: "PRIVATE_FOLLOWUP_TURN_444"
    assertions:
      - type: contains
        value: "PRIVATE_USER_TURN2_333"
        turn: 1
      - type: contains
        value: "PRIVATE_FOLLOWUP_TURN_444"
        turn: 2
""",
            encoding="utf-8",
        )
        return load_config(cfg_file)

    def test_input_hash_is_canonical_over_ordered_messages_array(self):
        cfg = Config.model_validate(
            {
                "version": 2,
                "provider": {"type": "mock"},
                "tests": [
                    {
                        "id": "m",
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "hi"},
                        ],
                    }
                ],
            }
        )
        ordered = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        prov = fingerprint(cfg, cfg.tests[0], ordered)
        assert prov.input_hash == digest(ordered)

    def test_single_turn_contract_hash_unchanged(self):
        legacy_assertion = Assertion(type="contains", value="30 days")
        assert "turn" not in legacy_assertion.model_dump(mode="json")

    def test_monitor_detects_message_edit_as_prompt_changed_and_turn_edit_as_contract_changed(
        self, tmp_path: Path
    ):
        cfg, path = self._multi_turn_config(tmp_path)
        baseline_report = run_suite(cfg, path)
        write_baseline(tmp_path / cfg.baseline.path, baseline_report)
        baseline = load_baseline(tmp_path / cfg.baseline.path)
        assert baseline.schema_version == 3
        assert len(baseline.tests["convo"].turn_output_hashes) == 2

        assert monitor_suite(cfg, path, samples=2).tests[0].diagnosis == "stable"

        # 1. Edit message content -> prompt_changed
        edited_msg = cfg.model_copy(deep=True)
        edited_msg.tests[0].messages[0].content = "CHANGED_SYSTEM"
        assert monitor_suite(edited_msg, path, samples=2).tests[0].diagnosis == "prompt_changed"

        # 2. Edit message role (while keeping valid sequence) -> prompt_changed
        edited_role_cfg = Config.model_validate(
            {
                "version": 2,
                "provider": {"type": "mock", "model": "echo"},
                "baseline": {"path": "role.baseline.json"},
                "tests": [
                    {
                        "id": "role_test",
                        "messages": [
                            {"role": "system", "content": "a"},
                            {"role": "user", "content": "b"},
                        ],
                    }
                ],
            }
        )
        p_role = tmp_path / "role.yaml"
        p_role.write_text(json.dumps(edited_role_cfg.model_dump(mode="json")), encoding="utf-8")
        write_baseline(
            tmp_path / edited_role_cfg.baseline.path, run_suite(edited_role_cfg, p_role), force=True
        )
        edited_role_cfg.tests[0].messages[0].role = "user"
        edited_role_cfg.tests[0].messages[1].role = "assistant"
        edited_role_cfg.tests[0].messages.append(ChatMessage(role="user", content="c"))
        assert (
            monitor_suite(edited_role_cfg, p_role, samples=2).tests[0].diagnosis == "prompt_changed"
        )

        # 3. Edit assertion turn -> contract_changed
        edited_contract = cfg.model_copy(deep=True)
        edited_contract.tests[0].assertions[0].turn = "all_turns"
        assert (
            monitor_suite(edited_contract, path, samples=2).tests[0].diagnosis == "contract_changed"
        )

    def test_compare_and_impact_detect_earlier_turn_output_change(self, tmp_path: Path):
        cfg, path = self._multi_turn_config(tmp_path)
        write_baseline(tmp_path / cfg.baseline.path, run_suite(cfg, path))
        baseline = load_baseline(tmp_path / cfg.baseline.path)

        # Turn 1 output changes while Turn 2 output stays identical
        turn_outputs = iter(["MODIFIED_TURN_1", "PRIVATE_FOLLOWUP_TURN_444"])
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                MockProvider,
                "complete_messages",
                lambda self, msgs, **kw: ModelResponse(
                    output=next(turn_outputs), latency_ms=1.0, model="echo", provider="mock"
                ),
            )
            cfg.tests[0].assertions = [
                Assertion(type="contains", value="PRIVATE_FOLLOWUP_TURN_444", turn=2)
            ]
            new_report = run_suite(cfg, path)

        compared = compare_to_baseline(new_report, baseline)
        assert any(ev.assertion == "output_change" for ev in compared.tests[0].evaluations)
        impact = calculate_impact_radius(new_report, baseline)
        assert impact.scenarios[0].classification == "CHANGED_BUT_VALID"

    def test_privacy_zero_raw_messages_in_history_sqlite_and_snapshots(self, tmp_path: Path):
        cfg, path = self._multi_turn_config(tmp_path)
        baseline_report = run_suite(cfg, path)
        write_baseline(tmp_path / cfg.baseline.path, baseline_report)

        mon_report = monitor_suite(cfg, path, samples=2)
        db_file = history_path(path)
        save_monitor_report(mon_report, db_file)

        # Check SQLite history raw content
        with sqlite3.connect(db_file) as db:
            raw_rows = db.execute("SELECT report_json FROM monitor_runs").fetchall()
        sqlite_blob = json.dumps(raw_rows)
        history_loaded = load_monitor_history(db_file)
        assert len(history_loaded) == 1

        # Check snapshot JSON file
        snapshot_files = list(snapshot_directory(path).glob("*.json"))
        assert len(snapshot_files) == 1
        snapshot_blob = snapshot_files[0].read_text(encoding="utf-8")
        snapshot_obj = load_snapshot(path, mon_report.run_id)

        # Check baseline JSON file
        baseline_blob = (tmp_path / cfg.baseline.path).read_text(encoding="utf-8")

        # Check legacy sqlite with suppression
        legacy_db = tmp_path / "legacy.db"
        record_report(baseline_report, path=legacy_db, store_raw_output=False)
        with sqlite3.connect(legacy_db) as db:
            legacy_blob = db.execute("SELECT report_json FROM runs").fetchone()[0]

        secrets = (
            "PRIVATE_SYSTEM_SECRET_999",
            "PRIVATE_USER_TURN1_111",
            "PRIVATE_ASSISTANT_CTX_222",
            "PRIVATE_USER_TURN2_333",
            "PRIVATE_FOLLOWUP_TURN_444",
        )
        for blob in (sqlite_blob, snapshot_blob, baseline_blob, legacy_blob):
            for secret in secrets:
                assert secret not in blob

        # Verify per-turn hashes, boolean assertions, and totals ARE stored
        expected_t1_hash = hashlib.sha256(b"PRIVATE_USER_TURN2_333").hexdigest()
        expected_t2_hash = hashlib.sha256(b"PRIVATE_FOLLOWUP_TURN_444").hexdigest()
        assert snapshot_obj.tests[0].turn_output_hashes == [expected_t1_hash, expected_t2_hash]
        assert snapshot_obj.tests[0].assertions == {
            "turn 1: contains": True,
            "turn 2: contains": True,
        }
        assert snapshot_obj.tests[0].metrics["input_tokens"] > 0
        assert snapshot_obj.tests[0].metrics["output_tokens"] > 0
        assert mon_report.tests[0].turn_output_hashes == [expected_t1_hash, expected_t2_hash]
        assert mon_report.tests[0].samples_detail[0].turn_output_hashes == [
            expected_t1_hash,
            expected_t2_hash,
        ]


class TestMultiTurnEndToEndAndMonitorEdgeCases:
    def test_openai_and_anthropic_multi_step_turns_append_assistant_history(
        self, tmp_path: Path, monkeypatch
    ):
        openai_requests: list[list[dict[str, str]]] = []
        openai_replies = ["OpenAI reply 1", "OpenAI reply 2"]

        def fake_openai_post(url, **kwargs):
            openai_requests.append(kwargs["json"]["messages"])
            reply = openai_replies[len(openai_requests) - 1]
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": reply}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                },
                request=httpx.Request("POST", url),
            )

        monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test")
        monkeypatch.setattr("promptdrift.providers.openai.httpx.post", fake_openai_post)

        cfg_file = tmp_path / "openai.yaml"
        cfg_file.write_text(
            """version: 2
provider:
  type: openai
  model: gpt-4.1-mini
  api_key_env: TEST_OPENAI_KEY
tests:
  - id: multi_openai
    messages:
      - role: system
        content: "Be terse."
      - role: user
        content: "First"
    turns:
      - content: "Second"
    assertions:
      - type: contains
        value: "reply 1"
        turn: 1
      - type: contains
        value: "reply 2"
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        report = run_suite(cfg, path)
        assert report.counts == {"PASS": 1, "WARN": 0, "FAIL": 0}
        assert openai_requests[0] == [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "First"},
        ]
        assert openai_requests[1] == [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "First"},
            {"role": "assistant", "content": "OpenAI reply 1"},
            {"role": "user", "content": "Second"},
        ]

        # Verify Anthropic multi-step history preserves top-level system and alternating turns
        anthropic_bodies: list[dict] = []
        anthropic_replies = ["Claude reply 1", '{"ok": true}']

        def fake_anthropic_post(url, **kwargs):
            anthropic_bodies.append(kwargs["json"])
            reply = anthropic_replies[len(anthropic_bodies) - 1]
            return httpx.Response(
                200,
                json={
                    "model": "claude-test",
                    "content": [{"type": "text", "text": reply}],
                    "usage": {"input_tokens": 4, "output_tokens": 2},
                },
                request=httpx.Request("POST", url),
            )

        monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-ant-test")
        monkeypatch.setattr("promptdrift.providers.anthropic.httpx.post", fake_anthropic_post)
        ant_cfg_file = tmp_path / "anthropic.yaml"
        ant_cfg_file.write_text(
            """version: 2
provider:
  type: anthropic
  model: claude-test
  api_key_env: TEST_ANTHROPIC_KEY
tests:
  - id: multi_anthropic
    messages:
      - role: system
        content: "Always reply JSON on turn 2."
      - role: user
        content: "Hello"
    turns:
      - content: "Give JSON"
    output:
      format: json
    assertions:
      - type: contains
        value: "Claude reply 1"
        turn: 1
""",
            encoding="utf-8",
        )
        ant_cfg, ant_path = load_config(ant_cfg_file)
        ant_report = run_suite(ant_cfg, ant_path)
        assert ant_report.counts == {"PASS": 1, "WARN": 0, "FAIL": 0}
        assert anthropic_bodies[1]["system"] == "Always reply JSON on turn 2."
        assert anthropic_bodies[1]["messages"] == [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Claude reply 1"},
            {"role": "user", "content": "Give JSON"},
        ]

    def test_prompt_with_scripted_turns_and_monitor_provider_error_on_turn_2(
        self, tmp_path: Path, monkeypatch
    ):
        (tmp_path / "start.txt").write_text("Initial {{ item }}", encoding="utf-8")
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock, model: echo}
tests:
  - id: prompt_plus_turns
    prompt: start.txt
    turns:
      - content: "Follow up {{ item }}"
      - content: "Final {{ item }}"
    variables:
      item: order123
    assertions:
      - type: contains
        value: "order123"
        turn: all_turns
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        baseline_report = run_suite(cfg, path)
        assert len(baseline_report.tests[0].turns) == 3
        write_baseline(tmp_path / cfg.baseline.path, baseline_report)

        calls = 0

        def fail_second_turn(self, messages, *, temperature, max_output_tokens):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ProviderError("SECRET_PROVIDER_ERROR_BODY")
            return ModelResponse(output="order123", latency_ms=1.0, model="echo", provider="mock")

        monkeypatch.setattr(MockProvider, "complete_messages", fail_second_turn)
        mon = monitor_suite(cfg, path, samples=1)
        assert mon.tests[0].diagnosis == "provider_error"
        assert mon.tests[0].samples_detail[0].status == "ERROR"
        assert calls == 2  # Turn 3 was not called after Turn 2 ProviderError
        assert "SECRET_PROVIDER_ERROR_BODY" not in mon.model_dump_json()


class TestMultiTurnCalibrationAndClassificationEdgeCases:
    def test_shared_assertion_name_across_turns_preserves_identity(self, tmp_path: Path):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock, model: echo}
tests:
  - id: op_then_beh_shared
    messages:
      - role: user
        content: "hello"
    turns:
      - content: "follow up"
    assertions:
      - type: max_tokens
        value: 0
        name: shared
        turn: 1
      - type: contains
        value: "follow up"
        name: shared
        turn: 2
  - id: beh_then_op_shared
    messages:
      - role: user
        content: "hello"
    turns:
      - content: "follow up"
    assertions:
      - type: contains
        value: "missing"
        name: shared
        turn: 1
      - type: max_tokens
        value: 0
        name: shared
        turn: 2
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        report = run_suite(cfg, path)
        op_run, beh_run = report.tests
        op_test, beh_test = cfg.tests

        assert len(op_run.turns) == 1
        assert has_operational_failure(op_run.evaluations, op_test) is True
        assert has_behavioral_failure(op_run.evaluations, op_test) is False

        assert len(beh_run.turns) == 1
        assert has_behavioral_failure(beh_run.evaluations, beh_test) is True
        assert has_operational_failure(beh_run.evaluations, beh_test) is False

    def test_unscoped_named_assertion_colliding_with_threshold_remains_behavioral(
        self, tmp_path: Path
    ):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock, model: echo}
tests:
  - id: threshold_name_collision
    messages:
      - role: user
        content: "hello"
    thresholds:
      latency_ms: 10000
    assertions:
      - type: contains
        value: "missing"
        name: latency_ms
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        report = run_suite(cfg, path)
        run = report.tests[0]
        test = cfg.tests[0]

        assert has_behavioral_failure(run.evaluations, test) is True
        assert has_operational_failure(run.evaluations, test) is False
        dist = build_distribution([run], test=test)
        assert dist.behavioral_passes == 0
        assert dist.behavioral_samples == 1

    def test_early_operational_stop_excludes_unresolved_samples_from_behavioral_stats(
        self, tmp_path: Path, monkeypatch
    ):
        cfg_file = tmp_path / "promptdrift.yaml"
        cfg_file.write_text(
            """version: 2
provider: {type: mock, model: echo}
tests:
  - id: two_turn_op_abort
    messages:
      - role: user
        content: "turn one"
    turns:
      - content: "turn two expected"
    assertions:
      - type: max_tokens
        value: 5
        turn: 1
      - type: contains
        value: "turn two expected"
""",
            encoding="utf-8",
        )
        cfg, path = load_config(cfg_file)
        test = cfg.tests[0]

        # Healthy calibration baseline (6 samples with both turns passing).
        base_runs = [run_suite(cfg, path).tests[0] for _ in range(6)]
        healthy_report = run_suite(cfg, path)
        write_baseline(
            tmp_path / cfg.baseline.path,
            healthy_report,
            runs_by_test={test.id: base_runs},
            tests_by_id={test.id: test},
        )

        # Now make turn 1 output exceed max_tokens=5 so turn 1 aborts operationally before turn 2 runs.
        monkeypatch.setattr(
            MockProvider,
            "complete_messages",
            lambda self, messages, *, temperature, max_output_tokens: ModelResponse(
                output="one two three four five six seven",
                input_tokens=2,
                output_tokens=7,
                latency_ms=1.0,
                model="echo",
                provider="mock",
            ),
        )
        aborted_run = run_suite(cfg, path).tests[0]
        assert len(aborted_run.turns) == 1
        assert has_operational_failure(aborted_run.evaluations, test) is True
        assert has_behavioral_failure(aborted_run.evaluations, test) is False
        assert is_behavioral_outcome_resolved(aborted_run, test) is False

        # Calibration excludes unresolved samples: all-unresolved yields None/None; mixed excludes unresolved.
        all_unresolved_dist = build_distribution([aborted_run, aborted_run], test=test)
        assert all_unresolved_dist.behavioral_passes is None
        assert all_unresolved_dist.behavioral_samples is None

        mixed_dist = build_distribution([base_runs[0], aborted_run], test=test)
        assert mixed_dist.samples == 2
        assert mixed_dist.behavioral_passes == 1
        assert mixed_dist.behavioral_samples == 1

        mon = monitor_suite(cfg, path, samples=2)
        case = mon.tests[0]
        assert case.diagnosis == "insufficient_evidence"
        assert "2/2" not in " ".join(case.evidence).split("Calibrated")[
            0
        ] or "halted early" in " ".join(case.evidence)
        assert all("probe pass rate 2/2" not in line for line in case.evidence)
