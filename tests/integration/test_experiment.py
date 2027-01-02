"""Offline paired-run integration tests with real shared retry accounting."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from promptdrift.cli import app
from promptdrift.engine import experiment as engine
from promptdrift.errors import ProviderResponseError, ProviderTransportError
from promptdrift.models.config import Config
from promptdrift.models.experiment import ExperimentConfig
from promptdrift.models.result import ModelResponse
from promptdrift.providers.resilience import ResilienceExecutor
from promptdrift.storage.experiments import serialize_experiment


def suite(*ids):
    return Config.model_validate(
        {
            "provider": {"type": "mock"},
            "tests": [
                {
                    "id": name,
                    "prompt_text": "private {{ value }}",
                    "variables": {"value": name},
                    "assertions": [
                        {"type": "contains", "value": "yes", "name": "duplicate"},
                        {
                            "type": "contains",
                            "value": "safe",
                            "name": "duplicate",
                            "severity": "warn",
                        },
                    ],
                    "thresholds": {"latency_ms": {"warn": 15, "fail": 30}},
                }
                for name in ids
            ],
        }
    )


def settings(budget=20, retries=1):
    return ExperimentConfig.model_validate(
        {
            "control": {"provider": {"type": "mock", "model": "control"}},
            "candidate": {
                "provider": {
                    "type": "mock",
                    "model": "candidate",
                    "max_retries": retries,
                    "system": "private system",
                    "base_url": "https://example.invalid/?key=private-key",
                },
                "defaults": {"temperature": 1, "max_output_tokens": 33},
            },
            "request_budget": budget,
        }
    )


def install_fixture(monkeypatch, actions):
    calls = []
    budgets = []

    def factory(config, *, budget):
        budgets.append(budget)
        executor = ResilienceExecutor(
            config.resilience, provider_name="mock", sleeper=lambda _: None, budget=budget
        )

        class OfflineProvider:
            def complete(self, prompt, *, temperature, max_output_tokens):
                def attempt(_timeout):
                    calls.append((config.model, prompt, temperature, max_output_tokens))
                    key = (config.model, prompt.split()[-1])
                    action = actions[key].pop(0)
                    if isinstance(action, Exception):
                        raise action
                    return action

                return executor.execute(attempt)

        return OfflineProvider()

    monkeypatch.setattr(engine, "create_provider", factory)
    return calls, budgets


def response(model, output, latency=10, tokens=4, cost=0.1):
    return ModelResponse(
        provider="mock",
        model=model,
        output=output,
        latency_ms=latency,
        input_tokens=tokens,
        output_tokens=tokens,
        estimated_cost_usd=cost,
    )


def test_mixed_outcomes_frozen_inputs_and_missing_usage(monkeypatch, tmp_path):
    calls, budgets = install_fixture(
        monkeypatch,
        {
            ("control", "a"): [response("control", "yes private-output")],
            ("candidate", "a"): [response("candidate", "safe", 20, None, None)],
            ("control", "b"): [response("control", "yes safe")],
            ("candidate", "b"): [ProviderResponseError("private-error")],
            ("control", "c"): [response("control", "yes safe")],
            ("candidate", "c"): [response("candidate", "yes safe", 12, 7, 0.2)],
        },
    )
    report = engine.run_experiment(suite("c", "a", "b"), tmp_path / "suite.yaml", settings())
    assert [p.scenario_id for p in report.pairs] == ["a", "b", "c"]
    assert [p.status for p in report.pairs] == ["mixed", "failed", "unchanged"]
    assert report.requests_used == 6
    assert budgets[0] is budgets[1]
    assert calls[:2] == [("control", "private a", 0, 500), ("candidate", "private a", 1, 33)]
    pair = report.pairs[0]
    assert [(a.control, a.candidate) for a in pair.assertion_changes] == [
        ("PASS", "FAIL"),
        ("WARN", "PASS"),
        ("PASS", "WARN"),
    ]
    assert pair.control.provenance.input_hash == pair.candidate.provenance.input_hash
    assert (
        pair.control.provenance.configuration_hash != pair.candidate.provenance.configuration_hash
    )
    assert pair.deltas.latency_ms == 10
    assert pair.deltas.input_tokens is None
    assert pair.deltas.estimated_cost_usd is None
    assert report.pairs[1].deltas is None
    assert report.pairs[2].deltas.input_tokens == 3
    manifest = serialize_experiment(report)
    assert manifest == serialize_experiment(report)
    for secret in ("private a", "private-output", "private-error", "private-key", "private system"):
        assert secret not in manifest
    assert json.loads(manifest)["counts"]["failed"] == 1


def test_shared_budget_includes_retries_and_keeps_skipped_pairs(monkeypatch, tmp_path):
    calls, _ = install_fixture(
        monkeypatch,
        {
            ("control", "a"): [response("control", "yes")],
            ("candidate", "a"): [ProviderTransportError("retry"), response("candidate", "yes")],
        },
    )
    report = engine.run_experiment(suite("a", "b"), tmp_path / "suite.yaml", settings(2))
    assert len(calls) == report.requests_used == 2
    assert report.pairs[0].candidate.status == "budget_exhausted"
    assert report.pairs[0].candidate.attempts == 1
    assert report.pairs[1].control.status == report.pairs[1].candidate.status == "budget_exhausted"
    assert report.pairs[1].control.attempts == 0
    assert report.counts["failed"] == 2


def test_retry_success_is_counted(monkeypatch, tmp_path):
    calls, _ = install_fixture(
        monkeypatch,
        {
            ("control", "a"): [response("control", "yes")],
            ("candidate", "a"): [ProviderTransportError("retry"), response("candidate", "yes")],
        },
    )
    report = engine.run_experiment(suite("a"), tmp_path / "suite.yaml", settings(3))
    assert report.requests_used == len(calls) == 3
    assert report.pairs[0].candidate.attempts == 2
    assert report.pairs[0].status == "unchanged"


@pytest.mark.parametrize(
    "field", ["input_hash", "contract_hash", "configuration_hash", "provider_hash"]
)
def test_provenance_mismatch_is_incomparable(monkeypatch, tmp_path, field):
    install_fixture(
        monkeypatch,
        {
            ("control", "a"): [response("control", "yes")],
            ("candidate", "a"): [response("candidate", "safe")],
        },
    )
    original = engine.compare_pair

    def corrupt(scenario_id, pair_id, control, candidate, left, right, ids):
        setattr(candidate.provenance, field, "incorrect")
        return original(scenario_id, pair_id, control, candidate, left, right, ids)

    monkeypatch.setattr(engine, "compare_pair", corrupt)
    report = engine.run_experiment(suite("a"), tmp_path / "suite.yaml", settings())
    pair = report.pairs[0]
    assert pair.status == "incomparable"
    assert not pair.assertion_changes and pair.deltas is None


def test_serialization_is_stable_for_identical_observations(monkeypatch, tmp_path):
    def execute(order):
        install_fixture(
            monkeypatch,
            {
                (arm, name): [response(arm, "yes safe")]
                for arm in ("control", "candidate")
                for name in ("a", "b")
            },
        )
        return serialize_experiment(
            engine.run_experiment(suite(*order), tmp_path / "suite.yaml", settings())
        )

    assert execute(("a", "b")) == execute(("b", "a"))


def test_cli_manifest_and_exit_codes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    suite_file = Path("suite.yaml")
    suite_file.write_text(
        "provider: {type: mock}\ntests:\n  - id: a\n    prompt_text: yes please\n"
        "    assertions: [{type: contains, value: please}]\n",
        encoding="utf-8",
    )
    settings_file = Path("experiment.yaml")
    output = Path("paired.json")

    def invoke(budget, candidate_tokens=500):
        settings_file.write_text(
            f"request_budget: {budget}\ncontrol: {{provider: {{type: mock}}}}\n"
            f"candidate: {{provider: {{type: mock}}, defaults: {{max_output_tokens: {candidate_tokens}}}}}\n",
            encoding="utf-8",
        )
        return CliRunner().invoke(
            app,
            [
                "experiment",
                "--config",
                str(suite_file),
                "--experiment",
                str(settings_file),
                "--output",
                str(output),
            ],
        )

    result = invoke(2)
    assert result.exit_code == 0, result.output
    assert json.loads(output.read_text())["counts"]["unchanged"] == 1
    assert "no statistical significance" in result.output
    assert not Path(".promptdrift").exists()
    assert invoke(2, 1).exit_code == 1
    assert json.loads(output.read_text())["counts"]["regression"] == 1
    assert invoke(1).exit_code == 3
    assert json.loads(output.read_text())["counts"]["failed"] == 1


@pytest.mark.parametrize("candidate_output", [None, response("wrong-model", "yes")])
def test_missing_or_misattributed_response(monkeypatch, tmp_path, candidate_output):
    install_fixture(
        monkeypatch,
        {
            ("control", "a"): [response("control", "yes")],
            ("candidate", "a"): [candidate_output],
        },
    )
    report = engine.run_experiment(suite("a"), tmp_path / "suite.yaml", settings())
    pair = report.pairs[0]
    assert pair.status in ("failed", "incomparable")
    assert pair.deltas is None
    assert pair.assertion_changes == []


def test_missing_assertion_results_cannot_compare_as_unchanged(monkeypatch, tmp_path):
    install_fixture(
        monkeypatch,
        {
            ("control", "a"): [response("control", "yes")],
            ("candidate", "a"): [response("candidate", "yes")],
        },
    )
    original = engine.compare_pair

    def drop(scenario_id, pair_id, control, candidate, left, right, ids):
        control.assertions = candidate.assertions = []
        return original(scenario_id, pair_id, control, candidate, left, right, ids)

    monkeypatch.setattr(engine, "compare_pair", drop)
    report = engine.run_experiment(suite("a"), tmp_path / "suite.yaml", settings())
    assert report.pairs[0].status == "incomparable"


def test_all_file_inputs_frozen_before_provider_calls(monkeypatch, tmp_path):
    prompt = tmp_path / "shared.txt"
    prompt.write_text("original {{ value }}", encoding="utf-8")
    config = suite("a", "b")
    for case in config.tests:
        case.prompt_text = None
        case.prompt = "shared.txt"
    seen = []

    def factory(cfg, *, budget):
        class MutatingFixture:
            def complete(self, text, **kwargs):
                budget.consume()
                seen.append(text)
                prompt.write_text("modified {{ value }}", encoding="utf-8")
                return response(cfg.model, "yes safe")

        return MutatingFixture()

    monkeypatch.setattr(engine, "create_provider", factory)
    report = engine.run_experiment(config, tmp_path / "suite.yaml", settings())
    assert seen == ["original a", "original a", "original b", "original b"]
    assert report.counts["unchanged"] == 2


def test_cli_cannot_overwrite_baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("suite.yaml").write_text(
        "provider: {type: mock}\ntests: [{id: a, prompt_text: 'hello'}]\n",
        encoding="utf-8",
    )
    Path("experiment.yaml").write_text(
        "request_budget: 2\ncontrol: {provider: {type: mock}}\n"
        "candidate: {provider: {type: mock}}\n",
        encoding="utf-8",
    )
    baseline = Path("promptdrift.baseline.json")
    baseline.write_text("existing evidence", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "experiment",
            "--config",
            "suite.yaml",
            "--experiment",
            "experiment.yaml",
            "--output",
            str(baseline),
        ],
    )
    assert result.exit_code == 2
    assert baseline.read_text() == "existing evidence"


def test_arm_settings_change_experiment_and_pair_ids(monkeypatch, tmp_path):
    def execute(system):
        install_fixture(
            monkeypatch,
            {
                ("control", "a"): [response("control", "yes safe")],
                ("candidate", "a"): [response("candidate", "yes safe")],
            },
        )
        config = settings()
        config.candidate.provider.system = system
        return engine.run_experiment(suite("a"), tmp_path / "suite.yaml", config)

    first, second = execute("system one"), execute("system two")
    assert first.experiment_id != second.experiment_id
    assert first.pairs[0].pair_id != second.pairs[0].pair_id
    assert first.pairs[0].scenario_id == second.pairs[0].scenario_id
