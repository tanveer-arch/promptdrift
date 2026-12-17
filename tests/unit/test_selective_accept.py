"""Tests for selective acceptance."""

from __future__ import annotations

import pytest

from promptdrift.engine.accept import selective_accept
from promptdrift.errors import PromptDriftError
from promptdrift.impact import ImpactRadiusReport
from promptdrift.models.baseline import Baseline, BaselineTest
from promptdrift.models.result import RegressionReport, TestRun


class TestSelectiveAccept:
    @pytest.fixture
    def current_baseline(self):
        return Baseline(
            schema_version=2,
            promptdrift_version="0.1.0",
            generated_at="2024-01-01T00:00:00Z",
            provider={"type": "mock", "model": "test"},
            git_sha="old_sha",
            prompt_hash="old_prompt",
            tests={
                "t1": BaselineTest(output_hash="h1", status="pass", assertions={}, metrics={}),
                "t2": BaselineTest(output_hash="h2", status="pass", assertions={}, metrics={}),
                "t3": BaselineTest(output_hash="h3", status="pass", assertions={}, metrics={}),
            },
        )

    @pytest.fixture
    def new_report(self):
        return RegressionReport(
            provider="mock",
            model="test",
            tests=[
                TestRun(
                    test_id="t1",
                    provider="mock",
                    model="test",
                    input="in1",
                    output="new1",
                    status="PASS",
                    evaluations=[],
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost_usd=0,
                ),
                TestRun(
                    test_id="t2",
                    provider="mock",
                    model="test",
                    input="in2",
                    output="new2",
                    status="PASS",
                    evaluations=[],
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost_usd=0,
                ),
                TestRun(
                    test_id="t3",
                    provider="mock",
                    model="test",
                    input="in3",
                    output="new3",
                    status="PASS",
                    evaluations=[],
                    latency_ms=0,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost_usd=0,
                ),
            ],
        )

    def test_rejects_regressions_by_default(self, current_baseline, new_report):
        from promptdrift.impact import ScenarioImpact

        impact = ImpactRadiusReport(
            total_scenarios=1,
            regressed=1,
            improved=0,
            unchanged=0,
            changed_but_valid=0,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=100.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="REGRESSED",
                    current_status="FAIL",
                    output_changed=True,
                )
            ],
        )

        with pytest.raises(PromptDriftError, match="Cannot accept 1 REGRESSED scenario"):
            selective_accept(current_baseline, new_report, impact)

    def test_accepts_regressions_when_allowed(self, current_baseline, new_report):
        from promptdrift.impact import ScenarioImpact

        impact = ImpactRadiusReport(
            total_scenarios=1,
            regressed=1,
            improved=0,
            unchanged=0,
            changed_but_valid=0,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=100.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="REGRESSED",
                    current_status="FAIL",
                    output_changed=True,
                )
            ],
        )

        new_b = selective_accept(current_baseline, new_report, impact, accept_regressions=True)
        assert new_b.tests["t1"].output_hash != current_baseline.tests["t1"].output_hash

    def test_rejects_changed_by_default(self, current_baseline, new_report):
        from promptdrift.impact import ScenarioImpact

        impact = ImpactRadiusReport(
            total_scenarios=1,
            regressed=0,
            improved=0,
            unchanged=0,
            changed_but_valid=1,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=100.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="CHANGED_BUT_VALID",
                    current_status="PASS",
                    output_changed=True,
                )
            ],
        )

        new_b = selective_accept(current_baseline, new_report, impact)
        # Should retain old t1
        assert new_b.tests["t1"].output_hash == "h1"

    def test_accepts_changed_when_allowed(self, current_baseline, new_report):
        from promptdrift.impact import ScenarioImpact

        impact = ImpactRadiusReport(
            total_scenarios=1,
            regressed=0,
            improved=0,
            unchanged=0,
            changed_but_valid=1,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=100.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="CHANGED_BUT_VALID",
                    current_status="PASS",
                    output_changed=True,
                )
            ],
        )

        new_b = selective_accept(current_baseline, new_report, impact, accept_changed=True)
        assert new_b.tests["t1"].output_hash != "h1"

    def test_selective_accept_by_id(self, current_baseline, new_report):
        from promptdrift.impact import ScenarioImpact

        impact = ImpactRadiusReport(
            total_scenarios=2,
            regressed=0,
            improved=0,
            unchanged=0,
            changed_but_valid=2,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=100.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="CHANGED_BUT_VALID",
                    current_status="PASS",
                    output_changed=True,
                ),
                ScenarioImpact(
                    scenario_id="t2",
                    classification="CHANGED_BUT_VALID",
                    current_status="PASS",
                    output_changed=True,
                ),
            ],
        )

        # We explicitly accept t1 but not t2
        new_b = selective_accept(current_baseline, new_report, impact, scenario_ids=["t1"])

        assert new_b.tests["t1"].output_hash != "h1"
        assert new_b.tests["t2"].output_hash == "h2"

    def test_preserves_metadata(self, current_baseline, new_report):
        from promptdrift.impact import ScenarioImpact

        impact = ImpactRadiusReport(
            total_scenarios=1,
            regressed=0,
            improved=0,
            unchanged=0,
            changed_but_valid=1,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=100.0,
            current_git_sha="new_sha",
            current_prompt_hash="new_prompt",
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="CHANGED_BUT_VALID",
                    current_status="PASS",
                    output_changed=True,
                )
            ],
        )

        assert current_baseline.prompt_hash == "old_prompt"

        new_b = selective_accept(current_baseline, new_report, impact, accept_changed=True)
        assert new_b.git_sha == "new_sha"
        assert new_b.prompt_hash == "new_prompt"

    def test_accept_changed_preserves_calibration_distribution_for_unchanged_and_retained_cases(
        self,
    ):
        import hashlib

        from promptdrift.impact import ScenarioImpact
        from promptdrift.models.baseline import BaselineDistribution
        from promptdrift.models.provenance import Provenance

        prov_t1 = Provenance(
            input_hash="in1",
            configuration_hash="cfg1",
            provider_hash="prov1",
            contract_hash="cont1",
            engine_version="0.4.0",
        )
        prov_t2 = Provenance(
            input_hash="in2",
            configuration_hash="cfg1",
            provider_hash="prov1",
            contract_hash="cont2",
            engine_version="0.4.0",
        )
        dist_t1 = BaselineDistribution(
            samples=10,
            pass_rates={"contains": 0.9},
            assertion_counts={"contains": {"pass": 9, "fail": 1}},
            behavioral_passes=9,
            behavioral_samples=10,
            output_hashes=[hashlib.sha256(b"unchanged1").hexdigest()],
        )
        dist_t2 = BaselineDistribution(
            samples=10,
            pass_rates={"contains": 1.0},
            assertion_counts={"contains": {"pass": 10, "fail": 0}},
            behavioral_passes=10,
            behavioral_samples=10,
            output_hashes=[hashlib.sha256(b"old2").hexdigest()],
        )
        dist_t3 = BaselineDistribution(
            samples=8,
            pass_rates={"contains": 1.0},
            assertion_counts={"contains": {"pass": 8, "fail": 0}},
            behavioral_passes=8,
            behavioral_samples=8,
            output_hashes=[hashlib.sha256(b"old3").hexdigest()],
        )
        baseline = Baseline(
            schema_version=3,
            promptdrift_version="0.4.0",
            generated_at="2026-01-01T00:00:00Z",
            provider={"type": "mock", "model": "test"},
            tests={
                "t1": BaselineTest(
                    output_hash=hashlib.sha256(b"unchanged1").hexdigest(),
                    provenance=prov_t1,
                    status="PASS",
                    assertions={"contains": True},
                    metrics={},
                    distribution=dist_t1,
                ),
                "t2": BaselineTest(
                    output_hash=hashlib.sha256(b"old2").hexdigest(),
                    provenance=prov_t2,
                    status="PASS",
                    assertions={"contains": True},
                    metrics={},
                    distribution=dist_t2,
                ),
                "t3": BaselineTest(
                    output_hash=hashlib.sha256(b"old3").hexdigest(),
                    provenance=prov_t1,
                    status="PASS",
                    assertions={"contains": True},
                    metrics={},
                    distribution=dist_t3,
                ),
            },
        )
        report = RegressionReport(
            provider="mock",
            model="test",
            tests=[
                TestRun(
                    test_id="t1",
                    provider="mock",
                    model="test",
                    input="in1",
                    output="unchanged1",
                    status="PASS",
                    provenance=prov_t1,
                    evaluations=[],
                    latency_ms=1.0,
                ),
                TestRun(
                    test_id="t2",
                    provider="mock",
                    model="test",
                    input="in2",
                    output="changed2",
                    status="PASS",
                    provenance=prov_t2,
                    evaluations=[],
                    latency_ms=1.0,
                ),
            ],
        )
        # Note: in real runs, evaluations match assertions; keep assertions empty or matching
        baseline.tests["t1"].assertions = {}
        baseline.tests["t2"].assertions = {}
        impact = ImpactRadiusReport(
            total_scenarios=3,
            regressed=0,
            improved=0,
            unchanged=1,
            changed_but_valid=1,
            new_scenarios=0,
            missing_scenarios=0,
            not_evaluated=1,
            impact_radius_percentage=33.3,
            scenarios=[
                ScenarioImpact(
                    scenario_id="t1",
                    classification="UNCHANGED",
                    current_status="PASS",
                    output_changed=False,
                ),
                ScenarioImpact(
                    scenario_id="t2",
                    classification="CHANGED_BUT_VALID",
                    current_status="PASS",
                    output_changed=True,
                ),
                ScenarioImpact(
                    scenario_id="t3",
                    classification="NOT_EVALUATED",
                    current_status="NOT_EVALUATED",
                    output_changed=False,
                ),
            ],
        )

        with pytest.raises(PromptDriftError, match="t2.*--samples"):
            selective_accept(baseline, report, impact, accept_changed=True)
        assert baseline.tests["t2"].distribution == dist_t2
        baseline.tests["t2"] = baseline.tests["t2"].model_copy(update={"distribution": None})
        updated = selective_accept(baseline, report, impact, accept_changed=True)
        # Unchanged t1 and not-evaluated t3 preserve their calibration distributions.
        assert updated.tests["t1"].distribution == dist_t1
        assert updated.tests["t3"].distribution == dist_t3
        # An uncalibrated case can still accept an unseen output.
        assert updated.tests["t2"].output_hash == hashlib.sha256(b"changed2").hexdigest()
        assert updated.tests["t2"].distribution is None

    def test_accept_leaves_unchanged_entries_intact_even_with_stale_calibration(self):
        import hashlib

        from promptdrift.impact import ScenarioImpact
        from promptdrift.models.baseline import BaselineDistribution
        from promptdrift.models.provenance import Provenance

        prov_old = Provenance(
            input_hash="in1",
            configuration_hash="cfg1",
            provider_hash="prov1",
            contract_hash="old_contract",
            engine_version="0.4.0",
        )
        prov_new = Provenance(
            input_hash="in1",
            configuration_hash="cfg1",
            provider_hash="prov1",
            contract_hash="new_contract",
            engine_version="0.4.0",
        )
        valid_dist = BaselineDistribution(
            samples=6,
            pass_rates={"contains": 1.0},
            assertion_counts={"contains": {"pass": 6, "fail": 0}},
            behavioral_passes=6,
            behavioral_samples=6,
            output_hashes=[hashlib.sha256(b"same").hexdigest()],
        )
        invalid_dist = BaselineDistribution(
            samples=6,
            pass_rates={},
            assertion_counts={},
            output_hashes=[hashlib.sha256(b"same").hexdigest()],
        )
        baseline = Baseline(
            schema_version=3,
            promptdrift_version="0.4.0",
            generated_at="2026-01-01T00:00:00Z",
            provider={"type": "mock", "model": "test"},
            tests={
                "contract_drifted": BaselineTest(
                    output_hash=hashlib.sha256(b"same").hexdigest(),
                    provenance=prov_old,
                    status="PASS",
                    assertions={},
                    metrics={},
                    distribution=valid_dist,
                ),
                "invalid_cal": BaselineTest(
                    output_hash=hashlib.sha256(b"same").hexdigest(),
                    provenance=prov_new,
                    status="PASS",
                    assertions={},
                    metrics={},
                    distribution=invalid_dist,
                ),
            },
        )
        report = RegressionReport(
            provider="mock",
            model="test",
            tests=[
                TestRun(
                    test_id="contract_drifted",
                    provider="mock",
                    model="test",
                    input="in1",
                    output="same",
                    status="PASS",
                    provenance=prov_new,
                    evaluations=[],
                    latency_ms=1.0,
                ),
                TestRun(
                    test_id="invalid_cal",
                    provider="mock",
                    model="test",
                    input="in1",
                    output="same",
                    status="PASS",
                    provenance=prov_new,
                    evaluations=[],
                    latency_ms=1.0,
                ),
            ],
        )
        impact = ImpactRadiusReport(
            total_scenarios=2,
            regressed=0,
            improved=0,
            unchanged=2,
            changed_but_valid=0,
            new_scenarios=0,
            missing_scenarios=0,
            impact_radius_percentage=0.0,
            scenarios=[
                ScenarioImpact(
                    scenario_id="contract_drifted",
                    classification="UNCHANGED",
                    current_status="PASS",
                    output_changed=False,
                ),
                ScenarioImpact(
                    scenario_id="invalid_cal",
                    classification="UNCHANGED",
                    current_status="PASS",
                    output_changed=False,
                ),
            ],
        )
        updated = selective_accept(baseline, report, impact, accept_changed=True)
        assert updated.tests["contract_drifted"] == baseline.tests["contract_drifted"]
        assert updated.tests["invalid_cal"] == baseline.tests["invalid_cal"]

    def test_cli_accept_changed_preserves_calibration_distribution(self, tmp_path, monkeypatch):
        import hashlib
        import json

        from typer.testing import CliRunner

        from promptdrift.cli import app
        from promptdrift.engine.baseline import load_baseline, write_baseline
        from promptdrift.engine.runner import run_suite
        from promptdrift.models import Config, RegressionReport
        from promptdrift.models.result import ModelResponse
        from promptdrift.providers.mock import MockProvider

        cfg = Config.model_validate(
            {
                "version": 2,
                "provider": {"type": "mock", "model": "echo"},
                "baseline": {"path": "promptdrift.baseline.json"},
                "tests": [
                    {
                        "id": "stable_case",
                        "prompt": "p1.txt",
                        "assertions": [{"type": "contains", "value": "alpha"}],
                    },
                    {
                        "id": "changed_case",
                        "prompt": "p2.txt",
                        "assertions": [{"type": "contains", "value": "beta"}],
                    },
                ],
            }
        )
        (tmp_path / "p1.txt").write_text("alpha", encoding="utf-8")
        (tmp_path / "p2.txt").write_text("beta", encoding="utf-8")
        cfg_path = tmp_path / "promptdrift.yaml"
        cfg_path.write_text(json.dumps(cfg.model_dump(mode="json")), encoding="utf-8")

        monkeypatch.setattr(
            MockProvider,
            "complete",
            lambda self, prompt, **kwargs: ModelResponse(
                output=prompt, latency_ms=1.0, model="echo", provider="mock"
            ),
        )
        runs_by_test = {"stable_case": [], "changed_case": []}
        for _ in range(5):
            r = run_suite(cfg, cfg_path)
            for t in r.tests:
                runs_by_test[t.test_id].append(t)
        # The alternate output was seen during calibration.
        runs_by_test["changed_case"][-1].output = "beta updated"
        primary = RegressionReport(
            provider="mock",
            model="echo",
            tests=[runs_by_test["stable_case"][0], runs_by_test["changed_case"][0]],
        )
        baseline_path = tmp_path / "promptdrift.baseline.json"
        write_baseline(
            baseline_path,
            primary,
            runs_by_test=runs_by_test,
            tests_by_id={t.id: t for t in cfg.tests},
        )

        # Now changed_case emits a new valid output, while stable_case stays unchanged
        monkeypatch.setattr(
            MockProvider,
            "complete",
            lambda self, prompt, **kwargs: ModelResponse(
                output="alpha" if "alpha" in prompt else "beta updated",
                latency_ms=1.0,
                model="echo",
                provider="mock",
            ),
        )
        result = CliRunner().invoke(app, ["accept", "-c", str(cfg_path), "--changed", "--force"])
        assert result.exit_code == 0, result.output
        updated = load_baseline(baseline_path)
        assert updated.tests["stable_case"].distribution is not None
        assert updated.tests["stable_case"].distribution.samples == 5
        assert updated.tests["stable_case"].distribution.behavioral_passes == 5
        assert (
            updated.tests["changed_case"].output_hash == hashlib.sha256(b"beta updated").hexdigest()
        )
        assert updated.tests["changed_case"].distribution.samples == 5
