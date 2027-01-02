"""Integration tests for streaming runner execution and baseline generation."""

import yaml

from promptdrift.config import load_config
from promptdrift.engine.baseline import baseline_from_report
from promptdrift.engine.runner import run_suite


def test_runner_executes_streaming_test_and_records_ttft(tmp_path):
    prompt_file = tmp_path / "prompts" / "greeting.txt"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text("Hello streaming world!")

    config_path = tmp_path / "promptdrift.yaml"
    config_data = {
        "version": 1,
        "provider": {"type": "mock", "model": "mock-stream"},
        "tests": [
            {
                "id": "test-stream-explicit",
                "prompt": "prompts/greeting.txt",
                "stream": True,
                "assertions": [
                    {"type": "contains", "value": "Hello"},
                    {"type": "max_ttft_ms", "value": 1000.0},
                ],
            },
            {
                "id": "test-stream-by-assertion",
                "prompt": "prompts/greeting.txt",
                "assertions": [
                    {"type": "max_ttft_ms", "value": 1000.0},
                ],
            },
        ],
    }
    config_path.write_text(yaml.safe_dump(config_data))

    config, _ = load_config(config_path)
    report = run_suite(config, config_path)

    assert len(report.tests) == 2
    for run in report.tests:
        assert run.status == "PASS"
        assert run.output == "Hello streaming world!"
        assert run.ttft_ms is not None
        assert run.ttft_ms >= 0.0

    baseline = baseline_from_report(report)
    assert "test-stream-explicit" in baseline.tests
    assert baseline.tests["test-stream-explicit"].metrics.get("ttft_ms") is not None


def test_runner_streaming_threshold_evaluation(tmp_path):
    prompt_file = tmp_path / "prompts" / "test.txt"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text("Threshold prompt test")

    config_path = tmp_path / "promptdrift.yaml"
    config_data = {
        "version": 1,
        "provider": {"type": "mock", "model": "mock-stream"},
        "tests": [
            {
                "id": "test-ttft-threshold",
                "prompt": "prompts/test.txt",
                "stream": True,
                "thresholds": {
                    "max_ttft_ms": 1000.0,
                },
            },
        ],
    }
    config_path.write_text(yaml.safe_dump(config_data))

    config, _ = load_config(config_path)
    report = run_suite(config, config_path)

    assert len(report.tests) == 1
    run = report.tests[0]
    assert run.status == "PASS"
    assert run.ttft_ms is not None


def test_monitor_suite_streaming_ttft(tmp_path):
    from promptdrift.engine.monitor import monitor_suite

    prompt_file = tmp_path / "prompts" / "query.txt"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text("Monitor streaming prompt")

    config_path = tmp_path / "promptdrift.yaml"
    config_data = {
        "version": 1,
        "provider": {"type": "mock", "model": "mock-stream", "stream": True},
        "tests": [
            {
                "id": "test-monitor-stream",
                "prompt": "prompts/query.txt",
                "assertions": [
                    {"type": "max_ttft_ms", "value": 1000.0},
                ],
            },
        ],
    }
    config_path.write_text(yaml.safe_dump(config_data))

    config, _ = load_config(config_path)
    report = run_suite(config, config_path)
    baseline = baseline_from_report(report)
    baseline_file = tmp_path / "promptdrift.baseline.json"
    baseline_file.write_text(baseline.model_dump_json())

    mon_report = monitor_suite(config, config_path, samples=2, persist_snapshot=False)
    assert len(mon_report.tests) == 1
    case = mon_report.tests[0]
    assert case.status == "PASS"
    assert case.metrics.get("ttft_ms") is not None


def test_runner_streaming_request_budget_and_history_privacy(tmp_path):
    import json
    import sqlite3

    import pytest

    from promptdrift.errors import ProviderBudgetExceededError
    from promptdrift.providers import create_provider
    from promptdrift.providers.resilience import RequestBudget
    from promptdrift.storage.sqlite import record_report

    prompt_file = tmp_path / "prompts" / "stream_budget.txt"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text("Chunked test output stream for privacy audit")

    # 1. Verify budget deduction: 1 stream call = 1 budget unit, matching non-streaming
    budget = RequestBudget(5)
    config_data = {
        "version": 1,
        "provider": {
            "type": "mock",
            "model": "mock-stream",
            "stream": True,
            "resilience": {"request_budget": 5},
        },
        "tests": [
            {
                "id": "stream-test-budget-1",
                "prompt": "prompts/stream_budget.txt",
                "stream": True,
                "assertions": [
                    {"type": "max_ttft_ms", "value": 1000.0},
                ],
            }
        ],
    }
    config_path = tmp_path / "promptdrift.yaml"
    config_path.write_text(yaml.safe_dump(config_data))

    config, _ = load_config(config_path)
    provider = create_provider(config.provider, budget=budget)
    assert budget.used == 0
    assert budget.remaining == 5

    # Run complete_stream directly with budget
    resp = provider.complete_stream("Direct test stream", temperature=0.0, max_output_tokens=50)
    assert resp.ttft_ms is not None
    assert budget.used == 1
    assert budget.remaining == 4

    # Non-streaming complete also uses 1 unit
    provider.complete("Direct non-stream", temperature=0.0, max_output_tokens=50)
    assert budget.used == 2
    assert budget.remaining == 3

    # 2. Run through run_suite with a configured request_budget
    report = run_suite(config, config_path)
    assert len(report.tests) == 1
    run = report.tests[0]
    assert run.status == "PASS"
    assert run.output == "Chunked test output stream for privacy audit"
    assert run.ttft_ms is not None

    # 3. Assert budget exhaustion in runner path
    exhaust_config_data = {
        "version": 1,
        "provider": {
            "type": "mock",
            "model": "mock-stream",
            "resilience": {"request_budget": 1},
        },
        "tests": [
            {
                "id": "stream-test-exceed-1",
                "prompt": "prompts/stream_budget.txt",
                "stream": True,
            },
            {
                "id": "stream-test-exceed-2",
                "prompt": "prompts/stream_budget.txt",
                "stream": True,
            },
        ],
    }
    exhaust_config_path = tmp_path / "promptdrift_exhaust.yaml"
    exhaust_config_path.write_text(yaml.safe_dump(exhaust_config_data))
    exhaust_config, _ = load_config(exhaust_config_path)
    with pytest.raises(ProviderBudgetExceededError):
        run_suite(exhaust_config, exhaust_config_path)

    # 4. Verify History Privacy Boundary:
    # Run streaming suite through history store and verify zero intermediate chunk leakage
    db_path = tmp_path / "history.sqlite3"
    record_report(report, db_path, store_raw_output=True)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT report_json FROM runs")
        row = cursor.fetchone()
        assert row is not None
        stored_data = json.loads(row[0])
        stored_test = stored_data["tests"][0]

        # Only the reassembled final output and ttft_ms are persisted
        assert stored_test["output"] == "Chunked test output stream for privacy audit"
        assert stored_test["ttft_ms"] is not None
        assert "chunk" not in stored_test
        assert "chunks" not in stored_test
        assert "intermediate" not in stored_test

        # Verify raw chunk text is nowhere else in sqlite tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [t[0] for t in cursor.fetchall()]
        assert "chunks" not in tables
        assert "stream_chunks" not in tables
