"""Tests for configuration loading and validation."""

from pathlib import Path

import pytest

from promptdrift.config import load_config
from promptdrift.errors import ConfigError


class TestConfigLoading:
    def test_loads_valid_minimal_config(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n  - id: hello\n    prompt: hello.txt\n"
        )
        config, config_path = load_config(path)
        assert config.provider.type == "mock"
        assert config.version == 1
        assert len(config.tests) == 1

    def test_loads_config_with_inline_prompt_text(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            'version: 1\nprovider: {type: mock}\ntests:\n  - id: hello\n    prompt_text: "Hello world"\n'
        )
        config, _ = load_config(path)
        assert config.tests[0].prompt is None
        assert config.tests[0].prompt_text == "Hello world"

    def test_loads_full_config(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider:\n  type: openai\n  model: gpt-4.1-mini\n  api_key_env: MY_KEY\n"
            "defaults:\n  temperature: 0.5\n  max_output_tokens: 200\n"
            "baseline:\n  path: my-baseline.json\n  store_raw_output: true\n"
            "tests:\n  - id: test1\n    prompt: p.txt\n    assertions:\n      - {type: contains, value: hello}\n"
        )
        config, _ = load_config(path)
        assert config.provider.model == "gpt-4.1-mini"
        assert config.defaults.temperature == 0.5
        assert config.defaults.max_output_tokens == 200
        assert config.baseline.path == "my-baseline.json"
        assert config.baseline.store_raw_output is True

    def test_applies_defaults(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n  - id: hello\n    prompt: p.txt\n"
        )
        config, _ = load_config(path)
        assert config.defaults.temperature == 0
        assert config.defaults.max_output_tokens == 500
        assert config.baseline.path == "promptdrift.baseline.json"


class TestConfigValidation:
    def test_rejects_unknown_fields(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text("version: 1\nprovider: {type: mock}\ntests: []\nunknown: true\n")
        with pytest.raises(ConfigError, match="unknown"):
            load_config(path)

    def test_rejects_duplicate_test_ids(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "tests:\n  - id: same\n    prompt: a.txt\n  - id: same\n    prompt: b.txt\n"
        )
        with pytest.raises(ConfigError, match="unique"):
            load_config(path)

    def test_rejects_empty_test_list(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text("version: 1\nprovider: {type: mock}\ntests: []\n")
        with pytest.raises(ConfigError):
            load_config(path)

    def test_rejects_invalid_provider_type(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: notaprovider}\ntests:\n  - id: a\n    prompt: a.txt\n"
        )
        with pytest.raises(ConfigError):
            load_config(path)

    def test_rejects_temperature_out_of_range(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ndefaults: {temperature: 5}\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        with pytest.raises(ConfigError):
            load_config(path)

    def test_rejects_unimplemented_evaluator(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n"
            "  - id: hello\n    prompt: hello.txt\n"
            "    evaluators: [{type: semantic_similarity, threshold: 0.9}]\n"
        )
        with pytest.raises(ConfigError, match="not available"):
            load_config(path)

    def test_rejects_invalid_test_id_format(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n  - id: 'has spaces'\n    prompt: a.txt\n"
        )
        with pytest.raises(ConfigError):
            load_config(path)

    def test_rejects_both_prompt_and_prompt_text(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            'version: 1\nprovider: {type: mock}\ntests:\n  - id: hello\n    prompt: p.txt\n    prompt_text: "Hello"\n'
        )
        with pytest.raises(ConfigError, match="Exactly one"):
            load_config(path)

    def test_rejects_neither_prompt_nor_prompt_text(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text("version: 1\nprovider: {type: mock}\ntests:\n  - id: hello\n")
        with pytest.raises(ConfigError, match="Exactly one"):
            load_config(path)

    @pytest.mark.parametrize(
        ("assertion_type", "expected_message"),
        [
            ("contains_all", "non-empty list of strings"),
            ("contains_any", "non-empty list of strings"),
            ("not_contains", "scalar value, not a collection"),
        ],
    )
    def test_rejects_empty_list_assertions(self, tmp_path, assertion_type, expected_message):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n"
            "  - id: hello\n    prompt: hello.txt\n"
            f"    assertions:\n      - {{type: {assertion_type}, value: []}}\n"
        )
        with pytest.raises(ConfigError, match=expected_message):
            load_config(path)

    @pytest.mark.parametrize("raw_value", ["[forbidden]", "{a: b}"])
    def test_rejects_collection_not_contains_assertion(self, tmp_path, raw_value):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n"
            "  - id: hello\n    prompt: hello.txt\n"
            f"    assertions:\n      - {{type: not_contains, value: {raw_value}}}\n"
        )
        with pytest.raises(ConfigError, match="not_contains assertions require a scalar value"):
            load_config(path)


class TestConfigErrors:
    def test_missing_file(self, tmp_path):
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "nonexistent.yaml")

    def test_invalid_yaml(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(": :\n  - [broken: yaml\n")
        with pytest.raises(ConfigError, match="Invalid YAML"):
            load_config(path)

    def test_non_mapping_yaml(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text("- just\n- a\n- list\n")
        with pytest.raises(ConfigError, match="mapping"):
            load_config(path)


class TestPathResolution:
    def test_resolves_relative_paths(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n  - id: a\n    prompt: prompts/test.txt\n"
        )
        config, config_path = load_config(path)
        resolved = config.resolve_path(config_path, "prompts/test.txt")
        assert resolved == tmp_path / "prompts" / "test.txt"

    def test_absolute_paths_unchanged(self, tmp_path):
        abs_path_str = Path(tmp_path.anchor, "abs", "path.txt").as_posix()
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            f"version: 1\nprovider: {{type: mock}}\ntests:\n  - id: a\n    prompt: {abs_path_str}\n"
        )
        config, config_path = load_config(path)
        resolved = config.resolve_path(config_path, abs_path_str)
        assert resolved == Path(abs_path_str)


class TestStorageConfig:
    def test_storage_defaults_when_omitted(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\ntests:\n  - id: a\n    prompt: a.txt\n"
        )
        config, _ = load_config(path)
        assert config.storage.busy_timeout_ms == 5000

    def test_storage_accepts_custom_busy_timeout(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "storage:\n  busy_timeout_ms: 10000\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        config, _ = load_config(path)
        assert config.storage.busy_timeout_ms == 10000

    def test_storage_accepts_zero_busy_timeout(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "storage:\n  busy_timeout_ms: 0\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        config, _ = load_config(path)
        assert config.storage.busy_timeout_ms == 0

    def test_storage_rejects_negative_busy_timeout(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "storage:\n  busy_timeout_ms: -1\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        with pytest.raises(ConfigError, match="greater than or equal to 0"):
            load_config(path)

    def test_storage_rejects_unknown_fields(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "storage:\n  busy_timeout_ms: 5000\n  extra_field: true\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        with pytest.raises(ConfigError, match="extra_field"):
            load_config(path)


class TestPolicyConfig:
    def test_policy_defaults_missing_tests_to_warn(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "policy:\n  fail_on: [regression]\n  warn_on: []\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        config, _ = load_config(path)
        assert config.policy is not None
        assert config.policy.missing_tests == "warn"

    @pytest.mark.parametrize("setting", ["warn", "fail"])
    def test_policy_accepts_missing_tests_values(self, tmp_path, setting):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            f"policy:\n  missing_tests: {setting}\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        config, _ = load_config(path)
        assert config.policy is not None
        assert config.policy.missing_tests == setting

    def test_policy_rejects_invalid_missing_tests_value(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "policy:\n  missing_tests: ignore\n"
            "tests:\n  - id: a\n    prompt: a.txt\n"
        )
        with pytest.raises(ConfigError, match="missing_tests"):
            load_config(path)


class TestAffixAssertionsConfig:
    def test_loads_starts_with_and_ends_with_from_yaml(self, tmp_path):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            "tests:\n  - id: greeting\n    prompt: p.txt\n    assertions:\n"
            "      - {type: starts_with, value: 'Hello, '}\n"
            "      - {type: ends_with, value: 123, severity: warn, name: suffix_code}\n"
        )
        config, _ = load_config(path)
        assertions = config.tests[0].assertions
        assert [a.type for a in assertions] == ["starts_with", "ends_with"]
        assert assertions[0].value == "Hello, "
        assert assertions[1].value == 123
        assert assertions[1].severity == "warn"
        assert assertions[1].label == "suffix_code"

    @pytest.mark.parametrize(
        "yaml_assertion",
        [
            "{type: starts_with}",
            "{type: starts_with, value: null}",
            "{type: ends_with, value: [a, b]}",
            "{type: starts_with, value: Yes}",
        ],
    )
    def test_rejects_invalid_affix_assertion_yaml(self, tmp_path, yaml_assertion):
        path = tmp_path / "promptdrift.yaml"
        path.write_text(
            "version: 1\nprovider: {type: mock}\n"
            f"tests:\n  - id: a\n    prompt: a.txt\n    assertions:\n      - {yaml_assertion}\n"
        )
        with pytest.raises(ConfigError):
            load_config(path)
