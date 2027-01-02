# Configuration

PromptDrift is configured through a single `promptdrift.yaml` file. The schema is strict and versioned — unknown fields cause a validation error rather than being silently ignored.

## Full Annotated Example

```yaml
# Both 1 and 2 are supported; version 2 supports scenario libraries.
version: 2

# LLM provider configuration
provider:
  type: openai              # "openai" | "anthropic" | "ollama" | "mock"
  model: gpt-4.1-mini       # Model identifier
  api_key_env: OPENAI_API_KEY  # Environment variable name (OpenAI and Anthropic)
  base_url: null             # Override API endpoint (optional)
  resilience:                 # Shared provider resilience and request-budget settings
    max_retries: 0           # Retries after the first failed provider attempt (0-10)
    initial_backoff: 0.5     # Seconds before the first retry
    backoff_factor: 2.0      # Exponential backoff multiplier (>= 1.0)
    max_backoff: 10.0        # Upper bound for one retry delay in seconds
    timeout: 60.0            # Per-attempt timeout in seconds
    timeout_budget: null     # Optional cumulative timeout in seconds
    request_budget: null     # Optional total outbound attempt limit (including retries)
    concurrency: 1           # Maximum concurrent provider requests (1-20)

# Default parameters applied to every test
defaults:
  temperature: 0             # 0–2, lower = more deterministic
  max_output_tokens: 500     # Maximum tokens in the response

# Baseline configuration
baseline:
  path: promptdrift.baseline.json  # Relative to config file
  store_raw_output: false          # If true, store raw output in local SQLite

# Storage configuration (optional)
storage:
  busy_timeout_ms: 5000          # SQLite busy timeout in milliseconds (default: 5000)

# Failures are controlled by assertion severity and explicit thresholds.
# No semantic judge or embedding evaluator is enabled implicitly.

# Test cases
tests:
  - id: refund_request       # Unique identifier (alphanumeric, _, ., -)
    prompt: prompts/support.txt  # Jinja2 template path (relative to config)
    variables:               # Template variables
      policy: "Refunds are available within 30 days."
      question: "Can I get a refund for my order?"
    assertions:              # Behavioral contracts
      - type: contains
        value: "30 days"
      - type: not_contains
        value: guaranteed
        severity: warn       # "fail" (default) or "warn"
      - type: max_length
        value: 600
    thresholds:              # Performance thresholds
      latency_ms: 5000       # Number = failure threshold
      cost_usd:
        warn: 0.01           # Structured threshold
        fail: 0.05
```

## Field Reference

### Top Level

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `version` | `1` or `2` | No | `1` | Version 1 requires YAML tests; version 2 also supports promoted scenarios |
| `provider` | object | Yes | — | LLM provider configuration |
| `defaults` | object | No | See below | Default generation parameters |
| `baseline` | object | No | See below | Baseline file settings |
| `storage` | object | No | See below | Local SQLite storage settings for monitoring history |
| `ci` | object | No | Legacy defaults | Compatibility-only; customization is rejected, not silently ignored |
| `tests` | list | Usually | `[]` | Version 1 requires at least one; all run commands reject an empty resolved suite |
| `scenarios` | object | No | default project library | Version 2: `{file: .promptdrift/scenarios.json}`; explicitly configured missing files are errors |
| `project` | object | No | — | Optional `{name: my-project}` metadata |
| `sources` | object | No | — | Legacy prompt-source metadata; does not automatically create tests |
| `policy` | object | No | `{fail_on: [regression], warn_on: [], missing_tests: warn}` | PR-check policy; supports `missing_tests: warn` or `fail` while keeping `fail_on: [regression]` and `warn_on: []` |
| `evaluation` | object | No | — | Semantic evaluation is unimplemented; `semantic.enabled: true` is rejected |

### Provider

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `type` | string | Yes | — | `"openai"`, `"anthropic"`, `"ollama"`, or `"mock"` |
| `model` | string | No | `"mock"` | Model name or identifier |
| `api_key_env` | string | No | `null` | Environment variable holding the API key |
| `base_url` | string | No | `null` | Custom API endpoint URL |
| `system` | string | No | `null` | Anthropic only. Optional system prompt sent in the `system` field |
| `resilience` | object | No | See below | Shared retry, timeout, concurrency and request-budget settings |

### Provider Resilience & Request Budget

The legacy shorthand fields `timeout`, `max_retries`, `initial_backoff`, `backoff_factor`,
`max_backoff`, `timeout_budget`, `request_budget` and `concurrency` are also accepted directly
under `provider` and synchronize into `provider.resilience`. Existing configurations without
these fields keep their defaults.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `max_retries` | int | `0` | Retries after the first failed provider attempt (`0-10`) |
| `initial_backoff` | float | `0.5` | Seconds before the first retry (`> 0`) |
| `backoff_factor` | float | `2.0` | Exponential backoff multiplier (`>= 1.0`) |
| `max_backoff` | float | `10.0` | Maximum delay for one retry in seconds (`> 0`) |
| `timeout` | float | `60.0` | Per-attempt timeout in seconds (`> 0`) |
| `timeout_budget` | float or null | `null` | Optional cumulative timeout in seconds (`> 0`) |
| `request_budget` | int or null | `null` | Optional maximum number of outbound provider attempts, including retries (`> 0`) |
| `concurrency` | int | `1` | Maximum concurrent provider requests (`1-20`) |

`provider.resilience.request_budget` counts **every** outbound provider request: the first
attempt, every retry attempt, every test case in a suite run, and every monitoring sample.
Retries and concurrent work share the same budget, so neither can bypass it.

- When `test`, `check`, `diff`, `baseline` or `report` runs a suite, the planned test requests
  are checked against the remaining budget before the provider is called. `baseline --samples N`
  reuses one budget across all calibration runs.
- `monitor --samples N` checks all `cases × samples` planned requests against the remaining
  budget before probing, and all samples and retries share that single budget.
- Every attempt atomically reserves one unit before the request is sent. Once the budget is
  exhausted, no further provider request is made, including during retry backoff.
- Exhaustion raises `ProviderBudgetExceededError`, reports exit code `3`, and prints an
  actionable message with the limit and the fix (raise `request_budget` or reduce tests,
  samples or `max_retries`). Only `monitor --json` emits a JSON error object with the same
  safe message. Other commands (including `test --json`) print errors as text.
- Leaving `request_budget` unset (`null`) preserves the previous unlimited behavior.

### Defaults

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `temperature` | float | `0` | Sampling temperature (0–2) |
| `max_output_tokens` | int | `500` | Maximum output token count |

### Storage

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `busy_timeout_ms` | int | `5000` | SQLite busy timeout in milliseconds (`>= 0`) |

PromptDrift uses project-local SQLite storage for monitoring history (`.promptdrift/history.sqlite3`).
SQLite Write-Ahead Logging (WAL) mode is enabled automatically on writable connections, allowing
concurrent readers to query history without blocking concurrent monitoring runs from saving reports.

The `storage.busy_timeout_ms` setting configures the maximum time in milliseconds SQLite will wait
when encountering a locked or busy database before raising an actionable `PromptDriftError`.

Example:

```yaml
storage:
  busy_timeout_ms: 10000
```

Existing configuration files without a `storage` section remain fully backward-compatible and
default to 5000 milliseconds.

### Test Case

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `id` | string | Yes | — | Unique test identifier |
| `prompt` | string | One of `prompt` or `prompt_text` | — | Path to the Jinja2 prompt template; mutually exclusive with `prompt_text` |
| `prompt_text` | string | One of `prompt` or `prompt_text` | — | Inline Jinja2 prompt template; mutually exclusive with `prompt` |
| `variables` | dict | No | `{}` | Key-value pairs passed to the template |
| `request_envelope` | object | No | — | Declared `system`, `tools` and `retrieval_context` for provenance hashing only; see [baselines](baselines.md#request-envelopes) |
| `assertions` | list | No | `[]` | Deterministic behavioral contracts |
| `stream` | boolean | No | inherited | Enable streaming execution and Time-to-First-Token (TTFT) metrics; defaults to `provider.stream` (or automatically enabled if `max_ttft_ms` contract is declared) |
| `thresholds` | dict | No | `{}` | `latency_ms`, `max_ttft_ms`, and `cost_usd` limits; unknown cost cannot satisfy a limit |
| `output` | object | No | `{format: text}` | `format: json` adds a JSON-validity contract |
| `evaluators` | list | No | `[]` | Nonempty lists are rejected; semantic/judge evaluators are not implemented |

Exactly one of `prompt` or `prompt_text` must be provided for each test. Inline templates use the
same variable rendering and provenance hashing as file-backed prompts.

### Assertion

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `type` | string | Yes | — | Assertion type (see [Assertions](assertions.md)) |
| `value` | any | Depends | — | Expected value (not required for `json_valid` or tool assertions) |
| `schema` | dict | `json_schema` and `tool_arguments_schema` | — | JSON Schema object |
| `name` | string | `tool_called`, `tool_arguments_schema` | type name | Human-readable label in reports; the tool name for these assertions. `no_tool_called` forbids `name`. |
| `severity` | string | No | `"fail"` | `"fail"` or `"warn"` |

## Path Resolution

All paths in the configuration (`prompt`, `baseline.path`, `scenarios.file`) are resolved **relative to the config file**, not the working directory. Absolute paths are used as-is.

## Validation

PromptDrift uses Pydantic models with `extra="forbid"`. Unknown fields cause validation errors. Regex syntax, numeric assertion limits and JSON schemas are validated before provider calls. JSON schema references must be local fragments (`#...`); remote resource retrieval is disabled.

The old `ci` defaults (`fail_on: [assertion_failure]`, `warn_on: [semantic_change, latency_regression]`) are accepted only for compatibility, **not a configurable engine policy**. Use `severity: warn` or `severity: fail` and explicit numeric thresholds instead. The defaults never enable semantic evaluation or automatic latency-delta failure.

Request budgets are enforced per run and per command. They limit the number of outbound provider attempts, not dollar cost; use explicit `thresholds.cost_usd` limits for cost checks.

Monitoring uses these same contracts plus CLI `--samples`/`--no-history`; it does not introduce a competing configuration file. See [monitoring](monitoring.md).

## JUnit XML Reports

PromptDrift can export evaluation results in JUnit XML format for integration
with CI test reporting tools.

Use the `--junit-xml` option with either the `test` or `check` command:

```bash
promptdrift test --junit-xml test-results.xml
```

```bash
promptdrift check --junit-xml test-results.xml
```

You can also specify a custom output location:

```bash
promptdrift check --config promptdrift.yaml --junit-xml reports/test-results.xml
```

Parent directories are created automatically when they do not exist.

Each PromptDrift test is represented as a JUnit testcase. Execution times
are reported in seconds. Failed assertions include their diagnostic reason,
expected value, and actual value in the `<failure>` element.

Warnings are represented as passing testcases, with their diagnostic reasons
included in `<system-out>`. This allows CI platforms to display warnings
without treating them as test failures.

The XML report is written before the CLI returns its failure exit code,
so CI workflows can still collect test results when evaluations fail.