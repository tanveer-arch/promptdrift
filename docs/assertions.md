# Assertions

Assertions are deterministic behavioral contracts that define what the LLM output **must** or **must not** do. Unlike cosmetic diffs, assertions only fail when a meaningful behavioral requirement is violated.

Every assertion accepts an optional `severity` field: `"fail"` (default, blocks CI) or `"warn"` (reported but non-blocking).

## Text Assertions

### `exact_match`

Passes only if the output is **character-for-character identical** to the expected value.
Expected values are converted to strings before comparison . For example, an unquoted numeric value such as `42` matches the output `"42"`. Matching remains case-sensitive and whitespace-sensitive.

```yaml
- type: exact_match
  value: "Yes, you qualify for a refund."
```
```yaml
- type: exact_match
  value: 42
```

**Use case:** Deterministic outputs where exact phrasing is required (e.g., status codes, fixed responses).

### `contains`

Passes if the expected string appears **anywhere** in the output.

```yaml
- type: contains
  value: "30 days"
```

**Use case:** Ensuring key information is present regardless of how the model phrases the rest.

### `not_contains`

Passes if the forbidden value does **not** appear anywhere in the output. `value` must be a single scalar value (converted to a string before comparison); collections such as lists (including `[]`) and mappings are rejected during configuration validation.

```yaml
- type: not_contains
  value: "guaranteed"
  severity: warn
```

**Use case:** Preventing the model from making promises, mentioning competitors, or using banned terms.

### `contains_all`

Passes if **every** string in the list appears somewhere in the output. The failure reason names the first missing string.

```yaml
- type: contains_all
  value: [refund, 30 days, policy]
```

**Use case:** Requiring several key terms without writing one `contains` assertion per term.

### `contains_any`

Passes if **at least one** string in the list appears somewhere in the output.

```yaml
- type: contains_any
  value: [contact us, support team, representative]
```

**Use case:** Accepting any of several synonyms without resorting to a regex alternation.

Both require a non-empty list of strings as `value` and match case-sensitively, like `contains`. Empty lists are rejected during configuration validation.

### `starts_with`

Passes if the output begins with the expected prefix string (case-sensitive).

```yaml
- type: starts_with
  value: "Assistant: "
```

**Use case:** Enforcing structured conversational prefixes, greetings, or opening delimiters (e.g., `"<json>"`, `"Hello, "`).

### `ends_with`

Passes if the output ends with the expected suffix string (case-sensitive).

```yaml
- type: ends_with
  value: "."
```

**Use case:** Ensuring outputs terminate cleanly with required punctuation, trailing newlines (`"\n"`), or closing markers (`"```"`).

## Pattern Assertions

### `regex`

Passes if the output matches the given regular expression pattern.

```yaml
- type: regex
  value: "\\d{1,3}\\.\\d{1,2}%"
  name: percentage_format
```

**Use case:** Validating structured patterns like percentages, dates, phone numbers, or IDs.

### `not_regex`

Passes if the output does **not** match the regular expression pattern.

```yaml
- type: not_regex
  value: "(?i)\\b(sorry|apologize|unfortunately)\\b"
  name: no_hedging
```

**Use case:** Banning patterns of language like hedging, email addresses, or internal IDs.

## JSON Assertions

### `json_valid`

Passes if the output is parseable as valid JSON. No `value` is required.

```yaml
- type: json_valid
```

**Use case:** Ensuring structured outputs are valid JSON before checking their contents.

### `json_schema`

Passes if the output is valid JSON **and** conforms to the given [JSON Schema](https://json-schema.org/).

```yaml
- type: json_schema
  name: support_json
  schema:
    type: object
    required:
      - answer
      - confidence
    properties:
      answer:
        type: string
      confidence:
        type: number
        minimum: 0
        maximum: 1
```

**Use case:** Validating structured LLM responses — required fields, types, enums, nested objects.

## Tool-Calling Assertions

These assertions run against the provider-normalized tool calls on a response, so
they work identically for OpenAI, Anthropic, and the mock provider.

### `tool_called`

Passes when the model calls at least one tool with the specified name. Multiple
tool calls are supported.

```yaml
- type: tool_called
  name: lookup_order
```

### `tool_arguments_schema`

Passes when the named tool is called and **every** call to it has arguments that
conform to the provided [JSON Schema](https://json-schema.org/). The assertion
fails if the tool is not called. Arguments may be provider-native objects or JSON
strings; malformed JSON and non-object payloads fail the assertion.

```yaml
- type: tool_arguments_schema
  name: lookup_order
  schema:
    type: object
    required: [order_id]
    properties:
      order_id: {type: string}
```

The failure reason names the tool, the failing schema keyword, and the **schema**
path — never the argument values or the argument's own keys.

### `no_tool_called`

Passes only when the model emits no tool calls.

```yaml
- type: no_tool_called
```

A tool-only response has an empty `output`. Baseline output-hash comparison
therefore sees the empty string, so a change from one tool to another is only
caught by explicit tool assertions; pair tool-only prompts with a named
`tool_called` or `tool_arguments_schema` contract. Reserve `no_tool_called` for
prompts that must not call any tool.

Evaluation results name the tool and the failing schema keyword/path. SQLite run
history suppresses raw prompts/outputs and evaluation values by default, and
response tool arguments are never copied into stored reports. Baselines and
snapshots persist only assertion identifiers and pass/fail outcomes, and
monitoring history stores only failed assertion identifiers — never argument
payload values or argument keys.

These assertions evaluate tool calls returned by the provider. Tool definitions in
`request_envelope` are used for provenance hashing only and are not currently
sent to providers, so until outbound tool dispatch is supported, tool-call
contracts are exercised with mock or fixture-backed responses.

## Length Assertions

### `min_length`

Passes if the output has **at least** this many characters.

```yaml
- type: min_length
  value: 50
```

**Use case:** Ensuring the model produces a substantive response, not a terse one-liner.

### `max_length`

Passes if the output has **at most** this many characters.

```yaml
- type: max_length
  value: 600
```

**Use case:** Preventing verbose outputs that exceed UI constraints or context windows.

## Performance Assertions

### `max_tokens`

Passes if the provider-reported output token count is at most this limit. Missing usage fails the check at the configured severity; word counts are not silently substituted for tokens.

```yaml
- type: max_tokens
  value: 150
```

### `latency_ms`

Passes if the provider response time is at or below the limit in milliseconds.

```yaml
- type: latency_ms
  value: 3000
  tolerance_percent: 15
```

### `cost_usd`

Passes if an available estimated cost is at or below the limit. OpenAI-compatible responses do not currently supply a priced cost estimate, so `cost_usd` cannot pass for them: unknown is not zero. Mock/Ollama report zero external API cost, not total infrastructure cost.

```yaml
- type: cost_usd
  value: 0.05
  severity: warn
  tolerance_percent: 10
```

Regex syntax and numeric limits are validated when loading configuration. JSON schemas may use local fragment references only (`#...`); evaluation never retrieves remote schemas. `output.format: json` on a test is also enforced as a JSON-validity contract.

## Severity Levels

| Severity | CI behavior | Report |
| --- | --- | --- |
| `fail` (default) | Exit code 1, blocks merge | Shown as ❌ |
| `warn` | Exit code 0 | Shown as ⚠️ |

## Combining Assertions

A test case can have any number of assertions. All are evaluated independently — one failure does not prevent the others from running.

```yaml
assertions:
  - type: json_valid
  - type: json_schema
    schema: { type: object, required: [answer] }
  - type: max_length
    value: 1000
  - type: not_contains
    value: "internal_id"
    severity: warn
```
