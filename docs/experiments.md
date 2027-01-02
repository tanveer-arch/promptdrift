# Paired experiments

Use a paired experiment to compare two explicit provider configurations on the same
rendered scenario inputs and contracts. This is a single observation per arm, not a
statistical test, traffic router, or replacement for baseline calibration.

Create a normal suite configuration, then create a separate `experiment.yaml`:

```yaml
request_budget: 20
control:
  provider:
    type: mock
    model: control
candidate:
  provider:
    type: mock
    model: candidate
  defaults:
    temperature: 0
    max_output_tokens: 250
```

```bash
promptdrift experiment --config promptdrift.yaml --experiment experiment.yaml \
  --output promptdrift-experiment.json
```

Both arm provider configurations are required; the suite's provider is not executed.
If an arm omits defaults, it inherits the suite defaults; a supplied defaults block
is a complete override (omitted fields take the normal Defaults model values).
Existing provider types and resilience fields are supported, except arm-level
request budgets and concurrency above one. The positive experiment-wide
`request_budget` counts attempts across both arms, including retries.

YAML tests and promoted scenarios are resolved using the existing suite resolver.
All prompts are rendered once before execution. Pairs execute in scenario-ID order,
control then candidate, so the budget allocation is deterministic. A budget that
runs out midway produces explicit budget-exhausted results; later pairs remain in
the manifest rather than disappearing. An arm error does not prevent the other arm
from running if budget remains.

## Reading the manifest

The JSON contains a schema version, deterministic experiment and pair IDs,
scenario IDs, arm settings, per-arm provenance and attempts, execution status,
assertion transitions, and candidate-minus-control metric deltas. Repeated
observations with identical settings and inputs share IDs; measured latency and
other runtime observations can naturally differ. JSON key and pair ordering are
stable.

Assertion outcomes are aligned by contract position (zero-based) and type,
including implicit JSON format and threshold checks. WARN is between FAIL and
PASS. A pair may be:

- **unchanged**: no assertion outcome changed (not necessarily a pass);
- **improvement**: at least one improved and none regressed;
- **regression**: at least one regressed and none improved;
- **mixed**: both improvements and regressions;
- **failed**: an arm failed, returned no valid response, or exhausted the budget;
- **incomparable**: provenance or assertion identity does not match, or an arm
  reports unexpected provider/model identity.

Only comparable pairs have deltas. Missing token/cost metadata remains JSON
`null`, not zero; existing assertion semantics still apply when a contract
checks unavailable metrics. Latency is an observed provider-adapter value
and includes retries where the adapter measures them. Cost is the provider
adapter's estimate, not billing data.

Exit codes: 0 for unchanged/improved pairs, 1 for regression/mixed pairs, 2
for invalid configuration, 3 for failed/incomparable pairs (takes precedence
over regression). An unchanged pair can contain two failed assertions; inspect
both arm outcomes rather than using the experiment as a suite pass/fail gate.

## Privacy and scope

The manifest retains no raw prompts, model outputs, tool arguments, assertion
operands, or exception messages. It records provider/model labels, normalized
defaults and resilience settings, and hashes of endpoint, system prompt and
credential environment name rather than those raw values. Existing provenance
hashes describe inputs and contracts, and optional provider-reported hashes
are signals, not proof of drift. Hashes are not anonymization. Scenario IDs
and model labels should not contain confidential information; inspect manifests
before sharing them.

The manifest is written atomically to the selected output file. The command
does not modify baselines, calibration semantics, or SQLite history.
