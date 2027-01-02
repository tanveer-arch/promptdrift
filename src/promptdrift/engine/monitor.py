"""Repeated full-suite probes and conservative, evidence-based drift triage.

This observes behavior under fingerprinted inputs. It cannot prove a vendor
changed model weights, distinguish every source of randomness, or attest that
an application's code/retrieval/environment remained unchanged.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from promptdrift.engine.baseline import (
    MIN_CALIBRATED_BASELINE_SAMPLES,
    MIN_CALIBRATED_MONITOR_SAMPLES,
    OPERATIONAL_ASSERTIONS,
    calculate_fisher_exact_less,
    calculate_newcombe_wilson_interval,
    calculate_wilson_interval,
    has_behavioral_failure,
    has_operational_failure,
    load_baseline,
    resolve_calibrated_probe_stats,
)
from promptdrift.engine.provenance import ENVELOPE_COMPONENTS, digest, fingerprint, with_response
from promptdrift.engine.runner import evaluate_response, evaluation_status
from promptdrift.engine.suite import resolve_suite
from promptdrift.errors import ConfigError, ProviderBudgetExceededError, ProviderError
from promptdrift.models import BaselineTest, Config, TestCase
from promptdrift.models.monitor import Diagnosis, MonitorCase, MonitorReport, SampleResult
from promptdrift.models.provenance import Provenance
from promptdrift.models.result import ModelResponse
from promptdrift.providers import RequestBudget, create_provider
from promptdrift.providers.resilience import REQUEST_BUDGET_REMEDY
from promptdrift.storage.snapshots import save_snapshot, snapshot_from_report
from promptdrift.templates import render_prompt, render_prompt_text


def _diagnose(
    old: BaselineTest | None,
    current: Provenance,
    *,
    samples: int,
    failures: int,
    behavioral_failures: int,
    errors: int,
    changes: int,
    warnings: int,
    response_signals: set[str],
    operational_failures: int = 0,
    behavioral_assertion_names: set[str] | None = None,
    operational_assertion_names: set[str] | None = None,
    warn_assertion_names: set[str] | None = None,
    legacy_behavioral_aliases: set[str] | None = None,
    ambiguous_assertion_names: set[str] | None = None,
    strict_identifier_mapping: bool = False,
) -> tuple[Diagnosis, str, list[str]]:
    """Triage monitoring evidence using a consistent diagnosis-priority policy.

    Diagnosis priority when provider errors and behavioral evaluations co-occur:
    1. If zero probes completed (``completed_samples <= 0``), provider errors or lack
       of observations prevent behavioral attribution (``provider_error`` or
       ``insufficient_evidence``).
    2. Input/configuration/contract/provider provenance mismatches and missing,
       legacy, or unhealthy baselines prevent model-only drift claims; if provider
       errors also occurred, ``provider_error`` is returned with all evidence.
    3. When baseline provenance matches and enough completed probes exist to
       establish statistically significant behavioral degradation (or >=2 completed
       probes with 100% behavioral failure on an uncalibrated baseline),
       ``observed_model_drift`` takes precedence so provider errors never mask
       confirmed drift; provider-error details remain in ``evidence`` and case
       ``status="ERROR"`` / ``exit_code=3`` retain error precedence.
    4. Otherwise, any provider errors return ``provider_error`` with completed-probe
       statistics preserved in ``evidence``.
    """
    completed_samples = max(0, samples - errors)
    probe_passes = max(0, completed_samples - behavioral_failures)
    evidence = [
        f"{completed_samples}/{samples} probes completed; {failures} failed contracts; {changes} changed outputs."
    ]
    evidence.extend(sorted(response_signals))
    changed_fields = []
    if old and old.provenance:
        for field, label in (
            ("input_hash", "prompt_changed"),
            ("configuration_hash", "configuration_changed"),
            ("provider_hash", "provider_changed"),
            ("contract_hash", "contract_changed"),
        ):
            if getattr(old.provenance, field) != getattr(current, field):
                changed_fields.append(label)
                evidence.append(f"{field} differs from the accepted baseline.")
        # Envelope components are part of the request, so they triage as prompt_changed.
        before, after = old.provenance.envelope_hashes, current.envelope_hashes
        if (before is None) != (after is None):
            changed_fields.append("prompt_changed")
            evidence.append(
                f"request_envelope was {'added' if before is None else 'removed'} "
                "since the accepted baseline."
            )
        elif before is not None and after is not None:
            for component in ENVELOPE_COMPONENTS:
                if (
                    component == "uncaptured"
                    and component not in before
                    and (after.get(component) is None or after.get(component) == digest([]))
                ):
                    continue
                if before.get(component) != after.get(component):
                    changed_fields.append("prompt_changed")
                    evidence.append(
                        f"request_envelope.{component} differs from the accepted baseline."
                    )

    def _append_provider_error_evidence() -> None:
        if completed_samples == 0:
            evidence.append("0 completed probes available for behavioral evaluation.")
            return
        completed_pass_rate = probe_passes / completed_samples
        completed_lower_ci, completed_upper_ci = calculate_wilson_interval(
            probe_passes, completed_samples, confidence=0.95
        )
        evidence.append(
            f"Completed behavioral probes: {probe_passes}/{completed_samples} "
            f"({completed_pass_rate:.1%}), 95% Wilson CI [{completed_lower_ci:.1%}, {completed_upper_ci:.1%}]; "
            f"{errors}/{samples} probes had provider errors."
        )
        if completed_samples < MIN_CALIBRATED_MONITOR_SAMPLES:
            evidence.append(
                f"Completed monitoring sample count ({completed_samples}) is below minimum "
                f"({MIN_CALIBRATED_MONITOR_SAMPLES}) for statistical inference."
            )

    def _provider_error_result() -> tuple[Diagnosis, str, list[str]]:
        return (
            "provider_error",
            "Provider probes failed; do not interpret availability or malformed responses as model drift.",
            evidence,
        )

    if errors:
        _append_provider_error_evidence()

    if completed_samples <= 0:
        if errors:
            return _provider_error_result()
        evidence.append("No completed probes available for behavioral evaluation.")
        return (
            "insufficient_evidence",
            "No completed monitoring probes were available to evaluate behavior.",
            evidence,
        )
    if old is None:
        if errors:
            return _provider_error_result()
        return "new_test", "No accepted baseline exists for this case.", evidence
    if changed_fields:
        if errors:
            return _provider_error_result()
        return (
            changed_fields[0],
            "Monitored inputs/settings changed; model-only attribution is not justified. Review all evidence.",
            evidence,
        )
    if old.provenance is None:
        if errors:
            return _provider_error_result()
        return (
            "insufficient_evidence",
            "Legacy baseline has no per-case provenance. Review and recreate it before attributing drift.",
            evidence,
        )
    if old.provenance.engine_version != current.engine_version:
        if errors:
            return _provider_error_result()
        return (
            "insufficient_evidence",
            "PromptDrift version changed; review evaluator compatibility before attributing drift.",
            evidence,
        )
    if old.status != "PASS" or not all(old.assertions.values()):
        if errors:
            return _provider_error_result()
        return (
            "insufficient_evidence",
            "The accepted case was not healthy; a new regression cannot be established.",
            evidence,
        )
    evidence.append(
        "Rendered input, generation settings, configured provider, contracts and PromptDrift version match the baseline."
    )
    if old and old.distribution is not None:
        dist = old.distribution
        base_passes, base_total, dist_issue = resolve_calibrated_probe_stats(
            dist,
            behavioral_assertion_names=behavioral_assertion_names,
            operational_assertion_names=operational_assertion_names,
            warn_assertion_names=warn_assertion_names,
            legacy_behavioral_aliases=legacy_behavioral_aliases,
            ambiguous_assertion_names=ambiguous_assertion_names,
            strict_identifier_mapping=strict_identifier_mapping,
        )
        if dist_issue is not None or base_passes is None or base_total is None:
            evidence.append(
                f"Calibrated reference distribution is incomplete or incompatible: {dist_issue}."
            )
            if errors:
                return _provider_error_result()
            if behavioral_failures > 0 or failures or warnings:
                return (
                    "insufficient_evidence",
                    "Calibrated baseline distribution is incomplete or incompatible; cannot establish behavioral drift.",
                    evidence,
                )
        else:
            lower_ci, upper_ci = calculate_wilson_interval(base_passes, base_total, confidence=0.95)
            probe_pass_rate = probe_passes / completed_samples
            probe_lower_ci, probe_upper_ci = calculate_wilson_interval(
                probe_passes, completed_samples, confidence=0.95
            )
            evidence.append(
                f"Calibrated reference distribution ({base_total} baseline samples): "
                f"baseline probe pass rate {base_passes}/{base_total} ({base_passes / base_total:.1%}), "
                f"95% Wilson CI [{lower_ci:.1%}, {upper_ci:.1%}]; "
                f"probe pass rate {probe_passes}/{completed_samples} ({probe_pass_rate:.1%}), "
                f"95% Wilson CI [{probe_lower_ci:.1%}, {probe_upper_ci:.1%}]."
            )
            if behavioral_failures > 0:
                if (
                    base_total < MIN_CALIBRATED_BASELINE_SAMPLES
                    or completed_samples < MIN_CALIBRATED_MONITOR_SAMPLES
                ):
                    evidence.append(
                        f"Calibrated comparison requires at least {MIN_CALIBRATED_BASELINE_SAMPLES} baseline samples "
                        f"and {MIN_CALIBRATED_MONITOR_SAMPLES} completed monitoring samples "
                        f"(observed {base_total} baseline, {completed_samples} completed monitoring)."
                    )
                    if errors:
                        return _provider_error_result()
                    return (
                        "insufficient_evidence",
                        "Sample size is too small for calibrated statistical drift detection.",
                        evidence,
                    )

                diff_lower, diff_upper = calculate_newcombe_wilson_interval(
                    base_passes, base_total, probe_passes, completed_samples, confidence=0.95
                )
                p_value = calculate_fisher_exact_less(
                    probe_passes, completed_samples, base_passes, base_total
                )
                evidence.append(
                    "Two-proportion comparison: pass-rate difference 95% Newcombe-Wilson CI "
                    f"[{diff_lower:+.1%}, {diff_upper:+.1%}], Fisher one-sided p={p_value:.4f}."
                )
                # Consistent with 95% two-sided confidence intervals (one-sided alpha = 0.025).
                if p_value <= 0.025 and diff_lower > 0:
                    if errors:
                        return (
                            "observed_model_drift",
                            "Probe pass rate dropped significantly below calibrated baseline distribution confidence interval despite concurrent provider errors.",
                            evidence,
                        )
                    return (
                        "observed_model_drift",
                        "Probe pass rate dropped significantly below calibrated baseline distribution confidence interval.",
                        evidence,
                    )
                if errors:
                    return _provider_error_result()
                if operational_failures > 0 or failures > behavioral_failures:
                    return (
                        "insufficient_evidence",
                        "Operational limits failed while behavioral pass rate remained within calibrated expectations.",
                        evidence,
                    )
                if probe_passes == 0:
                    return (
                        "insufficient_evidence",
                        "All monitoring probes failed, but sample size is insufficient to confirm sustained drift relative to the calibrated baseline.",
                        evidence,
                    )
                if diff_lower > 0:
                    return (
                        "stochastic_behavior",
                        "Repeated probes show elevated behavioral failures relative to the calibrated baseline, but evidence is not statistically conclusive for sustained drift.",
                        evidence,
                    )
                return (
                    "stable",
                    "Probe contract pass rate is within expected variance of calibrated baseline distribution.",
                    evidence,
                )
            if errors:
                return _provider_error_result()

    if behavioral_failures == completed_samples and completed_samples >= 2:
        if errors:
            return (
                "observed_model_drift",
                "Repeated behavioral failures across completed probes under unchanged monitored inputs despite concurrent provider errors.",
                evidence,
            )
        return (
            "observed_model_drift",
            "Repeated behavioral failures under unchanged monitored inputs. This is evidence of drift, not proof of a vendor model update.",
            evidence,
        )
    if errors:
        return _provider_error_result()
    if 0 < behavioral_failures < completed_samples:
        return (
            "stochastic_behavior",
            "Repeated probes disagree on behavioral contracts; investigate variability, not a confirmed model update.",
            evidence,
        )
    if failures or warnings:
        return (
            "insufficient_evidence",
            "Contract or operational limits failed; evidence does not establish repeated behavioral drift.",
            evidence,
        )
    if changes:
        return (
            "output_changed",
            "Output changed while contracts still pass; text differences alone are not regressions.",
            evidence,
        )
    return "stable", "All probes passed and output hashes match the baseline.", evidence


def _probe_sample(
    provider, prompt: str, active: Config, test: TestCase | None = None
) -> ModelResponse | None:
    try:
        should_stream = bool(
            (test and test.stream)
            or (test and test.stream is None and active.provider.stream)
            or (test and any(a.type == "max_ttft_ms" for a in test.assertions))
            or (test and ("max_ttft_ms" in test.thresholds or "ttft_ms" in test.thresholds))
            or (test is None and active.provider.stream)
        )
        if should_stream:
            return provider.complete_stream(
                prompt,
                temperature=active.defaults.temperature,
                max_output_tokens=active.defaults.max_output_tokens,
            )
        return provider.complete(
            prompt,
            temperature=active.defaults.temperature,
            max_output_tokens=active.defaults.max_output_tokens,
        )
    except ProviderBudgetExceededError:
        raise
    except ProviderError:
        return None


async def _aprobe_sample(
    provider, prompt: str, active: Config, test: TestCase | None = None
) -> ModelResponse | None:
    try:
        should_stream = bool(
            (test and test.stream)
            or (test and test.stream is None and active.provider.stream)
            or (test and any(a.type == "max_ttft_ms" for a in test.assertions))
            or (test and ("max_ttft_ms" in test.thresholds or "ttft_ms" in test.thresholds))
            or (test is None and active.provider.stream)
        )
        if should_stream:
            return await provider.acomplete_stream(
                prompt,
                temperature=active.defaults.temperature,
                max_output_tokens=active.defaults.max_output_tokens,
            )
        return await provider.acomplete(
            prompt,
            temperature=active.defaults.temperature,
            max_output_tokens=active.defaults.max_output_tokens,
        )
    except ProviderBudgetExceededError:
        raise
    except ProviderError:
        return None


async def _acollect_monitor_responses(
    prepared: list[tuple[TestCase, str, Provenance]],
    samples: int,
    provider,
    active: Config,
) -> list[list[ModelResponse | None]]:
    import asyncio

    concurrency = active.provider.resilience.concurrency
    sem = asyncio.Semaphore(concurrency)

    async def _bounded_probe(test: TestCase, prompt: str) -> ModelResponse | None:
        async with sem:
            return await _aprobe_sample(provider, prompt, active, test=test)

    flat_tasks = [
        _bounded_probe(test, prompt) for test, prompt, _ in prepared for _ in range(samples)
    ]
    flat_results = await asyncio.gather(*flat_tasks)
    return [list(flat_results[i * samples : (i + 1) * samples]) for i in range(len(prepared))]


def _collect_monitor_responses(
    prepared: list[tuple[TestCase, str, Provenance]],
    samples: int,
    provider,
    active: Config,
) -> list[list[ModelResponse | None]]:
    planned_requests = len(prepared) * samples
    concurrency = active.provider.resilience.concurrency
    if concurrency <= 1 or planned_requests <= 1:
        return [
            [_probe_sample(provider, prompt, active, test=test) for _ in range(samples)]
            for test, prompt, _ in prepared
        ]

    from promptdrift.providers.resilience import run_async_sync

    return run_async_sync(lambda: _acollect_monitor_responses(prepared, samples, provider, active))


def monitor_suite(
    config: Config,
    config_path: Path,
    *,
    samples: int = 3,
    persist_snapshot: bool = True,
) -> MonitorReport:
    if not 1 <= samples <= 20:
        raise ConfigError("samples must be between 1 and 20")
    # Preflight the entire suite before spending any provider calls.
    baseline_path = config.resolve_path(config_path, config.baseline.path)
    baseline = load_baseline(baseline_path)
    active, _ = resolve_suite(config, config_path)
    prepared: list[tuple[TestCase, str, Provenance]] = []
    for test in active.tests:
        if test.prompt_text is not None:
            prompt = render_prompt_text(test.prompt_text, test.variables)
        else:
            assert test.prompt is not None
            prompt = render_prompt(active.resolve_path(config_path, test.prompt), test.variables)
        prepared.append((test, prompt, fingerprint(active, test, prompt)))

    request_budget = active.provider.resilience.request_budget
    planned_requests = len(prepared) * samples
    budget = RequestBudget(request_budget) if request_budget is not None else None
    if budget is not None and budget.remaining is not None:
        if planned_requests > budget.remaining:
            raise ProviderBudgetExceededError(
                f"Planned requests ({planned_requests}) exceed request budget "
                f"({budget.remaining}). {REQUEST_BUDGET_REMEDY}"
            )

    provider = (
        create_provider(active.provider, budget=budget)
        if budget is not None
        else create_provider(active.provider)
    )
    all_responses = _collect_monitor_responses(prepared, samples, provider, active)
    results = []
    for (test, prompt, provenance), test_responses in zip(prepared, all_responses, strict=True):
        old = baseline.tests.get(test.id)
        failures = behavioral_failures = operational_failures = errors = changes = warnings = 0
        signals: set[str] = set()
        observed_output_hash: str | None = None
        observed_assertions: dict[str, bool] = {}
        observed_metrics: dict[str, float | int | None] = {}
        observed_provenance: Provenance | None = None
        samples_detail: list[SampleResult] = []
        behavioral_names: set[str] = set()
        declared_operational_names: set[str] = set(test.thresholds)
        warn_names: set[str] = set()
        for assertion in test.assertions:
            if assertion.type in OPERATIONAL_ASSERTIONS:
                declared_operational_names.add(assertion.label)
            elif assertion.severity == "warn":
                warn_names.add(assertion.label)
            else:
                behavioral_names.add(assertion.label)
        if test.output.format == "json":
            behavioral_names.add("output.format")

        # Unique type-based aliases allow legacy assertion_counts keyed by Assertion.type
        # (when Assertion.name was set) to reconstruct without colliding across severities.
        type_counts: dict[str, int] = {}
        for assertion in test.assertions:
            type_counts[assertion.type] = type_counts.get(assertion.type, 0) + 1
        all_labels = {assertion.label for assertion in test.assertions} | set(test.thresholds)
        if test.output.format == "json":
            all_labels.add("output.format")
        legacy_behavioral_aliases: set[str] = set()
        for assertion in test.assertions:
            if (
                assertion.type not in OPERATIONAL_ASSERTIONS
                and assertion.severity == "fail"
                and assertion.name is not None
                and type_counts.get(assertion.type, 0) == 1
                and assertion.type not in all_labels
            ):
                legacy_behavioral_aliases.add(assertion.type)

        for sample_index, response in enumerate(test_responses, start=1):
            if response is None:
                errors += 1
                samples_detail.append(
                    SampleResult(
                        index=sample_index,
                        status="ERROR",
                        output_hash=None,
                        latency_ms=None,
                        failed_assertions=[],
                    )
                )
                continue
            evaluations = evaluate_response(test, response)
            status = evaluation_status(evaluations)
            failures += status == "FAIL"
            warnings += status == "WARN"
            behavioral_failures += has_behavioral_failure(evaluations, test)
            operational_failures += has_operational_failure(evaluations, test)
            observed = with_response(provenance, response)
            observed_output_hash = hashlib.sha256(response.output.encode()).hexdigest()
            failed_assertions = [
                evaluation.assertion for evaluation in evaluations if not evaluation.passed
            ]
            samples_detail.append(
                SampleResult(
                    index=sample_index,
                    status=status,
                    output_hash=observed_output_hash,
                    latency_ms=response.latency_ms,
                    failed_assertions=failed_assertions,
                )
            )
            observed_assertions = {
                evaluation.assertion: evaluation.passed for evaluation in evaluations
            }
            observed_metrics = {
                "latency_ms": response.latency_ms,
                "ttft_ms": response.ttft_ms,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "estimated_cost_usd": response.estimated_cost_usd,
            }
            observed_provenance = observed
            if old:
                if old.distribution is not None and old.distribution.output_hashes:
                    changes += observed_output_hash not in old.distribution.output_hashes
                else:
                    changes += observed_output_hash != old.output_hash
                if old.provenance:
                    for field in ("response_model_hash", "system_fingerprint_hash"):
                        before, after = getattr(old.provenance, field), getattr(observed, field)
                        if before and after and before != after:
                            signals.add(
                                f"Provider-reported {field} changed (supporting signal only)."
                            )
                        elif bool(before) != bool(after):
                            signals.add(
                                f"Provider-reported {field} is unavailable on one side; no equality claim is possible."
                            )
        ambiguous_names = (
            (behavioral_names & declared_operational_names)
            | (behavioral_names & warn_names)
            | (declared_operational_names & warn_names)
        )
        # Also reject cases where a legacy assertion_counts snapshot records both
        # Assertion.label and its fallback Assertion.type alias simultaneously.
        if old and old.distribution is not None and old.distribution.behavioral_passes is None:
            present_keys = set(old.distribution.assertion_counts)
            for assertion in test.assertions:
                if (
                    assertion.name is not None
                    and assertion.type in legacy_behavioral_aliases
                    and assertion.label in present_keys
                    and assertion.type in present_keys
                ):
                    ambiguous_names.add(assertion.type)
        diagnosis, summary, evidence = _diagnose(
            old,
            provenance,
            samples=samples,
            failures=failures,
            behavioral_failures=behavioral_failures,
            errors=errors,
            changes=changes,
            warnings=warnings,
            response_signals=signals,
            operational_failures=operational_failures,
            behavioral_assertion_names=behavioral_names,
            operational_assertion_names=declared_operational_names,
            warn_assertion_names=warn_names,
            legacy_behavioral_aliases=legacy_behavioral_aliases,
            ambiguous_assertion_names=ambiguous_names,
            strict_identifier_mapping=True,
        )
        status = (
            "ERROR"
            if errors
            else "FAIL"
            if failures and diagnosis != "stable"
            else "WARN"
            if warnings
            or diagnosis
            in {
                "new_test",
                "insufficient_evidence",
                "prompt_changed",
                "configuration_changed",
                "contract_changed",
                "provider_changed",
            }
            else "PASS"
        )
        results.append(
            MonitorCase(
                test_id=test.id,
                status=status,
                diagnosis=diagnosis,
                summary=summary,
                samples=samples,
                failures=failures,
                provider_errors=errors,
                output_changes=changes,
                evidence=evidence,
                output_hash=observed_output_hash,
                assertions=observed_assertions,
                metrics=observed_metrics,
                provenance=observed_provenance,
                samples_detail=samples_detail,
            )
        )
    for missing in sorted(set(baseline.tests) - {test.id for test in active.tests}):
        results.append(
            MonitorCase(
                test_id=missing,
                status="WARN",
                diagnosis="insufficient_evidence",
                samples=0,
                summary="Accepted case is absent from the active suite; monitoring coverage was removed.",
                samples_detail=[],
            )
        )
    report = MonitorReport(
        provider=active.provider.type,
        model=active.provider.model,
        samples=samples,
        baseline_path=str(baseline_path),
        tests=results,
    )
    if persist_snapshot:
        save_snapshot(
            snapshot_from_report(
                report,
                active,
                [test.id for test in active.tests],
                source="monitor",
            ),
            config_path,
        )
    return report
