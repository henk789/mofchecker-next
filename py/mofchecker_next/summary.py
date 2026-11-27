"""Aggregate statistics over per-structure results."""

from __future__ import annotations

import json
from collections import Counter
from typing import Sequence

from mofchecker_next.descriptors import EQEQ_METRICS
from mofchecker_next.profiles import DEFAULT_MODE, profile_manifest, resolve_profile
from mofchecker_next.results import (
    composite_error_fields,
    has_composite_schema_error,
    is_valid,
    profile_for_result,
)

SCHEMA_ERROR = "result composite fields/profile do not match registry"
NON_DESCRIPTOR_BOOLEANS = {"valid", "profile_provisional"}
STATUS_VALUES = ("pass", "fail", "valid", "invalid", "indeterminate")


def summarize_results(results: Sequence[dict]) -> dict:
    validity = [is_valid(result) for result in results]
    summary = {
        **_identity(results),
        **_counts(results, validity),
        "descriptor_true_rate": _descriptor_true_rates(results),
        "numeric_descriptor_summary": _numeric_summaries(results),
        **_error_statistics(results),
        "status_counts": _status_counts(results),
        "errors": _error_records(results),
    }
    if not isinstance(summary["resolved_profile"], list) and not isinstance(summary["mode"], list):
        summary.update(_profile_details(results, summary["mode"]))
    return summary


def _single_or_list(values: set):
    ordered = sorted(values)
    return ordered[0] if len(ordered) == 1 else ordered


def _identity(results) -> dict:
    return {
        "mode": _single_or_list({r.get("mode", DEFAULT_MODE) for r in results}),
        "resolved_profile": _single_or_list({r.get("resolved_profile", profile_for_result(r).id) for r in results}),
        "profile_provisional": _single_or_list(
            {r.get("profile_provisional", profile_for_result(r).provisional) for r in results}
        ),
    }


def _has_error(result: dict) -> bool:
    return bool(result.get("error") or has_composite_schema_error(result) or composite_error_fields(result))


def _counts(results, validity) -> dict:
    n = len(results)
    n_valid = sum(value is True for value in validity)
    n_invalid = sum(value is False for value in validity)
    n_scored = n_valid + n_invalid
    return {
        "n_structures": n,
        "n_requested": n,
        "n_errors": sum(_has_error(result) for result in results),
        "n_scored": n_scored,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "n_indeterminate": sum(value is None for value in validity),
        "valid_rate": n_valid / n_scored if n_scored else 0.0,
        "valid_rate_incl_errors": n_valid / n if n else 0.0,
        "unconditional_valid_rate": n_valid / n if n else 0.0,
    }


def _descriptor_true_rates(results) -> dict[str, float]:
    names = sorted({
        key for result in results for key, value in result.items()
        if isinstance(value, bool) and key not in NON_DESCRIPTOR_BOOLEANS
    })
    rates = {}
    for name in names:
        values = [result[name] for result in results if isinstance(result.get(name), bool)]
        rates[name] = sum(values) / len(values)
    return rates


def _numeric_summaries(results) -> dict:
    summaries = {}
    for name in EQEQ_METRICS:
        values = [
            float(result[name]) for result in results
            if isinstance(result.get(name), (int, float)) and not isinstance(result.get(name), bool)
        ]
        if values:
            summaries[name] = {"n": len(values), "min": min(values), "mean": sum(values) / len(values), "max": max(values)}
    return summaries


def _error_messages(result: dict) -> dict[str, str]:
    messages = dict(result.get("errors", {}))
    if result.get("error"):
        messages["__structure__"] = result["error"]
    if has_composite_schema_error(result):
        messages["__composite_schema__"] = SCHEMA_ERROR
    return messages


def _error_statistics(results) -> dict:
    per_descriptor: Counter = Counter()
    categories: Counter = Counter()
    for result in results:
        per_descriptor.update(result.get("errors", {}).keys())
        if has_composite_schema_error(result):
            per_descriptor["__composite_schema__"] += 1
        for key, message in _error_messages(result).items():
            categories["CompositeSchemaError" if key == "__composite_schema__" else message.split(":", 1)[0]] += 1
    return {
        "descriptor_error_counts": dict(per_descriptor),
        "error_categories": dict(categories),
        "n_descriptor_errors": sum(per_descriptor.values()),
    }


def _status_counts(results) -> dict:
    names = sorted({
        key for result in results for key, value in result.items()
        if key.endswith("_status") and isinstance(value, str)
    })
    counts = {}
    for name in names:
        observed = Counter(result.get(name) for result in results)
        counts[name] = {status: observed[status] for status in STATUS_VALUES if observed[status]}
    return counts


def _error_records(results) -> dict:
    records = {}
    for position, result in enumerate(results):
        messages = _error_messages(result)
        if messages:
            key = str(result.get("index", position))
            records[key] = {"id": result.get("id", key), "errors": messages}
    return records


def _distinct_json(results, key: str) -> list:
    return [json.loads(value) for value in sorted({json.dumps(r.get(key, {}), sort_keys=True) for r in results})]


def _profile_details(results, mode: str) -> dict:
    profile = resolve_profile(mode)
    return {
        "composite_name": profile.composite_name,
        "composite_problem_flags": list(profile.problem_flags),
        "composite_presence_flags": list(profile.presence_flags),
        "manifest": profile_manifest(mode),
        "input_protocols": _distinct_json(results, "input_protocol"),
        "evaluation_settings": _distinct_json(results, "evaluation_settings"),
    }
