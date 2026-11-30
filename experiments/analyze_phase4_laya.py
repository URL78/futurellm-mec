"""Validate and consolidate the Phase 4 LAYA run with its paired baselines.

This is an artifact-only analysis: it never launches a simulator or model. Large
task and time-series CSVs are streamed row by row. Outputs are written to a new
directory under ``experiments/results/phase4``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE4_ROOT = PROJECT_ROOT / "experiments" / "results" / "phase4"
BASELINE_POLICIES = ("RandomAgent", "RoundRobinAgent", "GreedyAgent")
POLICIES = ("LAYAAgent", *BASELINE_POLICIES)
TRACES = ("stable", "variable", "transition")
LOADS = (0.10, 0.40, 0.70, 0.85)
SEEDS_REGULAR = (42, 43, 44)
SEEDS_STRESS = (42, 43)
BASELINE_FILES = (
    "episode_summary.json", "task_metrics.csv", "resource_metrics.csv",
    "timeseries_metrics.csv", "run_metadata.json",
)
LAYA_FILES = (*BASELINE_FILES, "laya_decisions.csv", "laya_agent_summary.json")
RESOURCE_NAMES = ("local", "edge_1", "edge_2", "edge_3", "edge_4")
COMPLETED_OUTCOMES = {"completed_on_time", "completed_late"}
OUTCOME_FIELDS = {
    "completed_on_time": "completed_on_time_tasks",
    "completed_late": "completed_late_tasks",
    "expired_while_waiting": "expired_while_waiting_tasks",
    "rejected": "rejected_tasks",
    "residual_waiting": "residual_waiting_tasks",
    "residual_in_service": "residual_in_service_tasks",
}
PERFORMANCE_METRICS = (
    "completion_ratio", "deadline_miss_ratio", "rejection_ratio",
    "waiting_expiration_ratio", "residual_ratio", "throughput_per_second",
    "throughput_per_minute", "mean_completed_response_ms", "p95_completed_response_ms",
)
RECOVERY_CSV_ROWS = {
    "episode_metrics.csv": 132,
    "paired_comparisons.csv": 99,
    "paired_summary.csv": 36,
    "stratified_summary.csv": 48,
    "destination_analysis.csv": 660,
    "decision_overhead.csv": 132,
}
RECOVERY_PLOTS = (
    "plots/completion_ratio_by_trace_load.svg",
    "plots/deadline_miss_ratio_by_trace_load.svg",
    "plots/throughput_by_trace_load.svg",
    "plots/p95_latency_by_trace_load.svg",
    "plots/paired_deadline_miss_by_trace_load.svg",
    "plots/paired_completion_by_trace_load.svg",
    "plots/paired_p95_by_trace_load.svg",
    "plots/laya_destinations_by_trace_load.svg",
    "plots/resource_cpu_utilization.svg",
)


class AnalysisError(RuntimeError):
    """Raised when an input artifact or required matrix validation fails."""


def expected_configurations() -> set[tuple[str, float, int]]:
    expected = {("stable", .10, seed) for seed in SEEDS_REGULAR}
    expected.update((trace, .10, seed) for trace in ("variable", "transition")
                    for seed in SEEDS_REGULAR)
    for load in (.40, .70):
        expected.update((trace, load, seed) for trace in TRACES for seed in SEEDS_REGULAR)
    expected.update((trace, .85, seed) for trace in TRACES for seed in SEEDS_STRESS)
    return expected


def configuration_key(record: dict) -> tuple[str, float, int]:
    return (str(record["trace_label"]), round(float(record["target_load"]), 2),
            int(record["seed"]))


def policy_key(record: dict, policy: str) -> tuple[str, float, int, str]:
    return (*configuration_key(record), policy)


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def _close(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-7)


def percentile(values: Iterable[float], q: float) -> float | None:
    """NumPy-compatible linear/Type-7 percentile, without retaining extra data."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values: Iterable[float]) -> dict[str, float | int | None]:
    items = [float(value) for value in values]
    return {
        "count": len(items),
        "mean": statistics.fmean(items) if items else None,
        "median": percentile(items, 50),
        "p95": percentile(items, 95),
        "std_sample": statistics.stdev(items) if len(items) > 1 else None,
        "min": min(items) if items else None,
        "max": max(items) if items else None,
    }


def parse_bool(value: Any) -> bool | None:
    if value is True or str(value).strip().lower() in ("true", "1"):
        return True
    if value is False or str(value).strip().lower() in ("false", "0"):
        return False
    if value is None or str(value).strip() == "":
        return None
    raise AnalysisError(f"Cannot parse boolean value {value!r}")


def normalize_destination(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "")
    aliases = {"local": "local", "edge1": "edge_1", "edge_1": "edge_1",
               "edge2": "edge_2", "edge_2": "edge_2", "edge3": "edge_3",
               "edge_3": "edge_3", "edge4": "edge_4", "edge_4": "edge_4"}
    normalized = aliases.get(text)
    if normalized is None:
        raise AnalysisError(f"Unknown destination label {value!r}")
    return normalized


def portable_artifact_path(value: str | Path, phase4_root: Path = PHASE4_ROOT) -> Path:
    """Resolve native paths or the known historical Windows Phase 4 prefix."""
    original = str(value)
    native = Path(original)
    if native.exists():
        return native.resolve()
    normalized = original.replace("\\", "/")
    prefix = "E:/futurellm-mec/experiments/results/phase4/"
    if normalized.casefold().startswith(prefix.casefold()):
        target = phase4_root / Path(normalized[len(prefix):])
    else:
        target = Path(normalized)
        if not target.is_absolute():
            target = phase4_root / target
    target = target.resolve()
    if not target.exists():
        raise FileNotFoundError(f"Missing artifact path {original!r}; resolved to {str(target)!r}")
    return target


def discover_baseline_manifests(phase4_root: Path) -> list[Path]:
    manifests = sorted(path for path in phase4_root.rglob("experiment_matrix.json")
                       if "consolidated" not in path.parts and "laya_matrix" not in path.parts)
    if len(manifests) != 5:
        raise AnalysisError(f"Expected five Phase 4 baseline manifests, found {len(manifests)}")
    return manifests


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AnalysisError(f"Could not parse JSON {path}: {exc}") from exc


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_output_directory(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = parent / f"laya-comparison-{stamp}"
    path.mkdir(exist_ok=False)
    return path


def _load_stage_validation(manifest_path: Path) -> tuple[Path, dict]:
    candidates = sorted(manifest_path.parent.glob("stage_*_validation.json"))
    if len(candidates) != 1:
        raise AnalysisError(f"Expected one stage validation JSON beside {manifest_path}; found {candidates}")
    path = candidates[0]
    validation = read_json(path)
    stage = path.name.removesuffix("_validation.json").split("_")[1].upper()
    if stage == "A":
        passed = all(validation.get(key) is True for key in (
            "all_accounting_consistent", "all_expected_episode_files_present",
            "task_attributes_and_provenance_identical_across_algorithms"))
    elif stage in ("B", "C", "D"):
        passed = all(validation.get(key) is True for key in (
            "all_expected_episode_files_present", "all_lifecycle_accounting_consistent",
            "round_robin_edge_actions_only", "schedule_hash_equal_across_algorithms_per_trace_seed",
            "summary_task_resource_timeseries_reconciliation",
            "task_attributes_and_trace_provenance_equal_across_algorithms_per_trace_seed",
            "timeseries_rows_equal_actual_steps", "trace_load_horizon_drain_and_timestep_match"))
    else:
        passed = validation.get("all_run_checks_pass") is True and validation.get("exact_matrix") is True
    if not passed:
        raise AnalysisError(f"Persisted stage validation is not PASS: {path}")
    return path, validation


def load_baseline_records(phase4_root: Path) -> tuple[list[dict], list[dict]]:
    records: list[dict] = []
    input_files: list[dict] = []
    manifests = discover_baseline_manifests(phase4_root)
    for manifest_path in manifests:
        manifest = read_json(manifest_path)
        if manifest.get("status") != "completed":
            raise AnalysisError(f"Baseline manifest is not completed: {manifest_path}")
        validation_path, _ = _load_stage_validation(manifest_path)
        input_files.extend(file_descriptor(p) for p in (manifest_path, validation_path))
        for row in manifest.get("runs", []):
            if row.get("algorithm") not in BASELINE_POLICIES:
                raise AnalysisError(f"Unexpected baseline policy in {manifest_path}: {row.get('algorithm')}")
            artifact = portable_artifact_path(row["artifact_directory"], phase4_root)
            metadata = read_json(artifact / "run_metadata.json")
            enriched = dict(row)
            enriched.update({"artifact_directory": str(artifact), "metadata": metadata,
                             "stage": manifest_path.parent.name})
            records.append(enriched)
    if len(records) != 99:
        raise AnalysisError(f"Expected 99 baseline records, found {len(records)}")
    keys = [policy_key(record, record["algorithm"]) for record in records]
    if len(set(keys)) != len(keys):
        raise AnalysisError("Duplicate baseline trace/load/seed/policy configuration")
    expected = {(trace, load, seed, policy) for trace, load, seed in expected_configurations()
                for policy in BASELINE_POLICIES}
    missing, extra = expected - set(keys), set(keys) - expected
    if missing or extra:
        raise AnalysisError(f"Baseline matrix mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    return records, input_files


def file_descriptor(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size_bytes": stat.st_size,
            "sha256": sha256_file(path)}


def check_required_files(directory: Path, names: tuple[str, ...], identity: str) -> dict[str, Path]:
    result = {name: directory / name for name in names}
    missing = [str(path) for path in result.values() if not path.is_file()]
    if missing:
        raise AnalysisError(f"{identity}: missing required artifacts: {missing}")
    return result


def _counter_task_csv(path: Path) -> dict:
    seen_ids: set[str] = set()
    outcomes: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    attempted: Counter[str] = Counter()
    rejected_by_destination: Counter[str] = Counter()
    missed = completed_rows = 0
    response_times: list[float] = []
    decision_wall_times: list[float] = []
    decision_latency_by_task: dict[str, float] = {}
    rows = 0
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"task_id", "outcome", "accepted", "destination", "attempted_destination",
                    "response_time_ms", "deadline_missed"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise AnalysisError(f"Unexpected task CSV schema in {path}: {reader.fieldnames}")
        for row in reader:
            rows += 1
            task_id = str(row["task_id"])
            if task_id in seen_ids:
                raise AnalysisError(f"Duplicate task_id {task_id} in {path}")
            seen_ids.add(task_id)
            outcome = (row.get("outcome") or "").strip()
            if not outcome:
                raise AnalysisError(f"Missing terminal outcome for task {task_id} in {path}")
            if outcome not in OUTCOME_FIELDS:
                raise AnalysisError(f"Unexpected task outcome {outcome!r} for {task_id} in {path}")
            outcomes[outcome] += 1
            accepted_value = parse_bool(row.get("accepted"))
            destination = (row.get("destination") or "").strip()
            attempted_destination = (row.get("attempted_destination") or "").strip()
            if not attempted_destination:
                raise AnalysisError(f"Missing attempted_destination for arrived task {task_id} in {path}")
            normalized_attempt = normalize_destination(attempted_destination)
            if accepted_value:
                if not destination:
                    raise AnalysisError(f"Accepted task {task_id} has no destination in {path}")
                normalized_destination = normalize_destination(destination)
                if normalized_destination != normalized_attempt:
                    raise AnalysisError(
                        f"Accepted task {task_id} destination differs from its attempted destination in {path}: "
                        f"{destination!r} != {attempted_destination!r}"
                    )
                accepted[normalized_destination] += 1
            attempted[normalized_attempt] += 1
            if outcome == "rejected":
                rejected_by_destination[normalized_attempt] += 1
            if parse_bool(row.get("deadline_missed")) is True:
                missed += 1
            response = row.get("response_time_ms")
            has_response = response is not None and response.strip() != ""
            should_have_response = outcome in COMPLETED_OUTCOMES
            if has_response != should_have_response:
                requirement = "required" if should_have_response else "must be absent"
                raise AnalysisError(
                    f"response_time_ms {requirement} for outcome {outcome!r}, task {task_id}, in {path}"
                )
            if has_response:
                completed_rows += 1
                response_times.append(float(response))
            decision_time = row.get("decision_latency_ms")
            if decision_time is not None and decision_time.strip():
                value = float(decision_time)
                decision_wall_times.append(value)
                decision_latency_by_task[task_id] = value
    for destination in set(attempted) | set(accepted) | set(rejected_by_destination):
        if attempted[destination] != accepted[destination] + rejected_by_destination[destination]:
            raise AnalysisError(f"Attempt/accept/reject destination counts do not reconcile in {path}: "
                                f"{destination}: attempted={attempted[destination]}, accepted={accepted[destination]}, "
                                f"rejected={rejected_by_destination[destination]}")
    return {"rows": rows, "task_ids": seen_ids, "outcomes": outcomes,
            "accepted_by_destination": accepted, "attempted_by_destination": attempted,
            "rejected_by_destination": rejected_by_destination,
            "deadline_missed_rows": missed, "completed_rows": completed_rows,
            "response_times_ms": response_times, "decision_wall_times_ms": decision_wall_times,
            "decision_latency_by_task": decision_latency_by_task}


def reconcile_laya_counters(reason_counts: Counter[str], agent_summary: dict) -> dict:
    """Check counters using the agent's actual update rules.

    Inference exceptions count as both invalid responses and model failures.
    Model-load failure increments model_failures once (on the episode that makes
    the failed load attempt) but later decisions can continue to carry the
    model_load_failed reason without incrementing that counter again.
    Unknown fallback reasons remain separately classified, not forced into
    either counter.
    """
    response_errors = sum(reason_counts[reason] for reason in (
        "invalid_choice_label", "malformed_or_missing_choice_response"
    )) + sum(count for reason, count in reason_counts.items()
           if reason.startswith("inference_error:"))
    inference_failures = sum(count for reason, count in reason_counts.items()
                             if reason.startswith("inference_error:"))
    model_load_fallbacks = reason_counts["model_load_failed"]
    summary_invalid = int(agent_summary.get("invalid_responses", -1))
    summary_failures = int(agent_summary.get("model_failures", -1))
    load_error_present = bool(agent_summary.get("model_load_error"))
    failure_delta = summary_failures - inference_failures
    expected_load_failure_increment = int(load_error_present and model_load_fallbacks > 0)
    checks = {
        "invalid_response_counter_matches_supported_reasons": summary_invalid == response_errors,
        "model_failure_counter_matches_inference_and_load_failures": (
            failure_delta == expected_load_failure_increment
        ),
    }
    known_reasons = {"invalid_choice_label", "malformed_or_missing_choice_response", "model_load_failed"}
    other_fallback_reasons = {
        reason: count for reason, count in reason_counts.items()
        if reason not in known_reasons and not reason.startswith("inference_error:")
    }
    return {"checks": checks, "response_error_count": response_errors,
            "inference_failure_count": inference_failures,
            "model_load_fallback_decisions": model_load_fallbacks,
            "other_fallback_reasons": other_fallback_reasons}


def _read_decisions(path: Path, task_ids: set[str], agent_summary: dict) -> tuple[dict, list[float], list[float]]:
    selected: Counter[str] = Counter()
    decision_ids: set[str] = set()
    inference: list[float] = []
    wall: list[float] = []
    wall_by_task: dict[str, float] = {}
    fallback_reasons: Counter[str] = Counter()
    valid = fallback = rows = 0
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"task_id", "selected_destination", "valid_laya_decision", "fallback_used",
                    "fallback_reason", "inference_latency_ms", "decision_wall_latency_ms"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise AnalysisError(f"Unexpected LAYA decision schema in {path}: {reader.fieldnames}")
        for row in reader:
            rows += 1
            task_id = str(row["task_id"])
            if task_id not in task_ids:
                raise AnalysisError(f"LAYA decision references unknown task {task_id} in {path}")
            if task_id in decision_ids:
                raise AnalysisError(f"Duplicate LAYA decision task_id {task_id} in {path}")
            decision_ids.add(task_id)
            destination = normalize_destination(row.get("selected_destination"))
            selected[destination] += 1
            is_valid = parse_bool(row.get("valid_laya_decision"))
            is_fallback = parse_bool(row.get("fallback_used"))
            reason = (row.get("fallback_reason") or "").strip()
            if is_valid is True and (is_fallback is not False or reason):
                raise AnalysisError(f"Valid LAYA decision has fallback metadata in {path}: task {task_id}")
            if is_fallback is True:
                if is_valid is not False or not reason:
                    raise AnalysisError(f"Fallback lacks invalid/failure reason in {path}: task {task_id}")
                fallback_reasons[reason] += 1
            elif is_fallback is not False:
                raise AnalysisError(f"Missing fallback flag in {path}: task {task_id}")
            valid += int(is_valid is True)
            fallback += int(is_fallback is True)
            if row.get("inference_latency_ms", "").strip():
                inference.append(float(row["inference_latency_ms"]))
            if row.get("decision_wall_latency_ms", "").strip():
                wall_value = float(row["decision_wall_latency_ms"])
                wall.append(wall_value)
                wall_by_task[task_id] = wall_value
    checks = {
        "decision_rows_match_agent_total": rows == int(agent_summary.get("total_decisions", -1)),
        "valid_and_fallback_partition_decisions": valid + fallback == rows,
        "valid_count_matches_agent_summary": valid == int(agent_summary.get("valid_decisions", -1)),
        "fallback_count_matches_agent_summary": fallback == int(agent_summary.get("fallback_decisions", -1)),
        "all_arrived_tasks_have_one_decision": decision_ids == task_ids,
        "decision_latency_rows_match_task_records": decision_ids == set(wall_by_task),
    }
    counter_reconciliation = reconcile_laya_counters(fallback_reasons, agent_summary)
    checks.update(counter_reconciliation["checks"])
    if not all(checks.values()):
        raise AnalysisError(f"LAYA decision accounting failed for {path}: {checks}; rows={rows}, "
                            f"valid={valid}, fallback={fallback}, task_count={len(task_ids)}")
    return {"rows": rows, "valid": valid, "fallback": fallback,
            "invalid_responses": int(agent_summary.get("invalid_responses", 0)),
            "model_failures": int(agent_summary.get("model_failures", 0)),
            "valid_decision_percentage": agent_summary.get("valid_decision_percentage"),
            "selected": selected, "wall_by_task": wall_by_task,
            "fallback_reason_counts": dict(fallback_reasons),
            "other_fallback_reasons": counter_reconciliation["other_fallback_reasons"],
            "checks": checks}, inference, wall


def _validate_summary_task_rows(summary: dict, task_data: dict, metadata: dict,
                                expected_schedule_sha256: str, is_laya: bool,
                                agent_summary: dict | None = None) -> dict:
    counts = summary.get("counts", {})
    outcomes = task_data["outcomes"]
    checks = {
        "metadata_completed": metadata.get("status") == "completed",
        "summary_accounting_flag": counts.get("accounting_consistent") is True,
        "scheduled_equals_arrived_equals_task_rows": (
            counts.get("scheduled_tasks") == counts.get("arrived_tasks") == task_data["rows"]
        ),
        "completed_outcomes_match_summary": (
            outcomes["completed_on_time"] + outcomes["completed_late"]
            == counts.get("completed_tasks")
        ),
        "on_time_rows_match_summary": outcomes["completed_on_time"] == counts.get("completed_on_time_tasks"),
        "late_rows_match_summary": outcomes["completed_late"] == counts.get("completed_late_tasks"),
        "expiration_rows_match_summary": outcomes["expired_while_waiting"] == counts.get("expired_while_waiting_tasks"),
        "rejection_rows_match_summary": outcomes["rejected"] == counts.get("rejected_tasks"),
        "residual_wait_rows_match_summary": outcomes["residual_waiting"] == counts.get("residual_waiting_tasks"),
        "residual_service_rows_match_summary": outcomes["residual_in_service"] == counts.get("residual_in_service_tasks"),
        "lifecycle_partition_matches_arrivals": sum(outcomes.values()) == counts.get("arrived_tasks"),
        "response_rows_match_completions": task_data["completed_rows"] == counts.get("completed_tasks"),
        "deadline_miss_rows_match_summary": task_data["deadline_missed_rows"] == counts.get("deadline_missed_tasks"),
        "latency_count_matches_completions": summary.get("latency_all_completed_ms", {}).get("count")
        == counts.get("completed_tasks"),
        "task_latency_mean_matches_summary": _close(
            statistics.fmean(task_data["response_times_ms"]) if task_data["response_times_ms"] else None,
            summary.get("latency_all_completed_ms", {}).get("mean")),
        "task_latency_p95_matches_summary": _close(
            percentile(task_data["response_times_ms"], 95),
            summary.get("latency_all_completed_ms", {}).get("p95")),
        "schedule_hash_matches_manifest": metadata.get("schedule_sha256") == expected_schedule_sha256,
        "decision_wall_rows_match_task_rows": len(task_data["decision_wall_times_ms"]) == task_data["rows"],
    }
    if is_laya:
        checks["laya_agent_summary_present"] = isinstance(agent_summary, dict)
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise AnalysisError(f"Episode reconciliation failed for {metadata.get('algorithm', 'episode')} "
                            f"at {metadata.get('trace', {}).get('trace_label')}: {failed}; "
                            f"counts={counts}; task_outcomes={dict(outcomes)}")
    return checks


def read_resource_metrics(path: Path) -> dict[str, dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    result = {row.get("resource", ""): row for row in rows}
    if len(result) != 5 or set(result) != set(RESOURCE_NAMES):
        raise AnalysisError(f"Expected five resource rows in {path}; found {sorted(result)}")
    return result


def count_timeseries_rows(path: Path, expected_steps: int) -> int:
    count = 0
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"simulation_time_ms", "phase", "step_duration_ms"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise AnalysisError(f"Unexpected time-series schema in {path}: {reader.fieldnames}")
        for _ in reader:
            count += 1
    if count != expected_steps:
        raise AnalysisError(f"Time-series rows mismatch at {path}: {count} != {expected_steps}")
    return count


def _float(summary: dict, *path: str) -> float | None:
    value: Any = summary
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return float(value) if value is not None and value != "" else None


def analyze_episode(record: dict, policy: str, artifact: Path, input_files: list[dict]) -> tuple[dict, list[dict], dict, dict]:
    names = LAYA_FILES if policy == "LAYAAgent" else BASELINE_FILES
    files = check_required_files(artifact, names, f"{policy} {configuration_key(record)}")
    summary = read_json(files["episode_summary.json"])
    metadata = read_json(files["run_metadata.json"])
    agent_summary = read_json(files["laya_agent_summary.json"]) if policy == "LAYAAgent" else None
    task_data = _counter_task_csv(files["task_metrics.csv"])
    checks = _validate_summary_task_rows(summary, task_data, metadata,
                                         str(record.get("schedule_sha256")),
                                         policy == "LAYAAgent", agent_summary)
    trace_meta = metadata.get("trace", {})
    identity_checks = {
        "algorithm_matches_manifest": metadata.get("algorithm") == policy,
        "trace_matches_manifest": trace_meta.get("trace_label") == record.get("trace_label"),
        "load_matches_manifest": math.isclose(float(metadata.get("load_target", -1)),
                                               float(record.get("target_load", -2)), abs_tol=1e-12),
        "seed_matches_manifest": int(metadata.get("environment_seed", -1)) == int(record.get("seed", -2)),
        "full_horizon_and_timestep": float(metadata.get("arrival_horizon_ms", -1)) == 5_400_000.0
        and float(metadata.get("simulation_time_step_ms", -1)) == 10.0,
    }
    if not all(identity_checks.values()):
        raise AnalysisError(f"Run metadata identity mismatch at {artifact}: {identity_checks}")
    checks.update(identity_checks)
    counts = summary["counts"]
    if metadata.get("schedule_sha256") != record.get("schedule_sha256"):
        raise AnalysisError(f"Schedule fingerprint mismatch at {artifact}: manifest={record.get('schedule_sha256')}, "
                            f"metadata={metadata.get('schedule_sha256')}")
    actual_steps = metadata.get("actual_steps")
    if actual_steps != counts.get("simulation_steps"):
        raise AnalysisError(f"Simulation step metadata/summary mismatch at {artifact}")
    ts_rows = count_timeseries_rows(files["timeseries_metrics.csv"], int(actual_steps))
    resource = read_resource_metrics(files["resource_metrics.csv"])
    resource_on_time = sum(int(row["completed_on_time"]) for row in resource.values())
    resource_late = sum(int(row["completed_late"]) for row in resource.values())
    resource_responses = sum(int(row["response_count"]) for row in resource.values())
    if (resource_on_time != int(summary["counts"]["completed_on_time_tasks"])
            or resource_late != int(summary["counts"]["completed_late_tasks"])
            or resource_responses != int(summary["counts"]["completed_tasks"])):
        raise AnalysisError(f"Per-resource completion counts do not reconcile with episode summary: {artifact}")
    task_ids = task_data.pop("task_ids")
    decision_info = {"rows": 0, "valid": None, "fallback": None, "invalid_responses": None,
                     "model_failures": None, "valid_decision_percentage": None,
                     "selected": Counter(), "checks": {}}
    inference_times: list[float] = []
    wall_times: list[float] = []
    if policy == "LAYAAgent":
        decision_info, inference_times, wall_times = _read_decisions(
            files["laya_decisions.csv"], task_ids, agent_summary
        )
        decision_task_latency = task_data["decision_latency_by_task"]
        if set(decision_task_latency) != set(decision_info["wall_by_task"]) or any(
            not _close(decision_task_latency[task_id], decision_info["wall_by_task"][task_id])
            for task_id in decision_task_latency
        ):
            raise AnalysisError(f"LAYA decision wall latency does not match task records in {artifact}")
        selected_by_resource: Counter[str] = Counter()
        for name, count in decision_info["selected"].items():
            selected_by_resource[_dest_label(name)] += count
        if selected_by_resource != task_data["attempted_by_destination"]:
            raise AnalysisError(f"LAYA selected destinations do not match task attempted destinations in {artifact}")
    else:
        wall_times = task_data["decision_wall_times_ms"]
    row = build_episode_metric(record, policy, summary, metadata, task_data, decision_info, ts_rows)
    destinations = build_destination_rows(record, policy, task_data, resource, decision_info)
    overhead = build_overhead_row(record, policy, agent_summary, inference_times, wall_times)
    if policy == "LAYAAgent":
        overhead["fallback_reason_counts"] = json.dumps(
            decision_info.get("fallback_reason_counts", {}), sort_keys=True, separators=(",", ":")
        )
        overhead["other_fallback_reasons"] = json.dumps(
            decision_info.get("other_fallback_reasons", {}), sort_keys=True, separators=(",", ":")
        )
    for path in files.values():
        input_files.append(file_descriptor(path))
    return row, destinations, overhead, {
        "checks": checks, "decision_checks": decision_info["checks"],
        "fallback_reason_counts": decision_info.get("fallback_reason_counts", {}),
        "other_fallback_reasons": decision_info.get("other_fallback_reasons", {}),
        "artifact_directory": str(artifact), "time_series_rows": ts_rows,
    }


def build_episode_metric(record: dict, policy: str, summary: dict, metadata: dict,
                         task_data: dict, decision_info: dict, time_series_rows: int) -> dict:
    counts = summary["counts"]
    arrived = int(counts["arrived_tasks"])
    completed = int(counts["completed_tasks"])
    horizon_s = float(summary["throughput"]["arrival_horizon_seconds"])
    deadline = summary["deadline"]
    latency = summary["latency_all_completed_ms"]
    return {
        "trace": record["trace_label"], "target_load": float(record["target_load"]),
        "target_load_pct": round(float(record["target_load"]) * 100), "seed": int(record["seed"]),
        "policy": policy, "schedule_sha256": record["schedule_sha256"],
        "artifact_directory": str(record["artifact_directory"]),
        "scheduled_tasks": int(counts["scheduled_tasks"]), "arrived_tasks": arrived,
        "completed_tasks": completed, "completion_ratio": safe_ratio(completed, arrived),
        "completed_on_time_tasks": int(counts["completed_on_time_tasks"]),
        "completed_late_tasks": int(counts["completed_late_tasks"]),
        "deadline_missed_tasks": int(counts["deadline_missed_tasks"]),
        "deadline_miss_ratio": deadline.get("deadline_miss_ratio"),
        "rejected_tasks": int(counts["rejected_tasks"]),
        "rejection_ratio": deadline.get("rejection_ratio"),
        "expired_tasks": int(counts["expired_while_waiting_tasks"]),
        "waiting_expiration_ratio": safe_ratio(counts["expired_while_waiting_tasks"], arrived),
        "residual_waiting_tasks": int(counts["residual_waiting_tasks"]),
        "residual_in_service_tasks": int(counts["residual_in_service_tasks"]),
        "residual_ratio": safe_ratio(counts["residual_waiting_tasks"] + counts["residual_in_service_tasks"], arrived),
        "arrival_horizon_seconds": horizon_s,
        "total_simulation_seconds_including_drain": float(summary["throughput"]["total_simulation_seconds_including_drain"]),
        "throughput_per_second": safe_ratio(completed, horizon_s),
        "throughput_per_minute": safe_ratio(completed * 60.0, horizon_s),
        "response_population": "completed_tasks_only",
        "completed_latency_count": latency.get("count"),
        "mean_completed_response_ms": latency.get("mean"),
        "p95_completed_response_ms": latency.get("p95"),
        "actual_steps": int(metadata["actual_steps"]), "time_series_rows": time_series_rows,
        "valid_laya_decisions": decision_info.get("valid"),
        "fallback_decisions": decision_info.get("fallback"),
        "invalid_laya_responses": decision_info.get("invalid_responses"),
        "laya_model_failures": decision_info.get("model_failures"),
    }


def _dest_label(value: str) -> str:
    return normalize_destination(value)


def build_destination_rows(record: dict, policy: str, task_data: dict, resource: dict,
                           decision_info: dict) -> list[dict]:
    rows = []
    for destination in RESOURCE_NAMES:
        selected = (decision_info.get("selected", Counter()).get(destination, 0)
                    if policy == "LAYAAgent" else None)
        # LAYA's native labels are semantic names; normalize before lookup.
        if policy == "LAYAAgent":
            selected = sum(n for name, n in decision_info["selected"].items()
                           if _dest_label(name) == destination)
        resource_row = resource[destination]
        rows.append({
            "trace": record["trace_label"], "target_load_pct": round(float(record["target_load"]) * 100),
            "seed": int(record["seed"]), "policy": policy,
            "schedule_sha256": record["schedule_sha256"], "destination": destination,
            "laya_selected_count": selected,
            "attempted_count": task_data["attempted_by_destination"].get(destination, 0),
            "accepted_assignment_count": task_data["accepted_by_destination"].get(destination, 0),
            "rejected_attempt_count": task_data["rejected_by_destination"].get(destination, 0),
            "completed_on_time": int(resource_row["completed_on_time"]),
            "completed_late": int(resource_row["completed_late"]),
            "average_waiting_queue_length": _csv_float(resource_row.get("average_waiting_queue_length")),
            "queue_length_observation_scope": "full_simulation_including_drain",
            "maximum_waiting_queue_length": _csv_float(resource_row.get("maximum_waiting_queue_length")),
            "average_queue_wait_ms": _csv_float(resource_row.get("average_queue_wait_ms")),
            "maximum_queue_wait_ms": _csv_float(resource_row.get("maximum_queue_wait_ms")),
            "cpu_utilization_arrival": _csv_float(resource_row.get("cpu_utilization_arrival")),
            "cpu_utilization_total": _csv_float(resource_row.get("cpu_utilization_total")),
        })
    return rows


def _csv_float(value: Any) -> float | None:
    return float(value) if value is not None and str(value).strip() not in ("", "None", "nan") else None


def build_overhead_row(record: dict, policy: str, agent_summary: dict | None,
                       inference: list[float], wall: list[float]) -> dict:
    i_stats, w_stats = summarize(inference), summarize(wall)
    return {
        "trace": record["trace_label"], "target_load_pct": round(float(record["target_load"]) * 100),
        "seed": int(record["seed"]), "policy": policy,
        "schedule_sha256": record["schedule_sha256"],
        "model_id": agent_summary.get("model_id") if agent_summary else None,
        "model_load_latency_ms": agent_summary.get("model_load_latency_ms") if agent_summary else None,
        "inference_count": i_stats["count"] if policy == "LAYAAgent" else None,
        "inference_mean_ms": i_stats["mean"] if policy == "LAYAAgent" else None,
        "inference_median_ms": i_stats["median"] if policy == "LAYAAgent" else None,
        "inference_p95_ms": i_stats["p95"] if policy == "LAYAAgent" else None,
        "decision_count": w_stats["count"], "decision_wall_mean_ms": w_stats["mean"],
        "decision_wall_median_ms": w_stats["median"], "decision_wall_p95_ms": w_stats["p95"],
        "valid_decisions": agent_summary.get("valid_decisions") if agent_summary else None,
        "fallback_decisions": agent_summary.get("fallback_decisions") if agent_summary else None,
        "invalid_responses": agent_summary.get("invalid_responses") if agent_summary else None,
        "model_failures": agent_summary.get("model_failures") if agent_summary else None,
    }


def compare_episode_rows(episodes: list[dict]) -> list[dict]:
    index = {}
    for row in episodes:
        key = (row["trace"], row["target_load"], row["seed"], row["schedule_sha256"], row["policy"])
        if key in index:
            raise AnalysisError(f"Duplicate episode in paired comparison input: {key}")
        index[key] = row
    paired = []
    for row in episodes:
        if row["policy"] != "LAYAAgent":
            continue
        for baseline in BASELINE_POLICIES:
            key = (row["trace"], row["target_load"], row["seed"], row["schedule_sha256"], baseline)
            other = index[key]
            diff = {"trace": row["trace"], "target_load": row["target_load"],
                    "target_load_pct": row["target_load_pct"], "seed": row["seed"],
                    "schedule_sha256": row["schedule_sha256"], "comparison": f"LAYAAgent - {baseline}"}
            for metric in PERFORMANCE_METRICS:
                left, right = row.get(metric), other.get(metric)
                delta = float(left) - float(right) if left is not None and right is not None else None
                diff[f"laya_{metric}"] = left
                diff[f"baseline_{metric}"] = right
                diff[f"delta_{metric}"] = delta
                diff[f"relative_delta_{metric}"] = (delta / abs(float(right))
                    if delta is not None and float(right) != 0 else None)
            paired.append(diff)
    if len(paired) != 99:
        raise AnalysisError(f"Expected 99 paired LAYA-vs-baseline rows, got {len(paired)}")
    return paired


def stratified_summaries(episodes: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in episodes:
        groups[(row["trace"], row["target_load_pct"], row["policy"])].append(row)
    result = []
    for (trace, load, policy), rows in sorted(groups.items()):
        expected_n = 2 if load == 85 else 3
        if len(rows) != expected_n:
            raise AnalysisError(f"Unexpected seed sample size for {trace}/{load}/{policy}: {len(rows)}")
        base = {"trace": trace, "target_load_pct": load, "policy": policy,
                "n_episodes": len(rows), "seed_count": len({r["seed"] for r in rows}),
                "sample_note": "85% uses two seeds" if load == 85 else "three seeds; descriptive only"}
        for metric in PERFORMANCE_METRICS:
            stats = summarize(v for row in rows if (v := row.get(metric)) is not None)
            for label in ("mean", "std_sample", "min", "max"):
                base[f"{metric}_{label}"] = stats[label]
            base[f"{metric}_n"] = stats["count"]
        result.append(base)
    return result


def paired_summaries(paired: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in paired:
        groups[(row["trace"], row["target_load_pct"], row["comparison"])].append(row)
    result = []
    for (trace, load, comparison), rows in sorted(groups.items()):
        expected_n = 2 if load == 85 else 3
        if len(rows) != expected_n:
            raise AnalysisError(f"Paired sample size mismatch for {trace}/{load}/{comparison}: {len(rows)}")
        item = {"trace": trace, "target_load_pct": load, "comparison": comparison,
                "n_paired_schedules": len(rows),
                "sample_note": "two seeds at 85%; descriptive only" if load == 85 else "three seeds; descriptive only"}
        for metric in PERFORMANCE_METRICS:
            stats = summarize(value for row in rows
                              if (value := row.get(f"delta_{metric}")) is not None)
            for name in ("mean", "std_sample", "min", "max"):
                item[f"delta_{metric}_{name}"] = stats[name]
            item[f"delta_{metric}_n"] = stats["count"]
        result.append(item)
    return result


def validate_paired_index(path: Path, laya_records: list[dict], baseline_records: list[dict],
                          phase4_root: Path = PHASE4_ROOT) -> dict:
    required_fields = {"trace_label", "target_load", "seed", "schedule_sha256", "algorithm",
                       "artifact_directory", "paired_baseline_count", "paired_baseline_algorithms"}
    rows = []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise AnalysisError(f"Unexpected paired comparison index schema: {reader.fieldnames}")
        rows.extend(reader)
    if len(rows) != 132:
        raise AnalysisError(f"Expected 132 paired-index rows; found {len(rows)}")
    expected_keys = {(r["trace_label"], round(float(r["target_load"]), 2), int(r["seed"]),
                      r["schedule_sha256"], "LAYAAgent") for r in laya_records}
    expected_artifacts = {
        (r["trace_label"], round(float(r["target_load"]), 2), int(r["seed"]),
         r["schedule_sha256"], "LAYAAgent"): str(Path(r["artifact_directory"]).resolve())
        for r in laya_records
    }
    expected_artifacts.update({
        (r["trace_label"], round(float(r["target_load"]), 2), int(r["seed"]),
         r["schedule_sha256"], r["algorithm"]): str(Path(r["artifact_directory"]).resolve())
        for r in baseline_records
    })
    actual_laya = []
    counts: Counter[tuple] = Counter()
    for row in rows:
        key4 = (row["trace_label"], round(float(row["target_load"]), 2), int(row["seed"]), row["schedule_sha256"])
        counts[key4] += 1
        if row["algorithm"] == "LAYAAgent":
            actual_laya.append((*key4, "LAYAAgent"))
            if int(row["paired_baseline_count"]) != 3:
                raise AnalysisError(f"Pair index says baseline count != 3 for {key4}")
        elif row["algorithm"] not in BASELINE_POLICIES:
            raise AnalysisError(f"Unexpected policy in pairing index: {row['algorithm']}")
        artifact_path = portable_artifact_path(row["artifact_directory"], phase4_root)
        expected_artifact = expected_artifacts.get((*key4, row["algorithm"]))
        if expected_artifact is None or str(artifact_path.resolve()) != expected_artifact:
            raise AnalysisError(f"Pairing index artifact path mismatch for {(*key4, row['algorithm'])}")
    if len(actual_laya) != 33 or len(set(actual_laya)) != 33 or set(actual_laya) != expected_keys:
        raise AnalysisError("Paired index LAYA rows do not match the 33 LAYA manifest configurations")
    if set(counts.values()) != {4} or len(counts) != 33:
        raise AnalysisError("Pair index does not contain exactly four policy rows per schedule")
    for record in laya_records:
        key = (*configuration_key(record), record["schedule_sha256"])
        matches = [r for r in rows if (r["trace_label"], round(float(r["target_load"]), 2),
                                       int(r["seed"]), r["schedule_sha256"]) == key]
        policies = {r["algorithm"] for r in matches}
        if policies != set(POLICIES):
            raise AnalysisError(f"Incomplete pairing-index policy set for {key}: {policies}")
        laya_row = next(r for r in matches if r["algorithm"] == "LAYAAgent")
        listed = set(json.loads(laya_row["paired_baseline_algorithms"]))
        if listed != set(BASELINE_POLICIES):
            raise AnalysisError(f"LAYA pairing index has wrong baseline list for {key}: {listed}")
        baseline_dirs = json.loads(laya_row.get("baseline_artifact_directories") or "[]")
        expected_dirs = {expected_artifacts[(*key, policy)] for policy in BASELINE_POLICIES}
        if {str(portable_artifact_path(value, phase4_root).resolve()) for value in baseline_dirs} != expected_dirs:
            raise AnalysisError(f"LAYA pairing index baseline artifact list mismatch for {key}")
    return {"rows": len(rows), "schedule_groups": len(counts), "rows_per_schedule": 4,
            "laya_keys_match_manifest": True}


def load_laya_records(run_dir: Path) -> tuple[list[dict], dict, list[dict]]:
    manifest_path = run_dir / "matrix_manifest.json"
    validation_path = run_dir / "matrix_validation.json"
    index_path = run_dir / "paired_comparison_index.csv"
    for path in (manifest_path, validation_path, index_path):
        if not path.is_file():
            raise AnalysisError(f"Missing LAYA matrix artifact: {path}")
    manifest, validation = read_json(manifest_path), read_json(validation_path)
    if manifest.get("status") != "completed":
        raise AnalysisError(f"LAYA matrix manifest is not completed: {manifest.get('status')!r}")
    if manifest.get("episode_count_expected") != 33 or manifest.get("configuration_count") != 33:
        raise AnalysisError("LAYA manifest does not declare the expected 33 episodes/configurations")
    records = manifest.get("episodes", [])
    if len(records) != 33:
        raise AnalysisError(f"Expected 33 LAYA episode records in matrix_manifest.json, got {len(records)}")
    # The runner includes this progress field in the actual manifest schema.
    # matrix_validation.json is authoritative for final episode completion;
    # this field is retained as a consistency check only.
    if "episodes_completed" in manifest and manifest["episodes_completed"] != len(records):
        raise AnalysisError("matrix_manifest.episodes_completed disagrees with its episode records")
    matrix_complete = (
        validation.get("status") == "PASS"
        and validation.get("expected_episodes") == 33
        and validation.get("completed_episodes") == 33
        and validation.get("passed_episodes") == 33
        and validation.get("failed_episodes") == 0
    )
    if not matrix_complete:
        raise AnalysisError(
            "matrix_validation.json is not authoritative PASS for 33/33 episodes: "
            f"status={validation.get('status')!r}, expected={validation.get('expected_episodes')}, "
            f"completed={validation.get('completed_episodes')}, passed={validation.get('passed_episodes')}, "
            f"failed={validation.get('failed_episodes')}"
        )
    keys = [configuration_key(record) for record in records]
    if len(set(keys)) != 33 or set(keys) != expected_configurations():
        raise AnalysisError("LAYA manifest has missing, duplicate, or unexpected configurations")
    if any(row.get("validation_status") != "PASS" for row in records):
        raise AnalysisError("At least one LAYA episode record is not PASS")
    input_files = [file_descriptor(path) for path in (manifest_path, validation_path, index_path)]
    return records, manifest, input_files


def load_baseline_matrix(manifest_records: list[dict], phase4_root: Path) -> list[dict]:
    enriched = []
    for row in manifest_records:
        artifact = portable_artifact_path(row["artifact_directory"], phase4_root)
        metadata = read_json(artifact / "run_metadata.json")
        if metadata.get("schedule_sha256") != row.get("schedule_sha256"):
            raise AnalysisError(f"Baseline manifest/metadata fingerprint mismatch: {artifact}")
        enriched.append({**row, "artifact_directory": str(artifact), "metadata": metadata})
    return enriched


def verify_schedule_pairing(laya_records: list[dict], baseline_records: list[dict]) -> None:
    expected = expected_configurations()
    all_records = [(record, "LAYAAgent") for record in laya_records]
    all_records.extend((record, record["algorithm"]) for record in baseline_records)
    groups: dict[tuple, list[tuple[str, str]]] = defaultdict(list)
    for record, policy in all_records:
        groups[configuration_key(record)].append((policy, str(record.get("schedule_sha256"))))
    if set(groups) != expected or len(groups) != 33:
        raise AnalysisError(f"Paired schedule coverage mismatch; got {len(groups)} config groups")
    for key, items in groups.items():
        policies = [p for p, _ in items]
        hashes = {h for _, h in items}
        if Counter(policies) != Counter(POLICIES) or len(hashes) != 1 or "None" in hashes:
            raise AnalysisError(f"Schedule pairing failed for {key}: policies={policies}, hashes={hashes}")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _plot_outputs(out_dir: Path, episodes: list[dict], paired: list[dict], destinations: list[dict]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=False)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    created: list[str] = []
    colors = {"LAYAAgent": "#4C78A8", "RandomAgent": "#F58518",
              "RoundRobinAgent": "#54A24B", "GreedyAgent": "#E45756"}
    for metric, ylabel, name in (("completion_ratio", "Completed / arrived", "completion_ratio"),
                                 ("deadline_miss_ratio", "Deadline misses / arrived", "deadline_miss_ratio"),
                                 ("throughput_per_minute", "Completed tasks / arrival-horizon minute", "throughput"),
                                 ("p95_completed_response_ms", "P95 response time (ms), completed tasks only", "p95_latency")):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True)
        for ax, trace in zip(axes, TRACES):
            for policy in POLICIES:
                means, errors = [], []
                for load in (10, 40, 70, 85):
                    values = [float(row[metric]) for row in episodes if row["trace"] == trace
                              and row["target_load_pct"] == load and row["policy"] == policy
                              and row.get(metric) is not None]
                    means.append(statistics.fmean(values) if values else math.nan)
                    errors.append(statistics.stdev(values) if len(values) > 1 else 0.0)
                ax.errorbar((10, 40, 70, 85), means, yerr=errors, marker="o", capsize=2,
                            label=policy.replace("Agent", ""), color=colors[policy])
            ax.set_title(trace.title()); ax.set_xlabel("Target load (%)"); ax.set_xticks((10, 40, 70, 85)); ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel); axes[-1].legend(fontsize=7, frameon=False)
        fig.suptitle(f"{ylabel}: seed mean ± sample SD (descriptive)")
        fig.tight_layout(); path = plot_dir / f"{name}_by_trace_load.svg"
        fig.savefig(path, bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out_dir)))

    for metric, ylabel, name in (("delta_deadline_miss_ratio", "Paired difference in deadline-miss ratio", "paired_deadline_miss"),
                                 ("delta_completion_ratio", "Paired difference in completion ratio", "paired_completion"),
                                 ("delta_p95_completed_response_ms", "Paired difference in P95 latency (ms)", "paired_p95")):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharex=True)
        for ax, trace in zip(axes, TRACES):
            for baseline in BASELINE_POLICIES:
                values_by_load = []
                for load in (10, 40, 70, 85):
                    values = [float(row[metric]) for row in paired if row["trace"] == trace
                              and row["target_load_pct"] == load and row["comparison"] == f"LAYAAgent - {baseline}"
                              and row.get(metric) is not None]
                    values_by_load.append(statistics.fmean(values) if values else math.nan)
                ax.plot((10, 40, 70, 85), values_by_load, marker="o", label=baseline.replace("Agent", ""))
            ax.axhline(0, color="black", linewidth=.7); ax.set_title(trace.title())
            ax.set_xlabel("Target load (%)"); ax.set_xticks((10, 40, 70, 85)); ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel + " (LAYA − baseline)"); axes[-1].legend(fontsize=7, frameon=False)
        fig.suptitle(ylabel + "; paired schedules, descriptive seed means")
        fig.tight_layout(); path = plot_dir / f"{name}_by_trace_load.svg"
        fig.savefig(path, bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out_dir)))

    laya_dest = [row for row in destinations if row["policy"] == "LAYAAgent"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for col, trace in enumerate(TRACES):
        for row_idx, count_field, title in (
            (0, "laya_selected_count", "LAYA selected destination share"),
            (1, "accepted_assignment_count", "Accepted assignment share"),
        ):
            ax = axes[row_idx, col]
            for destination in RESOURCE_NAMES:
                shares = []
                for load in (10, 40, 70, 85):
                    group = [r for r in laya_dest if r["trace"] == trace and r["target_load_pct"] == load]
                    counts = [int(r[count_field] or 0) for r in group]
                    total = sum(counts)
                    value = sum(int(r[count_field] or 0) for r in group if r["destination"] == destination)
                    shares.append(value / total if total else math.nan)
                ax.plot((10, 40, 70, 85), shares, marker="o", label=destination)
            ax.set_title(f"{trace.title()} — {title}"); ax.set_xticks((10, 40, 70, 85)); ax.grid(alpha=.25)
            if col == 0: ax.set_ylabel("Share within trace/load stratum")
            if row_idx == 1: ax.set_xlabel("Target load (%)")
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle("Selected choices and accepted assignments, stratified by trace and load; seeds pooled within each stratum")
    fig.tight_layout(); path = plot_dir / "laya_destinations_by_trace_load.svg"; fig.savefig(path, bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out_dir)))

    fig, axes = plt.subplots(4, 3, figsize=(13, 11), sharey=True)
    for row_idx, load in enumerate((10, 40, 70, 85)):
        for col, trace in enumerate(TRACES):
            ax = axes[row_idx, col]
            for policy in POLICIES:
                means, errors = [], []
                for resource_name in RESOURCE_NAMES:
                    sample = [float(r["cpu_utilization_arrival"]) for r in destinations
                              if r["trace"] == trace and r["target_load_pct"] == load
                              and r["policy"] == policy and r["destination"] == resource_name
                              and r.get("cpu_utilization_arrival") is not None]
                    means.append(statistics.fmean(sample) if sample else math.nan)
                    errors.append(statistics.stdev(sample) if len(sample) > 1 else 0.0)
                ax.errorbar(RESOURCE_NAMES, means, yerr=errors, marker="o", capsize=2,
                            label=policy.replace("Agent", ""), color=colors[policy])
            ax.set_title(f"{trace.title()} — {load}%"); ax.tick_params(axis="x", rotation=25); ax.grid(alpha=.25)
            if col == 0: ax.set_ylabel("CPU busy-time utilization\n(arrival horizon)")
            if row_idx == 3: ax.set_xlabel("Resource")
    axes[0, -1].legend(fontsize=7, frameon=False)
    fig.suptitle("Per-resource CPU busy-time utilization, stratified by trace and load (seed mean ± sample SD)")
    fig.tight_layout(); path = plot_dir / "resource_cpu_utilization.svg"; fig.savefig(path, bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out_dir)))
    return created


def _report(out_dir: Path, episodes: list[dict], paired: list[dict], stratified: list[dict],
            paired_summary: list[dict], destinations: list[dict], overhead: list[dict],
            validation: dict, provenance: dict,
            plot_files: list[str]) -> None:
    lines = [
        "# Phase 4 LAYA comparative performance analysis", "",
        "## Scope and method", "",
        "This artifact-only analysis compares pretrained LAYA inference with Random, Round Robin, and Greedy on the same 33 trace/load/seed schedules. It does not run inference or simulations. Task attributes are simulator-generated; Alibaba providerRPC_MCR supplies trace-driven workload intensity, not individual MEC task records.", "",
        "Pairing key: `(trace, target_load, seed, schedule_sha256)`. Paired differences are LAYA minus the named baseline. The 10%, 40%, and 70% strata have three seeds; 85% has two. All summaries are descriptive; no significance claims are made.", "",
        "## Validation", "",
        f"- Matrix validation: **{validation['status']}**; 33 LAYA episodes and 99 baseline episodes; 132 episode artifacts.",
        f"- Paired index: {validation['checks']['paired_index']['rows']} rows, "
        f"{validation['checks']['paired_index']['schedule_groups']} schedules, four policies per schedule.",
        f"- Episode/task reconciliations: {validation['episode_validation_count']} passed; time-series rows matched actual simulation steps.",
        "- Validation is a prerequisite to metric calculation; any failure aborts comparisons and is recorded in `validation_report.json`.", "",
        "## Metric definitions", "",
        "Completion ratio = completed / arrived. Deadline-miss, rejection, expiration, and residual ratios use arrivals as denominator. Throughput uses the 5,400-second arrival horizon, not drain duration. Mean and P95 response latency are conditional on completed tasks only (NumPy linear Type 7 percentile convention). Rejected tasks are not implicitly counted as deadline misses. Energy is unavailable and excluded.", "",
        "Selected destination is the LAYA model's requested action; accepted assignment is taken from task records after simulator admission. Rejected attempts are counted by attempted destination. CPU utilization uses recorded busy time; queue occupancy and queue waiting time are separate measures.", "",
        "## LAYA decision and overhead notes", "",
        "The checkpoint emitted a temperature warning and the runtime clamped temperature. LAYA probabilities and confidence are therefore reported only as uncalibrated diagnostics, not calibrated probabilities. A choice distribution alone does not establish useful state adaptation. Compare destination choices with task outcomes and resource state.", "",
        "Inference latency is computed from per-decision LAYA records; overall decision wall latency is reported separately. Model loading latency is not added to per-decision inference time.", "",
        "## Results", "",
        "Per-episode seed observations are in `episode_metrics.csv`; paired per-schedule results are in `paired_comparisons.csv`; descriptive trace/load/policy summaries are in `stratified_summary.csv`. For each row, latency remains completed-task-only and should be interpreted beside completion, expiration, rejection, and residual outcomes.", "",
        "### Stratified descriptive overview", "",
        "| Trace | Load | Policy | n | Completion ratio mean | Deadline-miss ratio mean | Throughput/min mean | Completed-only P95 ms mean |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in stratified:
        def fmt(value): return "NA" if value is None else f"{float(value):.4g}"
        lines.append(f"| {row['trace']} | {row['target_load_pct']}% | {row['policy']} | {row['n_episodes']} | "
                     f"{fmt(row['completion_ratio_mean'])} | {fmt(row['deadline_miss_ratio_mean'])} | "
                     f"{fmt(row['throughput_per_minute_mean'])} | {fmt(row['p95_completed_response_ms_mean'])} |")
    lines += ["", "### Paired LAYA-minus-baseline differences", "",
              "| Trace | Load | Comparison | n | Completion ratio Δ | Deadline-miss ratio Δ | Throughput/min Δ | Completed-only P95 ms Δ |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in paired_summary:
        def fmt_delta(value): return "NA" if value is None else f"{float(value):+.4g}"
        lines.append(f"| {row['trace']} | {row['target_load_pct']}% | {row['comparison']} | {row['n_paired_schedules']} | "
                     f"{fmt_delta(row['delta_completion_ratio_mean'])} | "
                     f"{fmt_delta(row['delta_deadline_miss_ratio_mean'])} | "
                     f"{fmt_delta(row['delta_throughput_per_minute_mean'])} | "
                     f"{fmt_delta(row['delta_p95_completed_response_ms_mean'])} |")
    lines += ["", "### LAYA destination totals", "",
              "| Destination | Selected by LAYA | Accepted by simulator | Rejected attempts |",
              "|---|---:|---:|---:|"]
    laya_destination_rows = [row for row in destinations if row["policy"] == "LAYAAgent"]
    for destination in RESOURCE_NAMES:
        selected = sum(int(row["laya_selected_count"] or 0) for row in laya_destination_rows
                       if row["destination"] == destination)
        accepted = sum(int(row["accepted_assignment_count"] or 0) for row in laya_destination_rows
                       if row["destination"] == destination)
        rejected = sum(int(row["rejected_attempt_count"] or 0) for row in laya_destination_rows
                       if row["destination"] == destination)
        lines.append(f"| {destination} | {selected} | {accepted} | {rejected} |")
    lines += ["", "### Decision overhead summary", "",
              "Means below are unweighted means of per-episode means, not pooled decision-level estimates.",
              "| Policy | Episodes | Mean decision wall time (ms) | Mean LAYA inference (ms) | Model load (ms; first stored value) |",
              "|---|---:|---:|---:|---:|"]
    for policy in POLICIES:
        rows = [row for row in overhead if row["policy"] == policy]
        decision_values = [float(row["decision_wall_mean_ms"]) for row in rows
                           if row.get("decision_wall_mean_ms") is not None]
        infer_values = [float(row["inference_mean_ms"]) for row in rows
                        if row.get("inference_mean_ms") is not None]
        model_load = next((row.get("model_load_latency_ms") for row in rows
                           if row.get("model_load_latency_ms") is not None), None)
        decision_text = f"{statistics.fmean(decision_values):.4g}" if decision_values else "NA"
        infer_text = f"{statistics.fmean(infer_values):.4g}" if infer_values else "NA"
        load_text = f"{float(model_load):.4g}" if model_load is not None else "NA"
        lines.append(f"| {policy} | {len(rows)} | {decision_text} | {infer_text} | {load_text} |")
    lines += ["", "## Interpretation and limits", "",
        "Latency is survivor-biased because expired, rejected, and residual tasks have no completion latency. The simulator does not include its estimated transfer time in actual completion-time calculation; this is not real-world end-to-end MEC latency. The simulation has no validated energy or memory model. Queue occupancy and local slot availability are proxies, not CPU utilization. Round Robin excludes Local, while Greedy uses structured wait-time logic and has different information/action eligibility from the other policies. These differences limit equal-information policy claims.", "",
        "Do not infer real-world MEC performance or deadline guarantees. The supplied baseline and LAYA runs use synthetic task characteristics and a simulation model. Do not characterize LAYA as adaptive or intelligent from probability variation alone, and do not treat Greedy as ground truth.", "",
        "## Input provenance", "",
        f"Analysis UTC: {provenance['analysis_timestamp_utc']}",
        f"LAYA run: `{provenance['laya_run_directory']}`",
        f"Analysis script SHA-256: `{provenance['analysis_script_sha256']}`",
        f"Input artifacts hashed: {len(provenance['input_artifacts'])}", "",
        "## Plots", "",
    ]
    if provenance.get("report_recovery"):
        recovery = provenance["report_recovery"]
        validation_index = lines.index("## Validation")
        lines[validation_index:validation_index] = [
            "## Report recovery", "",
            f"This report-only recovery reconstructed the report from existing compact analysis outputs at {recovery['recovered_at_utc']}. "
            "No episode task/time-series CSVs were reread, and no metrics were recomputed.", "",
        ]
    lines.extend(f"- `{name}`" for name in plot_files)
    lines.append("")
    (out_dir / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def _read_compact_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise AnalysisError(f"Compact analysis CSV has no header: {path}")
        return list(reader)


def _normalize_recovery_report_rows(rows: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Normalize optional blanks only in compact rows consumed by the report."""
    optional_fields = {
        "stratified_summary.csv": (
            "completion_ratio_mean", "deadline_miss_ratio_mean",
            "throughput_per_minute_mean", "p95_completed_response_ms_mean",
        ),
        "paired_summary.csv": (
            "delta_completion_ratio_mean", "delta_deadline_miss_ratio_mean",
            "delta_throughput_per_minute_mean", "delta_p95_completed_response_ms_mean",
        ),
        "decision_overhead.csv": (
            "decision_wall_mean_ms", "inference_mean_ms", "model_load_latency_ms",
        ),
    }
    for filename, fields in optional_fields.items():
        for row_number, row in enumerate(rows[filename], start=2):
            for field in fields:
                value = row.get(field)
                if value is None or str(value).strip() == "":
                    row[field] = None
                    continue
                try:
                    parsed = float(value)
                except (TypeError, ValueError) as exc:
                    raise AnalysisError(
                        f"Invalid optional numeric value in {filename}, column {field}, row {row_number}: {value!r}"
                    ) from exc
                if not math.isfinite(parsed):
                    raise AnalysisError(
                        f"Non-finite optional numeric value in {filename}, column {field}, row {row_number}: {value!r}"
                    )
                row[field] = parsed

    # These destination counts are emitted as integer counts by the original
    # analysis. Unlike optional latency/statistic columns, blanks cannot mean 0.
    for row_number, row in enumerate(rows["destination_analysis.csv"], start=2):
        required = ["accepted_assignment_count", "rejected_attempt_count"]
        if row.get("policy") == "LAYAAgent":
            required.append("laya_selected_count")
        for field in required:
            value = row.get(field)
            if value is None or str(value).strip() == "":
                raise AnalysisError(
                    f"Missing required numeric value in destination_analysis.csv, column {field}, row {row_number}"
                )
            try:
                parsed = int(value)
            except (TypeError, ValueError) as exc:
                raise AnalysisError(
                    f"Invalid required integer in destination_analysis.csv, column {field}, row {row_number}: {value!r}"
                ) from exc
            if parsed < 0:
                raise AnalysisError(
                    f"Negative required count in destination_analysis.csv, column {field}, row {row_number}: {parsed}"
                )
            row[field] = parsed
    return rows


def validate_report_recovery_inputs(output_dir: Path) -> tuple[dict, dict, dict[str, list[dict]]]:
    """Validate only already-generated compact analysis outputs; never opens episode artifacts."""
    required = [*RECOVERY_CSV_ROWS, "analysis_metadata.json", "validation_report.json"]
    missing_or_empty = [name for name in required
                        if not (output_dir / name).is_file() or (output_dir / name).stat().st_size == 0]
    if missing_or_empty:
        raise AnalysisError(f"Missing or empty report recovery inputs: {missing_or_empty}")
    metadata = read_json(output_dir / "analysis_metadata.json")
    validation = read_json(output_dir / "validation_report.json")
    checks = validation.get("checks", {})
    required_true_checks = (
        "four_policies_per_schedule", "schedule_fingerprints_match",
        "episode_reconciliation", "task_rows_and_lifecycle_reconciled",
        "laya_decisions_reconciled", "time_series_steps_reconciled",
    )
    failures = [name for name in required_true_checks if checks.get(name) is not True]
    if checks.get("baseline_count") != 99 or checks.get("laya_count") != 33:
        failures.append("baseline_count/laya_count")
    paired_index = checks.get("paired_index")
    if not isinstance(paired_index, dict):
        failures.append("checks.paired_index")
    else:
        expected_pair_values = {
            "rows": 132, "schedule_groups": 33, "rows_per_schedule": 4,
            "laya_keys_match_manifest": True,
        }
        failures.extend(f"checks.paired_index.{key}" for key, expected in expected_pair_values.items()
                        if paired_index.get(key) != expected)
    if validation.get("episode_validation_count") != 132:
        failures.append("episode_validation_count")
    if failures:
        raise AnalysisError(f"Existing validation checks are missing or failed: {failures}")

    old_errors = validation.get("errors", [])
    report_error_only = all(error == "KeyError: 'paired_index'" for error in old_errors)
    if validation.get("status") not in ("PASS", "FAIL"):
        raise AnalysisError(f"Unexpected validation status for recovery: {validation.get('status')!r}")
    if validation.get("status") == "FAIL" and (not old_errors or not report_error_only):
        raise AnalysisError(f"Validation failed for reasons other than the known report lookup error: {old_errors}")
    if validation.get("status") == "PASS" and old_errors:
        raise AnalysisError(f"PASS validation contains unresolved errors: {old_errors}")

    declared_plots = metadata.get("plots")
    if not isinstance(declared_plots, list) or set(declared_plots) != set(RECOVERY_PLOTS):
        raise AnalysisError("analysis_metadata.json does not declare the expected plot set")
    plot_paths = []
    root = output_dir.resolve()
    for relative in RECOVERY_PLOTS:
        path = (output_dir / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
            raise AnalysisError(f"Missing, empty, or unsafe expected plot path: {relative}")
        plot_paths.append(path)

    compact_rows: dict[str, list[dict]] = {}
    for filename, expected_rows in RECOVERY_CSV_ROWS.items():
        rows = _read_compact_csv(output_dir / filename)
        if len(rows) != expected_rows:
            raise AnalysisError(f"Unexpected row count in {filename}: {len(rows)} != {expected_rows}")
        compact_rows[filename] = rows
    _normalize_recovery_report_rows(compact_rows)
    return metadata, validation, compact_rows


def recover_report(output_dir: Path) -> dict:
    """Rebuild the Markdown report from compact outputs, without episode-data access."""
    output_dir = output_dir.resolve()
    metadata, validation, rows = validate_report_recovery_inputs(output_dir)
    recovered_at = datetime.now(timezone.utc).isoformat()
    recovery = {
        "mode": "report_only_recovery",
        "recovered_at_utc": recovered_at,
        "recovery_script_sha256": sha256_file(Path(__file__).resolve()),
        "episode_task_or_timeseries_csvs_read": False,
        "metrics_recomputed": False,
        "original_status": validation.get("status"),
        "original_errors": list(validation.get("errors", [])),
    }
    report_validation = dict(validation)
    report_validation["status"] = "PASS"
    report_validation["errors"] = []
    report_provenance = {**metadata, "report_recovery": recovery}
    _report(
        output_dir,
        rows["episode_metrics.csv"], rows["paired_comparisons.csv"],
        rows["stratified_summary.csv"], rows["paired_summary.csv"],
        rows["destination_analysis.csv"], rows["decision_overhead.csv"],
        report_validation, report_provenance, list(RECOVERY_PLOTS),
    )
    recovered_validation = dict(validation)
    recovered_validation["status"] = "PASS"
    recovered_validation["errors"] = []
    recovered_validation["report_recovery"] = recovery
    (output_dir / "validation_report.json").write_text(
        json.dumps(recovered_validation, indent=2, allow_nan=False), encoding="utf-8"
    )
    return recovered_validation


def run_analysis(phase4_root: Path, laya_run_dir: Path, output_parent: Path) -> Path:
    output_dir = create_output_directory(output_parent)
    validation: dict = {"status": "FAIL", "errors": [], "checks": {}}
    try:
        baseline, source_files = load_baseline_records(phase4_root)
        laya_records, laya_manifest, laya_files = load_laya_records(laya_run_dir)
        source_files.extend(laya_files)
        baseline = load_baseline_matrix(baseline, phase4_root)
        laya_records = [{**row, "artifact_directory": str(portable_artifact_path(row["artifact_directory"], phase4_root))}
                        for row in laya_records]
        verify_schedule_pairing(laya_records, baseline)
        index_check = validate_paired_index(laya_run_dir / "paired_comparison_index.csv",
                                            laya_records, baseline, phase4_root)
        validation["checks"].update({"baseline_count": 99, "laya_count": 33,
                                     "four_policies_per_schedule": True,
                                     "schedule_fingerprints_match": True,
                                     "paired_index": index_check})

        episodes, destinations, overhead, episode_checks = [], [], [], []
        all_records = [(row, row["algorithm"]) for row in baseline]
        all_records.extend((row, "LAYAAgent") for row in laya_records)
        seen = set()
        artifact_files: list[dict] = []
        for record, policy in all_records:
            key = (*configuration_key(record), policy)
            if key in seen:
                raise AnalysisError(f"Duplicate policy episode: {key}")
            seen.add(key)
            artifact = Path(record["artifact_directory"])
            ep, dest, over, check = analyze_episode(record, policy, artifact, artifact_files)
            episodes.append(ep); destinations.extend(dest); overhead.append(over)
            episode_checks.append({"key": key, **check})
        if len(episodes) != 132:
            raise AnalysisError(f"Expected 132 analyzed episodes, got {len(episodes)}")
        paired = compare_episode_rows(episodes)
        stratified = stratified_summaries(episodes)
        paired_summary = paired_summaries(paired)
        source_files.extend(artifact_files)
        # De-duplicate hashes by resolved input path without hiding distinct inputs.
        by_path = {item["path"]: item for item in source_files}
        source_files = [by_path[path] for path in sorted(by_path)]
        validation.update({"status": "PASS", "episode_validation_count": len(episode_checks),
                           "checks": {**validation["checks"], "episode_reconciliation": True,
                                      "task_rows_and_lifecycle_reconciled": True,
                                      "laya_decisions_reconciled": True,
                                      "time_series_steps_reconciled": True},
                           "episodes": episode_checks})
        (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2, allow_nan=False), encoding="utf-8")
        write_csv(output_dir / "episode_metrics.csv", episodes)
        write_csv(output_dir / "paired_comparisons.csv", paired)
        write_csv(output_dir / "paired_summary.csv", paired_summary)
        write_csv(output_dir / "stratified_summary.csv", stratified)
        write_csv(output_dir / "destination_analysis.csv", destinations)
        write_csv(output_dir / "decision_overhead.csv", overhead)
        plots = _plot_outputs(output_dir, episodes, paired, destinations)
        script_path = Path(__file__).resolve()
        try:
            import matplotlib
            mpl_version = matplotlib.__version__
        except ImportError:
            mpl_version = None
        try:
            import numpy as np
            numpy_version = np.__version__
        except ImportError:
            numpy_version = None
        metadata = {
            "analysis_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "analysis_script": str(script_path), "analysis_script_sha256": sha256_file(script_path),
            "project_root": str(PROJECT_ROOT), "phase4_root": str(phase4_root.resolve()),
            "laya_run_directory": str(laya_run_dir.resolve()), "output_directory": str(output_dir.resolve()),
            "input_artifacts": source_files,
            "laya_provenance": laya_manifest.get("laya_provenance"),
            "checkpoint_runtime_warning": (
                "Per supplied experiment context, the checkpoint emitted a temperature warning and the runtime clamped temperature. "
                "This warning was supplied by the experiment owner; the local machine could not inspect the Lightning run logs."
            ),
            "software": {"python": sys.version, "platform": platform.platform(),
                         "numpy": numpy_version, "matplotlib": mpl_version},
            "matrix": {"laya_episodes": 33, "baseline_episodes": 99, "total_episodes": 132,
                       "paired_schedules": 33, "policies": list(POLICIES), "traces": list(TRACES),
                       "target_loads": list(LOADS), "85_percent_seed_count": 2},
            "definitions": {
                "completion_ratio": "completed_tasks / arrived_tasks",
                "deadline_miss_ratio": "deadline_missed_tasks / arrived_tasks",
                "rejection_ratio": "rejected_tasks / arrived_tasks",
                "expiration_ratio": "expired_while_waiting_tasks / arrived_tasks",
                "residual_ratio": "(residual_waiting + residual_in_service) / arrived_tasks",
                "throughput": "completed_tasks / 5400-second arrival horizon; drain excluded",
                "latency": "completed tasks only; NumPy linear Type 7 per-episode summary",
                "average_queue_length": "time-weighted source resource metric over all recorded simulation segments, including drain",
                "queue_wait": "source resource observations for tasks that started or expired while waiting; residual waits are censored",
                "cpu_utilization": "busy-time utilization; arrival-horizon and total-including-drain fields remain separate",
                "paired_delta": "LAYA value minus baseline value for identical trace/load/seed/schedule SHA-256",
                "relative_delta": "absolute delta divided by absolute baseline value; null for zero/missing baseline",
                "energy": "unavailable; excluded",
                "probabilities_confidence": "uncalibrated diagnostics; not used as calibrated probability evidence",
            },
            "plots": plots,
        }
        (output_dir / "analysis_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        _report(output_dir, episodes, paired, stratified, paired_summary, destinations,
                overhead, validation, metadata, plots)
        return output_dir
    except Exception as exc:
        validation["status"] = "FAIL"
        validation["errors"].append(f"{type(exc).__name__}: {exc}")
        (output_dir / "validation_report.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        (output_dir / "analysis_report.md").write_text(
            "# Phase 4 LAYA comparative analysis — validation failed\n\n"
            "Mandatory validation failed. No comparative metrics or plots were produced.\n\n"
            f"Error: `{type(exc).__name__}: {exc}`\n", encoding="utf-8")
        return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laya-run-dir", type=Path,
                        help="Completed Phase 4 LAYA matrix run directory")
    parser.add_argument("--recover-report", type=Path,
                        help="Recover analysis_report.md from existing compact outputs only")
    parser.add_argument("--phase4-root", type=Path, default=PHASE4_ROOT,
                        help="Phase 4 root containing baseline stage artifacts")
    parser.add_argument("--output-parent", type=Path, default=PHASE4_ROOT / "laya_analysis",
                        help="Parent for a new uniquely named analysis output directory")
    args = parser.parse_args(argv)
    if args.recover_report is not None:
        if args.laya_run_dir is not None:
            parser.error("--recover-report cannot be combined with --laya-run-dir")
        try:
            validation = recover_report(args.recover_report)
        except Exception as exc:
            print(json.dumps({"recovery_status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}, indent=2))
            return 2
        print(json.dumps({"recovery_status": "PASS", "output_directory": str(args.recover_report.resolve()),
                          "validation_status": validation["status"],
                          "episode_csvs_read": False, "metrics_recomputed": False}, indent=2))
        return 0
    if args.laya_run_dir is None:
        parser.error("--laya-run-dir is required unless --recover-report is used")
    output = run_analysis(args.phase4_root, args.laya_run_dir, args.output_parent)
    report = read_json(output / "validation_report.json")
    print(json.dumps({"output_directory": str(output), "validation_status": report["status"],
                      "errors": report.get("errors", [])}, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
