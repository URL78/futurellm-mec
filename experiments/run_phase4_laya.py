"""Run LAYA once on each historically validated Phase 4 workload schedule.

The entire historical schedule matrix is fingerprinted and checked before the
first simulator episode. This script is inference-only and never reruns a
baseline policy.
"""

from __future__ import annotations

import argparse
import csv
import copy
import importlib.metadata
import json
import os
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.laya_agent import LAYAAgent, check_laya_dependency
from evaluation.phase3_metrics import schedule_fingerprint
from experiments.run_baselines import DRAIN_TIMEOUT_MS, build_workload_schedule, make_env, run_agent
from simulator.trace_player import TRACE_CONFIGS


PHASE4_ROOT = Path(__file__).resolve().parent / "results" / "phase4"
BASELINE_POLICIES = ("RandomAgent", "RoundRobinAgent", "GreedyAgent")
REQUIRED_EPISODE_FILES = (
    "episode_summary.json", "task_metrics.csv", "resource_metrics.csv",
    "timeseries_metrics.csv", "run_metadata.json", "laya_decisions.csv",
    "laya_agent_summary.json",
)
CONFIG_KEY_FIELDS = ("trace_label", "target_load", "seed")


def expected_phase4_configuration_keys() -> set[tuple[str, float, int]]:
    keys = {("stable", 0.10, seed) for seed in (42, 43, 44)}
    keys.update((trace, 0.10, seed) for trace in ("variable", "transition")
                for seed in (42, 43, 44))
    for load in (0.40, 0.70):
        keys.update((trace, load, seed) for trace in TRACE_CONFIGS
                    for seed in (42, 43, 44))
    keys.update((trace, 0.85, seed) for trace in TRACE_CONFIGS for seed in (42, 43))
    return keys


class PreflightError(RuntimeError):
    """Raised when a historical schedule cannot be reproduced exactly."""


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def discover_baseline_manifests(phase4_root: str | Path = PHASE4_ROOT) -> list[Path]:
    """Find the five original stage manifests, excluding derived output trees."""
    root = Path(phase4_root)
    paths = [p for p in root.rglob("experiment_matrix.json")
             if "consolidated" not in p.parts and "laya_matrix" not in p.parts]
    paths.sort()
    if len(paths) != 5:
        raise PreflightError(f"Expected five Phase 4 stage manifests; found {len(paths)} under {root}")
    return paths


def resolve_historical_artifact_directory(
    manifest_path: str | Path,
    phase4_root: str | Path = PHASE4_ROOT,
) -> Path:
    """Resolve a recorded Phase 4 artifact path on this machine.

    Existing native paths retain their original behavior. Historical Windows
    paths are portable only for the known project Phase 4 root; their suffix is
    mapped onto the current checkout's ``PHASE4_ROOT``.
    """
    original = str(manifest_path)
    native_path = Path(original)
    if native_path.exists():
        resolved = native_path.resolve()
        if resolved.is_dir():
            return resolved

    normalized = original.replace("\\", "/")
    prefix = "E:/futurellm-mec/experiments/results/phase4/"
    if normalized.casefold().startswith(prefix.casefold()):
        relative_suffix = normalized[len(prefix):]
        attempted = Path(phase4_root) / Path(relative_suffix)
    else:
        attempted = Path(normalized)
        if not attempted.is_absolute():
            attempted = Path(phase4_root) / attempted
    attempted = attempted.resolve()
    if attempted.is_dir():
        return attempted
    raise FileNotFoundError(
        "Could not resolve historical artifact directory. "
        f"Original manifest path: {original}; attempted current path: {attempted}"
    )


def load_phase4_configurations(manifest_paths: list[str | Path]) -> list[dict]:
    """Load, validate and group the original 33 configurations from A-E."""
    if len(manifest_paths) != 5:
        raise PreflightError(f"Exactly five Phase 4 manifests are required, got {len(manifest_paths)}")
    grouped: dict[tuple, dict] = {}
    source_manifests = []
    errors: list[str] = []
    for manifest_path in manifest_paths:
        path = Path(manifest_path).resolve()
        manifest = _read_json(path)
        source_manifests.append(str(path))
        if manifest.get("status") != "completed":
            errors.append(f"{path}: status is {manifest.get('status')!r}, expected 'completed'")
        records = manifest.get("runs", [])
        if not records:
            errors.append(f"{path}: no run records")
            continue
        per_key: dict[tuple, list] = {}
        for record in records:
            key = (record.get("trace_label"), float(record.get("target_load")), int(record.get("seed")))
            per_key.setdefault(key, []).append(record)
        for key, policy_records in per_key.items():
            if key in grouped:
                errors.append(f"Duplicate configuration {key} across manifests")
                continue
            algorithms = [record.get("algorithm") for record in policy_records]
            if Counter(algorithms) != Counter(BASELINE_POLICIES):
                errors.append(f"{path}: {key} expected one record per {BASELINE_POLICIES}, got {algorithms}")
                continue
            loaded_records = []
            for record in policy_records:
                artifact_dir = resolve_historical_artifact_directory(record["artifact_directory"])
                metadata_path = artifact_dir / "run_metadata.json"
                if not metadata_path.is_file():
                    errors.append(f"{key}/{record.get('algorithm')}: missing {metadata_path}")
                    continue
                metadata = _read_json(metadata_path)
                loaded_records.append({"manifest_record": record, "metadata": metadata,
                                       "artifact_directory": str(artifact_dir.resolve())})
            if len(loaded_records) != len(BASELINE_POLICIES):
                continue
            grouped[key] = {
                "trace_label": key[0], "target_load": key[1], "seed": key[2],
                "stage": path.parent.name,
                "manifest_path": str(path), "baseline_records": loaded_records,
            }
    if errors:
        raise PreflightError("Phase 4 manifest audit failed:\n- " + "\n- ".join(errors))
    if len(grouped) != 33:
        raise PreflightError(f"Expected exactly 33 unique Phase 4 configurations; found {len(grouped)}")
    expected_keys = expected_phase4_configuration_keys()
    actual_keys = set(grouped)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise PreflightError(f"Phase 4 matrix coverage mismatch; missing={missing}; unexpected={unexpected}")
    return sorted(grouped.values(), key=lambda c: (c["trace_label"], c["target_load"], c["seed"]))


def _csv_record_count(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8") as source:
        return max(0, sum(1 for _ in csv.reader(source)) - 1)


def create_unique_run_directory(output_parent: str | Path, run_id: str | None = None) -> Path:
    """Create a dedicated run directory without overwriting any prior output."""
    if run_id is None:
        run_id = "run-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path(output_parent).resolve() / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def decision_accounting(summary: dict) -> dict:
    """Keep valid model selections distinct from invalid responses/fallbacks."""
    return {
        "total_decisions": int(summary.get("total_decisions", 0)),
        "valid_laya_decisions": int(summary.get("valid_decisions", 0)),
        "invalid_responses": int(summary.get("invalid_responses", 0)),
        "fallback_decisions": int(summary.get("fallback_decisions", 0)),
        "model_failures": int(summary.get("model_failures", 0)),
    }


def _expected_seeds(config: dict) -> dict:
    records = config["baseline_records"]
    first = records[0]["metadata"]
    trace = first.get("trace", {})
    return {
        "environment_seed": int(first["environment_seed"]),
        "workload_seed": int(trace["workload_seed"]),
        "task_attribute_seed": int(trace["task_attribute_seed"]),
    }


def metadata_difference_paths(expected: dict, actual: dict, ignored_fields: set[str] | None = None) -> list[str]:
    """Return JSON paths whose values or JSON types differ."""
    ignored_fields = ignored_fields or set()
    differences: list[str] = []

    def walk(left, right, path):
        if type(left) is not type(right):
            differences.append(path or "<root>")
            return
        if isinstance(left, dict):
            keys = (set(left) | set(right)) - (ignored_fields if not path else set())
            for key in sorted(keys):
                child = f"{path}.{key}" if path else str(key)
                if key not in left or key not in right:
                    differences.append(child)
                else:
                    walk(left[key], right[key], child)
        elif isinstance(left, list):
            if len(left) != len(right):
                differences.append(path)
            for index, (a, b) in enumerate(zip(left, right)):
                walk(a, b, f"{path}[{index}]")
        elif left != right:
            differences.append(path)

    walk(expected, actual, "")
    return differences


def canonical_comparison_fingerprint(schedule, historical_input_path: str) -> str:
    """Fingerprint a copy using the historical input path, without mutation.

    The official fingerprint algorithm is unchanged. Canonicalization replaces
    only the host-specific absolute dataset path; callers must first validate
    that every other metadata field matches the historical metadata.
    """
    if not isinstance(historical_input_path, str) or not historical_input_path:
        raise ValueError("Historical input_path must be a non-empty string")
    metadata = json.loads(schedule.metadata_json)
    if not isinstance(metadata, dict) or not isinstance(metadata.get("input_path"), str):
        raise ValueError("Regenerated schedule metadata must contain a string input_path")
    metadata_copy = copy.deepcopy(metadata)
    metadata_copy["input_path"] = historical_input_path
    canonical_schedule = replace(
        schedule, metadata_json=json.dumps(metadata_copy, sort_keys=True)
    )
    return schedule_fingerprint(canonical_schedule)


def preflight_one(config: dict, schedule_builder: Callable = build_workload_schedule) -> dict:
    """Regenerate without executing an environment and compare every policy record."""
    key = tuple(config[name] for name in CONFIG_KEY_FIELDS)
    records = config["baseline_records"]
    reference = records[0]["metadata"]
    reference_trace = reference.get("trace", {})
    seeds = _expected_seeds(config)
    checks: list[dict] = []

    # Check all recorded run metadata and task tables before trusting the hash.
    expected_hashes = set()
    for row in records:
        record = row["manifest_record"]
        metadata = row["metadata"]
        policy = record.get("algorithm")
        artifact = Path(row["artifact_directory"])
        expected_hashes.add(record.get("schedule_sha256"))
        checks.append({"check": f"{policy}:manifest_run_metadata_hash",
                       "pass": record.get("schedule_sha256") == metadata.get("schedule_sha256"),
                       "expected": record.get("schedule_sha256"),
                       "actual": metadata.get("schedule_sha256")})
        for field, expected in (("trace_label", config["trace_label"]),
                                ("target_load", config["target_load"]),
                                ("seed", config["seed"]),
                                ("environment_seed", seeds["environment_seed"]),
                                ("workload_seed", seeds["workload_seed"]),
                                ("task_attribute_seed", seeds["task_attribute_seed"])):
            checks.append({"check": f"{policy}:manifest.{field}",
                           "pass": record.get(field) == expected,
                           "expected": expected, "actual": record.get(field)})
        baseline_trace = metadata.get("trace", {})
        trace_differences = metadata_difference_paths(reference_trace, baseline_trace)
        checks.append({"check": f"{policy}:baseline_trace_metadata_compatible",
                       "pass": not trace_differences,
                       "expected": reference_trace, "actual": baseline_trace,
                       "differing_fields": trace_differences})
        for field, expected in (("environment_seed", seeds["environment_seed"]),
                                ("scheduled_tasks", reference.get("scheduled_tasks")),
                                ("simulation_time_step_ms", reference.get("simulation_time_step_ms")),
                                ("arrival_horizon_ms", reference.get("arrival_horizon_ms")),
                                ("drain_timeout_ms", reference.get("drain_timeout_ms"))):
            checks.append({"check": f"{policy}:{field}", "pass": metadata.get(field) == expected,
                           "expected": expected, "actual": metadata.get(field)})
        for field, expected in (("workload_seed", seeds["workload_seed"]),
                                ("task_attribute_seed", seeds["task_attribute_seed"]),
                                ("simulation_seed", seeds["environment_seed"])):
            checks.append({"check": f"{policy}:trace.{field}",
                           "pass": reference_trace.get(field) == expected,
                           "expected": expected, "actual": reference_trace.get(field)})
        task_csv = artifact / "task_metrics.csv"
        actual_rows = _csv_record_count(task_csv) if task_csv.is_file() else None
        expected_rows = metadata.get("scheduled_tasks")
        checks.append({"check": f"{policy}:task_metrics_rows", "pass": actual_rows == expected_rows,
                       "expected": expected_rows, "actual": actual_rows,
                       "path": str(task_csv)})
        checks.append({"check": f"{policy}:recorded_arrival_count",
                       "pass": metadata.get("actual_arrived_tasks") == expected_rows,
                       "expected": expected_rows,
                       "actual": metadata.get("actual_arrived_tasks")})

    historical_input_paths = [row["metadata"].get("trace", {}).get("input_path") for row in records]
    checks.append({"check": "baseline_input_paths_agree",
                   "pass": all(isinstance(value, str) and value for value in historical_input_paths)
                   and len(set(historical_input_paths)) == 1,
                   "expected": "one shared historical input_path across baseline policies",
                   "actual": historical_input_paths})
    checks.append({"check": "baseline_schedule_hashes_agree",
                   "pass": len(expected_hashes) == 1 and None not in expected_hashes,
                   "expected": "one identical non-null hash across three policies",
                   "actual": sorted(str(value) for value in expected_hashes)})

    # Preserve the historical None default. Passing the resolved trace horizon
    # as a float changes metadata bytes and therefore the historical hash.
    schedule = schedule_builder(
        seed=seeds["environment_seed"], trace_label=config["trace_label"],
        target_load_level=config["target_load"], workload_seed=seeds["workload_seed"],
        task_attribute_seed=seeds["task_attribute_seed"],
        trace_start_offset_ms=reference_trace.get("trace_start_offset_ms", 0.0),
        trace_end_offset_ms=None,
        trace_end_policy=reference_trace.get("trace_end_policy", "stop_at_last_bucket_end"),
        drain_timeout_ms=reference.get("drain_timeout_ms", DRAIN_TIMEOUT_MS),
        persist_metadata=False,
    )
    raw_hash = schedule_fingerprint(schedule) if schedule is not None else None
    expected_hash = next(iter(expected_hashes)) if len(expected_hashes) == 1 else None
    historical_input_path = historical_input_paths[0] if historical_input_paths else None
    canonical_hash = (canonical_comparison_fingerprint(schedule, historical_input_path)
                      if schedule is not None and isinstance(historical_input_path, str) else None)
    checks.append({"check": "raw_regenerated_schedule_sha256",
                   "pass": raw_hash is not None,
                   "expected": "reported diagnostically; comparison uses canonical fingerprint",
                   "actual": raw_hash})
    for row in records:
        policy = row["manifest_record"].get("algorithm")
        historical = row["manifest_record"].get("schedule_sha256")
        checks.append({"check": f"canonical_hash_matches_{policy}",
                       "pass": canonical_hash == historical,
                       "expected": historical, "actual": canonical_hash})
    actual_trace = json.loads(schedule.metadata_json) if schedule is not None else None
    trace_differences = metadata_difference_paths(reference_trace, actual_trace or {}, {"input_path"})
    baseline_metadata_compatible = not any(
        not check["pass"] for check in checks
        if check["check"].endswith("baseline_trace_metadata_compatible")
    )
    baseline_paths_agree = all(isinstance(value, str) and value for value in historical_input_paths) \
        and len(set(historical_input_paths)) == 1
    input_path_changed = bool(actual_trace and historical_input_path != actual_trace.get("input_path"))
    regenerated_path_valid = bool(actual_trace) and isinstance(actual_trace.get("input_path"), str) \
        and bool(actual_trace.get("input_path"))
    canonical_matches_all = all(
        canonical_hash == row["manifest_record"].get("schedule_sha256") for row in records
    )
    checks.append({"check": "trace_metadata_equal_except_input_path",
                   "pass": not trace_differences,
                   "expected": reference_trace, "actual": actual_trace,
                   "differing_fields": trace_differences,
                   "normalized_field": "input_path"})
    checks.append({"check": "historical_input_path_available",
                   "pass": isinstance(historical_input_path, str) and bool(historical_input_path),
                   "expected": "non-empty historical trace.input_path",
                   "actual": historical_input_path})
    checks.append({"check": "regenerated_input_path_available",
                   "pass": bool(actual_trace) and isinstance(actual_trace.get("input_path"), str)
                   and bool(actual_trace.get("input_path")),
                   "expected": "non-empty regenerated trace.input_path",
                   "actual": actual_trace.get("input_path") if actual_trace else None})
    checks.append({"check": "raw_hash_difference_explained_by_input_path",
                   "pass": raw_hash == expected_hash or (
                       not trace_differences and baseline_metadata_compatible
                       and baseline_paths_agree and input_path_changed and canonical_matches_all
                   ),
                   "expected": "raw hash matches, or only input_path differs and canonical hash matches all baselines",
                   "actual": {"raw_hash": raw_hash, "historical_hash": expected_hash,
                              "input_path_changed": input_path_changed,
                              "non_path_metadata_differences": trace_differences,
                              "canonical_matches_all_baselines": canonical_matches_all}})
    expected_count = reference.get("scheduled_tasks")
    actual_count = len(schedule.events) if schedule is not None else None
    checks.append({"check": "regenerated_task_count", "pass": actual_count == expected_count,
                   "expected": expected_count, "actual": actual_count})
    checks.append({"check": "schedule_bounds_and_interval",
                   "pass": schedule is not None
                   and schedule.start_ms == int(reference_trace.get("trace_start_offset_ms", 0))
                   and schedule.end_ms == reference.get("arrival_horizon_ms")
                   and schedule.interval_ms == reference_trace.get("simulation_interval_ms"),
                   "expected": {"start_ms": reference_trace.get("trace_start_offset_ms", 0),
                                "end_ms": reference.get("arrival_horizon_ms"),
                                "interval_ms": reference_trace.get("simulation_interval_ms")},
                   "actual": ({"start_ms": schedule.start_ms, "end_ms": schedule.end_ms,
                               "interval_ms": schedule.interval_ms} if schedule is not None else None)})
    checks.append({"check": "trace_configuration_identity",
                   "pass": bool(actual_trace)
                   and actual_trace.get("trace_label") == config["trace_label"]
                   and actual_trace.get("selected_metric") == "providerRPC_MCR"
                   and actual_trace.get("selected_service_id") == TRACE_CONFIGS[config["trace_label"]]["service_id"]
                   and actual_trace.get("selected_instance_id") == TRACE_CONFIGS[config["trace_label"]]["instance_id"]
                   and actual_trace.get("kappa") == reference_trace.get("kappa"),
                   "expected": {"trace": config["trace_label"], "metric": "providerRPC_MCR",
                                "kappa": reference_trace.get("kappa")},
                   "actual": ({k: actual_trace.get(k) for k in
                               ("trace_label", "selected_metric", "selected_service_id",
                                "selected_instance_id", "kappa")} if actual_trace else None)})
    failures = [item for item in checks if not item["pass"]]
    return {"configuration": {k: config[k] for k in CONFIG_KEY_FIELDS},
            "status": "PASS" if not failures else "FAIL", "checks": checks,
            "failure_count": len(failures),
            "raw_regenerated_fingerprint": raw_hash,
            "canonical_comparison_fingerprint": canonical_hash,
            "historical_baseline_fingerprint": expected_hash,
            "input_path_changed": input_path_changed,
            "normalized_fields": ["input_path"],
            "only_input_path_normalized": not trace_differences and baseline_metadata_compatible
            and baseline_paths_agree and regenerated_path_valid,
            "regenerated_schedule_sha256": canonical_hash,
            "scheduled_tasks": actual_count, "seed_bundle": seeds,
            "trace_metadata": actual_trace}


def run_global_preflight(configurations: list[dict], schedule_builder: Callable = build_workload_schedule) -> dict:
    """Run every configuration's checks and return only after the complete gate."""
    if len(configurations) != 33:
        raise PreflightError(f"Refusing execution: expected 33 configurations, got {len(configurations)}")
    keys = [tuple(config.get(name) for name in CONFIG_KEY_FIELDS) for config in configurations]
    if len(set(keys)) != 33 or set(keys) != expected_phase4_configuration_keys():
        raise PreflightError("Refusing execution: configuration list is duplicated or differs from the Phase 4 matrix")
    results = []
    for config in configurations:
        try:
            results.append(preflight_one(config, schedule_builder))
        except Exception as exc:
            results.append({
                "configuration": {k: config.get(k) for k in CONFIG_KEY_FIELDS},
                "status": "FAIL", "failure_count": 1,
                "checks": [{"check": "preflight_execution", "pass": False,
                            "expected": "schedule regeneration and metadata validation",
                            "actual": f"{type(exc).__name__}: {exc}"}],
                "error": f"{type(exc).__name__}: {exc}",
            })
    passed = sum(item["status"] == "PASS" for item in results)
    return {"status": "PASS" if passed == 33 else "FAIL", "configuration_count": len(results),
            "pass_count": passed, "fail_count": len(results) - passed,
            "results": results}


def _load_laya_package_version() -> str | None:
    try:
        return importlib.metadata.version("laya")
    except importlib.metadata.PackageNotFoundError:
        return None


def laya_provenance(agent: LAYAAgent) -> dict:
    return {
        "model_id": agent.model_id,
        "checkpoint_revision_or_hash": None,
        "checkpoint_revision_or_hash_status": (
            "Unavailable: the configured native LAYA loader does not expose a verified immutable revision/hash."
        ),
        "package": "laya",
        "package_version": _load_laya_package_version(),
        "device": agent.device,
        "backend": agent.backend,
        "choice_interface": "native typed choice via system_one",
        "fallback_action": agent.fallback_action,
        "inference_configuration": {
            "question_id": "destination", "generation_parameters": "Not exposed/configurable through the verified adapter interface",
        },
    }


def join_policy_records(laya_records: list[dict], baseline_records: list[dict]) -> list[dict]:
    """Join LAYA and baseline artifact rows by trace/load/seed/schedule hash."""
    keys = ("trace_label", "target_load", "seed", "schedule_sha256")
    indexed: dict[tuple, list[dict]] = {}
    for row in baseline_records:
        key = tuple(row.get(name) for name in keys)
        indexed.setdefault(key, []).append(row)
    output = []
    for laya in laya_records:
        key = tuple(laya.get(name) for name in keys)
        matches = indexed.get(key, [])
        output.append({**{name: laya.get(name) for name in keys},
                       "algorithm": "LAYAAgent", "artifact_directory": laya.get("artifact_directory"),
                       "paired_baseline_count": len(matches),
                       "paired_baseline_algorithms": sorted(row.get("algorithm", "") for row in matches),
                       "baseline_artifact_directories": [row.get("artifact_directory") for row in matches]})
        for baseline in matches:
            output.append({**{name: baseline.get(name) for name in keys},
                           "algorithm": baseline.get("algorithm"),
                           "artifact_directory": baseline.get("artifact_directory"),
                           "paired_baseline_count": None, "paired_baseline_algorithms": None,
                           "baseline_artifact_directories": None})
    return output


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_preflight_report(path: Path, result: dict) -> None:
    lines = ["# Phase 4 LAYA schedule preflight", "",
             f"Status: **{result.get('status')}**",
             f"Configurations: {result.get('configuration_count', 0)}; "
             f"PASS: {result.get('pass_count', 0)}; FAIL: {result.get('fail_count', 0)}", "",
             "The canonical comparison fingerprint substitutes only the historical baseline `input_path` "
             "for hashing. The runtime schedule metadata and emitted artifacts retain the current input path. "
             "All other trace metadata and the complete ordered event sequence remain fingerprinted and validated.", ""]
    for item in result.get("results", []):
        config = item.get("configuration", {})
        lines.append(f"## {item.get('status')}: {config.get('trace_label')} / "
                     f"{config.get('target_load')} / seed {config.get('seed')}")
        lines.extend([
            f"- Raw regenerated fingerprint: `{item.get('raw_regenerated_fingerprint')}`",
            f"- Canonical comparison fingerprint: `{item.get('canonical_comparison_fingerprint')}`",
            f"- Historical baseline fingerprint: `{item.get('historical_baseline_fingerprint')}`",
            f"- Input path changed: `{item.get('input_path_changed')}`; only normalized field: `input_path` "
            f"(metadata compatibility: `{item.get('only_input_path_normalized')}`)",
        ])
        for check in item.get("checks", []):
            if not check.get("pass"):
                lines.append(f"- FAIL `{check.get('check')}`: expected `{check.get('expected')}`, "
                             f"actual `{check.get('actual')}`")
        if item.get("error"):
            lines.append(f"- Error: `{item['error']}`")
        lines.append("")
    if result.get("error"):
        lines.extend(["## Preflight error", "", result["error"], ""])
    lines.extend(["Episodes executed by preflight: **0**", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _episode_directory(run_dir: Path, config: dict) -> Path:
    return (run_dir / "episodes" / "laya" / "LAYAAgent" / config["trace_label"]
            / f"load_{config['target_load']:.2f}" / f"seed_{config['seed']}" / "episode_001")


def _validate_episode(config: dict, canonical_hash: str, raw_hash: str, schedule_count: int,
                      output_dir: Path, agent: LAYAAgent) -> dict:
    checks = []
    for filename in REQUIRED_EPISODE_FILES:
        checks.append({"check": f"artifact:{filename}", "pass": (output_dir / filename).is_file()})
    if not all(item["pass"] for item in checks):
        return {"status": "FAIL", "configuration": {k: config[k] for k in CONFIG_KEY_FIELDS},
                "checks": checks}
    summary = _read_json(output_dir / "episode_summary.json")
    metadata = _read_json(output_dir / "run_metadata.json")
    laya_summary = _read_json(output_dir / "laya_agent_summary.json")
    counts = summary.get("counts", {})
    task_rows = _csv_record_count(output_dir / "task_metrics.csv")
    decision_rows = _csv_record_count(output_dir / "laya_decisions.csv")
    timeseries_rows = _csv_record_count(output_dir / "timeseries_metrics.csv")
    checks.extend([
        {"check": "raw_schedule_hash", "pass": metadata.get("schedule_sha256") == raw_hash,
         "expected": raw_hash, "actual": metadata.get("schedule_sha256")},
        {"check": "scheduled_count", "pass": counts.get("scheduled_tasks") == schedule_count,
         "expected": schedule_count, "actual": counts.get("scheduled_tasks")},
        {"check": "arrived_and_task_rows", "pass": counts.get("arrived_tasks") == task_rows == schedule_count,
         "expected": schedule_count, "actual": {"arrived": counts.get("arrived_tasks"), "task_rows": task_rows}},
        {"check": "laya_decision_accounting", "pass": decision_rows == laya_summary.get("total_decisions")
         and laya_summary.get("valid_decisions", 0) + laya_summary.get("fallback_decisions", 0) == decision_rows,
         "expected": "decision CSV rows = total = valid + fallback",
         "actual": {"csv_rows": decision_rows, **laya_summary}},
        {"check": "timeseries_step_count", "pass": timeseries_rows == counts.get("simulation_steps")
         and metadata.get("actual_steps") == counts.get("simulation_steps"),
         "expected": counts.get("simulation_steps"),
         "actual": {"timeseries_rows": timeseries_rows, "metadata_steps": metadata.get("actual_steps")}},
        {"check": "horizon_timestep_drain", "pass":
         metadata.get("simulation_time_step_ms") == reference_time_step(config)
         and metadata.get("arrival_horizon_ms") == reference_horizon(config)
         and metadata.get("drain_timeout_ms") == reference_drain(config),
         "expected": {"time_step_ms": reference_time_step(config),
                      "arrival_horizon_ms": reference_horizon(config),
                      "drain_timeout_ms": reference_drain(config)},
         "actual": {"time_step_ms": metadata.get("simulation_time_step_ms"),
                    "arrival_horizon_ms": metadata.get("arrival_horizon_ms"),
                    "drain_timeout_ms": metadata.get("drain_timeout_ms")}},
        {"check": "configuration_identity", "pass": metadata.get("trace", {}).get("trace_label") == config["trace_label"]
         and metadata.get("load_target") == config["target_load"]
         and metadata.get("environment_seed") == config["seed"],
         "expected": {k: config[k] for k in CONFIG_KEY_FIELDS},
         "actual": {"trace_label": metadata.get("trace", {}).get("trace_label"),
                    "target_load": metadata.get("load_target"), "seed": metadata.get("environment_seed")}},
    ])
    # Keep the runtime's real input_path untouched. Store both fingerprints;
    # schedule_sha256 is the canonical historical key used for paired joins.
    metadata["schedule_sha256_raw"] = raw_hash
    metadata["schedule_sha256_canonical"] = canonical_hash
    metadata["schedule_sha256"] = canonical_hash
    metadata["laya_provenance"] = laya_provenance(agent)
    _write_json(output_dir / "run_metadata.json", metadata)
    return {"status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
            "configuration": {k: config[k] for k in CONFIG_KEY_FIELDS},
            "artifact_directory": str(output_dir), "checks": checks,
            "raw_regenerated_fingerprint": raw_hash,
            "canonical_comparison_fingerprint": canonical_hash,
            "valid_laya_decisions": laya_summary.get("valid_decisions"),
            "invalid_responses": laya_summary.get("invalid_responses"),
            "fallback_decisions": laya_summary.get("fallback_decisions"),
            "model_load_latency_ms": laya_summary.get("model_load_latency_ms")}


def execute_matrix(configurations: list[dict], run_dir: Path, preflight: dict,
                   schedule_builder: Callable = build_workload_schedule,
                   environment_builder: Callable = make_env,
                   episode_runner: Callable = run_agent,
                   agent: LAYAAgent | None = None,
                   dependency_check: Callable = check_laya_dependency) -> dict:
    """Enforce a complete preflight before creating the first LAYA episode."""
    if preflight.get("status") != "PASS" or preflight.get("pass_count") != 33:
        raise PreflightError("The complete 33-configuration schedule gate did not pass; zero episodes executed")
    dependency_check()
    agent = agent or LAYAAgent(model_id="convaiinnovations/laya", device="cuda", backend="eager")
    records = []
    baseline_records = [r["manifest_record"] | {"artifact_directory": r["artifact_directory"]}
                       for config in configurations for r in config["baseline_records"]]
    for index, config in enumerate(configurations, 1):
        seeds = _expected_seeds(config)
        reference = config["baseline_records"][0]["metadata"]
        trace_meta = reference["trace"]
        # Keep end_offset as None: explicit resolved horizons alter historical
        # schedule metadata serialization even when event times are identical.
        schedule = schedule_builder(
            seed=seeds["environment_seed"], trace_label=config["trace_label"],
            target_load_level=config["target_load"], workload_seed=seeds["workload_seed"],
            task_attribute_seed=seeds["task_attribute_seed"],
            trace_start_offset_ms=trace_meta.get("trace_start_offset_ms", 0.0),
            trace_end_offset_ms=None,
            trace_end_policy=trace_meta.get("trace_end_policy", "stop_at_last_bucket_end"),
            drain_timeout_ms=reference.get("drain_timeout_ms", DRAIN_TIMEOUT_MS),
            persist_metadata=False,
        )
        expected_result = preflight["results"][index - 1]
        historical_path = config["baseline_records"][0]["metadata"]["trace"]["input_path"]
        raw_hash = schedule_fingerprint(schedule)
        canonical_hash = canonical_comparison_fingerprint(schedule, historical_path)
        if (raw_hash != expected_result["raw_regenerated_fingerprint"]
                or canonical_hash != expected_result["canonical_comparison_fingerprint"]):
            raise PreflightError(
                f"Schedule changed after global preflight for {config}: "
                f"raw={raw_hash}, canonical={canonical_hash}"
            )
        env = environment_builder(seed=seeds["environment_seed"], workload_schedule=schedule,
                                  drain_timeout_ms=reference.get("drain_timeout_ms", DRAIN_TIMEOUT_MS))
        episode_runner(agent, env, 1, phase3_output_root=str(run_dir / "episodes"),
                       phase3_experiment_id="laya", phase3_load_target=config["target_load"])
        output_dir = _episode_directory(run_dir, config)
        validation = _validate_episode(
            config, canonical_hash, raw_hash, len(schedule.events), output_dir, agent
        )
        record = {**{k: config[k] for k in CONFIG_KEY_FIELDS}, **seeds,
                  "schedule_sha256": canonical_hash,
                  "schedule_sha256_raw": raw_hash,
                  "schedule_sha256_canonical": canonical_hash,
                  "artifact_directory": str(output_dir),
                  "validation_status": validation["status"], "validation": validation}
        records.append(record)
        manifest = _read_json(run_dir / "matrix_manifest.json")
        manifest["episodes_completed"] = len(records)
        manifest["episodes"].append(record)
        manifest["status"] = "running"
        _write_json(run_dir / "matrix_manifest.json", manifest)
        print(f"LAYA episode {index}/33: {config['trace_label']} load={config['target_load']:.2f} seed={config['seed']} [{validation['status']}]")
    baseline_index = []
    for row in join_policy_records(records, baseline_records):
        baseline_index.append(row)
    _write_json(run_dir / "matrix_validation.json", {
        "status": "PASS" if all(r["validation_status"] == "PASS" for r in records) else "FAIL",
        "expected_episodes": 33, "completed_episodes": len(records),
        "passed_episodes": sum(r["validation_status"] == "PASS" for r in records),
        "failed_episodes": sum(r["validation_status"] != "PASS" for r in records),
        "episodes": [r["validation"] for r in records],
    })
    with (run_dir / "paired_comparison_index.csv").open("w", newline="", encoding="utf-8") as output:
        fields = ["trace_label", "target_load", "seed", "schedule_sha256", "algorithm",
                  "artifact_directory", "paired_baseline_count", "paired_baseline_algorithms",
                  "baseline_artifact_directories"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in baseline_index:
            row = dict(row)
            for field in ("paired_baseline_algorithms", "baseline_artifact_directories"):
                if row.get(field) is not None:
                    row[field] = json.dumps(row[field], separators=(",", ":"))
            writer.writerow(row)
    return records


def reference_time_step(config: dict):
    return config["baseline_records"][0]["metadata"].get("simulation_time_step_ms")


def reference_horizon(config: dict):
    return config["baseline_records"][0]["metadata"].get("arrival_horizon_ms")


def reference_drain(config: dict):
    return config["baseline_records"][0]["metadata"].get("drain_timeout_ms")


def preflight_then_execute(configurations: list[dict], run_dir: Path,
                           schedule_builder: Callable = build_workload_schedule,
                           **execute_kwargs) -> tuple[dict, list[dict]]:
    """Convenience orchestration that cannot start episodes before global PASS."""
    preflight = run_global_preflight(configurations, schedule_builder)
    if preflight["status"] != "PASS":
        raise PreflightError("Global schedule preflight failed; zero episodes executed")
    records = execute_matrix(configurations, run_dir, preflight,
                             schedule_builder=schedule_builder, **execute_kwargs)
    return preflight, records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run LAYA on the 33 historical Phase 4 schedules.")
    parser.add_argument("--dry-run", action="store_true", help="Run the complete schedule preflight only; do not load LAYA or execute episodes.")
    parser.add_argument("--model", default=os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya"))
    parser.add_argument("--device", default=os.getenv("LAYA_DEVICE", "cuda"))
    parser.add_argument("--backend", default=os.getenv("LAYA_BACKEND", "eager"))
    parser.add_argument("--fallback-action", type=int, default=int(os.getenv("LAYA_FALLBACK_ACTION", "0")))
    parser.add_argument("--output-parent", type=Path, default=PHASE4_ROOT / "laya_matrix")
    args = parser.parse_args(argv)

    run_dir = create_unique_run_directory(args.output_parent)
    run_id = run_dir.name
    manifest_paths = discover_baseline_manifests(PHASE4_ROOT)
    manifest = {"status": "preflight", "run_id": run_id,
                "source_manifests": [str(p.resolve()) for p in manifest_paths],
                "algorithms": ["LAYAAgent"], "episode_count_expected": 33,
                "episodes_completed": 0, "episodes": [], "dry_run": args.dry_run,
                "laya_configuration": {"model_id": args.model, "device": args.device,
                                        "backend": args.backend, "fallback_action": args.fallback_action}}
    _write_json(run_dir / "matrix_manifest.json", manifest)
    try:
        configurations = load_phase4_configurations(manifest_paths)
        preflight = run_global_preflight(configurations)
    except Exception as exc:
        preflight = {"status": "FAIL", "configuration_count": 0, "pass_count": 0,
                     "fail_count": 1, "error": f"{type(exc).__name__}: {exc}", "results": []}
    _write_json(run_dir / "preflight_validation.json", preflight)
    _write_preflight_report(run_dir / "preflight_report.md", preflight)
    manifest["configuration_count"] = preflight.get("configuration_count", 0)
    manifest["preflight_status"] = preflight["status"]
    if preflight["status"] != "PASS":
        manifest["status"] = "aborted_preflight"
        manifest["diagnostic"] = preflight.get("error", "At least one configuration failed validation")
        _write_json(run_dir / "matrix_manifest.json", manifest)
        _write_json(run_dir / "matrix_validation.json", {
            "status": "NOT_RUN_PREFLIGHT_FAILED", "expected_episodes": 33,
            "completed_episodes": 0, "preflight_status": "FAIL",
            "detail": "No LAYA episodes were started because the all-33 gate failed.",
        })
        print(f"Preflight failed; zero episodes executed. Diagnostic: {run_dir / 'preflight_validation.json'}")
        return 2
    if args.dry_run:
        manifest["status"] = "preflight_passed_dry_run"
        _write_json(run_dir / "matrix_manifest.json", manifest)
        _write_json(run_dir / "matrix_validation.json", {
            "status": "NOT_RUN_DRY_RUN", "expected_episodes": 33,
            "completed_episodes": 0, "preflight_status": "PASS",
            "detail": "All schedules verified; episode execution was explicitly disabled.",
        })
        print(f"All 33 schedules passed. No LAYA episode executed. Output: {run_dir}")
        return 0

    try:
        check_laya_dependency()
        agent = LAYAAgent(model_id=args.model, device=args.device, backend=args.backend,
                          fallback_action=args.fallback_action)
        manifest["laya_provenance"] = laya_provenance(agent)
        _write_json(run_dir / "matrix_manifest.json", manifest)
        records = execute_matrix(configurations, run_dir, preflight, agent=agent,
                                 dependency_check=lambda: None)
        manifest = _read_json(run_dir / "matrix_manifest.json")
        manifest["status"] = "completed" if all(r["validation_status"] == "PASS" for r in records) else "completed_with_validation_failures"
        manifest["episodes"] = records
        manifest["episodes_completed"] = len(records)
        _write_json(run_dir / "matrix_manifest.json", manifest)
    except Exception as exc:
        manifest = _read_json(run_dir / "matrix_manifest.json")
        manifest["status"] = "execution_failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(run_dir / "matrix_manifest.json", manifest)
        completed = manifest.get("episodes", [])
        _write_json(run_dir / "matrix_validation.json", {
            "status": "INCOMPLETE", "expected_episodes": 33,
            "completed_episodes": len(completed), "error": manifest["error"],
            "completed_episode_statuses": [row.get("validation_status") for row in completed],
        })
        print(f"Execution stopped with an error: {exc}; artifacts: {run_dir}")
        return 3
    print(f"LAYA Phase 4 matrix complete: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
