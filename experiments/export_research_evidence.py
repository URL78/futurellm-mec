"""Export validated, compact Phase 4 LAYA research evidence.

The exporter is artifact-only: it never loads LAYA, starts a simulator, or
changes source experiment artifacts. Each episode's complete task and decision
rows are joined by task_id and compressed independently.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE4_ROOT = PROJECT_ROOT / "experiments" / "results" / "phase4"
DEFAULT_LAYA_RUN = PHASE4_ROOT / "laya_matrix" / "run-20261129T143613.921563Z"
DEFAULT_ANALYSIS = PHASE4_ROOT / "laya_analysis" / "laya-comparison-20261130T133956.877899Z"
DEFAULT_COUNTERFACTUAL = PROJECT_ROOT / "experiments" / "results" / "laya_counterfactual" / "run-20261128T180754.281663Z"
DEFAULT_INFERENCE = PROJECT_ROOT / "experiments" / "results" / "laya_validation" / "run-20261128T174921.427938Z"
DEFAULT_OUTPUT = PROJECT_ROOT / "research_evidence_export"

POLICIES = ("LAYAAgent", "RandomAgent", "RoundRobinAgent", "GreedyAgent")
TRACES = ("stable", "variable", "transition")
EXPECTED_CONFIGS = {
    *(("stable", .10, seed) for seed in (42, 43, 44)),
    *((trace, .10, seed) for trace in ("variable", "transition") for seed in (42, 43, 44)),
    *((trace, load, seed) for load in (.40, .70) for trace in TRACES for seed in (42, 43, 44)),
    *((trace, .85, seed) for trace in TRACES for seed in (42, 43)),
}

EPISODE_FILES = (
    "episode_summary.json", "task_metrics.csv", "resource_metrics.csv",
    "run_metadata.json", "laya_decisions.csv", "laya_agent_summary.json",
)
TASK_REQUIRED = {
    "task_id", "arrival_time_ms", "outcome", "accepted", "destination",
    "attempted_destination", "response_time_ms", "deadline_missed", "service_id",
    "instance_ids", "observation_timestamp_ms", "observed_metric",
    "observed_mcr_calls_per_second", "arrival_rate_calls_per_second",
}
DECISION_REQUIRED = {
    "task_id", "action", "selected_destination", "valid_laya_decision",
    "model_choice_raw", "fallback_used", "fallback_reason", "inference_latency_ms",
    "decision_wall_latency_ms", "probabilities", "confidence", "answer_confidence",
    "criteria_order", "model_id", "device", "backend",
}
COMPACT_ANALYSIS_FILES = (
    "analysis_report.md", "episode_metrics.csv", "paired_comparisons.csv",
    "paired_summary.csv", "stratified_summary.csv", "destination_analysis.csv",
    "decision_overhead.csv", "analysis_metadata.json", "validation_report.json",
)
ANALYSIS_PLOTS = (
    "completion_ratio_by_trace_load.svg", "deadline_miss_ratio_by_trace_load.svg",
    "throughput_by_trace_load.svg", "p95_latency_by_trace_load.svg",
    "paired_deadline_miss_by_trace_load.svg", "paired_completion_by_trace_load.svg",
    "paired_p95_by_trace_load.svg", "laya_destinations_by_trace_load.svg",
    "resource_cpu_utilization.svg",
)
DIAGNOSTIC_FILES = {
    "counterfactual": (
        "counterfactual_report.md", "validation_metadata.json", "counterfactual_summary.json",
        "scenario_predictions.csv",
    ),
    "inference": (
        "validation_report.md", "validation_metadata.json", "latency_summary.json",
        "repeatability_results.csv", "state_sensitivity_results.csv", "option_order_results.csv",
    ),
}


class ExportError(RuntimeError):
    """Raised when evidence is incomplete, inconsistent, or unsafe to export."""


def _read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"Cannot read JSON evidence {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ExportError(f"Expected a JSON object in {path}")
    return value


def _required_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ExportError(f"Required evidence is missing or empty: {path}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expected_key(trace: Any, load: Any, seed: Any) -> tuple[str, float, int]:
    try:
        key = (str(trace), round(float(load), 2), int(seed))
    except (TypeError, ValueError) as exc:
        raise ExportError(f"Invalid episode identity: trace={trace!r}, load={load!r}, seed={seed!r}") from exc
    return key


def _episode_path(run_dir: Path, record: dict) -> Path:
    recorded = Path(str(record.get("artifact_directory", "")))
    if recorded.is_dir():
        return recorded
    trace, load, seed = record.get("trace_label"), record.get("target_load"), record.get("seed")
    if trace is None or load is None or seed is None:
        raise ExportError(f"Manifest episode has no usable artifact path or identity: {record}")
    candidate = (run_dir / "episodes" / "laya" / "LAYAAgent" / str(trace)
                 / f"load_{float(load):.2f}" / f"seed_{int(seed)}" / "episode_001")
    if candidate.is_dir():
        return candidate
    raise ExportError(
        f"Episode artifact directory is unavailable; manifest path={record.get('artifact_directory')!r}, "
        f"attempted={candidate}"
    )


def _load_csv_header(path: Path, required: set[str]) -> list[str]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ExportError(f"CSV has no header: {path}") from exc
    missing = sorted(required - set(header))
    if missing:
        raise ExportError(f"Missing required columns in {path}: {missing}")
    if len(header) != len(set(header)):
        raise ExportError(f"Duplicate CSV column names in {path}")
    return header


def _read_index_csv(path: Path, required: set[str]) -> tuple[list[str], dict[str, dict]]:
    header = _load_csv_header(path, required)
    indexed: dict[str, dict] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        for line_number, row in enumerate(reader, start=2):
            task_id = (row.get("task_id") or "").strip()
            if not task_id:
                raise ExportError(f"Empty task_id in {path}, row {line_number}")
            if task_id in indexed:
                raise ExportError(f"Duplicate task_id {task_id!r} in {path}, row {line_number}")
            indexed[task_id] = row
    return header, indexed


def _validate_sources(run_dir: Path, analysis_dir: Path, counterfactual_dir: Path,
                      inference_dir: Path) -> tuple[dict, dict, list[dict], list[dict]]:
    for directory in (run_dir, analysis_dir, counterfactual_dir, inference_dir):
        if not directory.is_dir():
            raise ExportError(f"Evidence directory does not exist: {directory}")
    matrix = _read_json(run_dir / "matrix_manifest.json")
    matrix_validation = _read_json(run_dir / "matrix_validation.json")
    _required_file(run_dir / "preflight_validation.json")
    if matrix.get("status") != "completed":
        raise ExportError(f"LAYA matrix is not marked completed: {matrix.get('status')!r}")
    if (matrix.get("episode_count_expected") != 33 or matrix.get("configuration_count") != 33
            or matrix.get("algorithms") != ["LAYAAgent"]):
        raise ExportError("Matrix manifest does not declare the expected 33-episode LAYA-only matrix")
    if (matrix_validation.get("status") != "PASS" or matrix_validation.get("expected_episodes") != 33
            or matrix_validation.get("completed_episodes") != 33
            or matrix_validation.get("passed_episodes") != 33
            or matrix_validation.get("failed_episodes") != 0):
        raise ExportError("LAYA matrix validation must be PASS with 33 completed episodes")
    records = matrix.get("episodes")
    if not isinstance(records, list) or len(records) != 33 or matrix.get("episodes_completed") != 33:
        raise ExportError("Matrix manifest must contain exactly 33 completed episode records")
    by_key: dict[tuple, dict] = {}
    for record in records:
        if not isinstance(record, dict) or record.get("validation_status") != "PASS":
            raise ExportError(f"Manifest contains a non-passing or malformed episode record: {record!r}")
        key = _expected_key(record.get("trace_label"), record.get("target_load"), record.get("seed"))
        if key in by_key:
            raise ExportError(f"Duplicate LAYA episode configuration: {key}")
        if key not in EXPECTED_CONFIGS:
            raise ExportError(f"Unexpected LAYA episode configuration: {key}")
        if not record.get("schedule_sha256"):
            raise ExportError(f"Missing schedule fingerprint for {key}")
        by_key[key] = record
    missing = EXPECTED_CONFIGS - set(by_key)
    if missing:
        raise ExportError(f"Missing LAYA configurations: {sorted(missing)}")
    validation_rows = matrix_validation.get("episodes")
    if not isinstance(validation_rows, list) or len(validation_rows) != 33:
        raise ExportError("matrix_validation.json must contain 33 episode validation records")
    validated_keys = set()
    for item in validation_rows:
        if item.get("status") != "PASS":
            raise ExportError(f"Matrix validation contains a failed episode record: {item!r}")
        config = item.get("configuration", {})
        key = _expected_key(config.get("trace_label"), config.get("target_load"), config.get("seed"))
        if key in validated_keys or key not in by_key:
            raise ExportError(f"Duplicate or unexpected matrix validation identity: {key}")
        if item.get("canonical_comparison_fingerprint") != by_key[key].get("schedule_sha256"):
            raise ExportError(f"Matrix validation schedule fingerprint mismatch for {key}")
        validated_keys.add(key)
    if validated_keys != EXPECTED_CONFIGS:
        raise ExportError("Matrix validation identities do not cover all expected configurations")

    for name in COMPACT_ANALYSIS_FILES:
        _required_file(analysis_dir / name)
    report_validation = _read_json(analysis_dir / "validation_report.json")
    checks = report_validation.get("checks", {})
    if report_validation.get("status") != "PASS":
        raise ExportError("Comparative analysis validation report is not PASS")
    if (checks.get("laya_count") != 33 or checks.get("baseline_count") != 99
            or checks.get("schedule_fingerprints_match") is not True
            or checks.get("task_rows_and_lifecycle_reconciled") is not True):
        raise ExportError("Comparative analysis validation checks are incomplete or failed")
    for name in ANALYSIS_PLOTS:
        _required_file(analysis_dir / "plots" / name)
    for directory, names in ((counterfactual_dir, DIAGNOSTIC_FILES["counterfactual"]),
                             (inference_dir, DIAGNOSTIC_FILES["inference"])):
        for name in names:
            _required_file(directory / name)
    return matrix, matrix_validation, records


def _validate_episode(record: dict, artifact: Path) -> dict:
    for name in EPISODE_FILES:
        _required_file(artifact / name)
    task_path, decision_path = artifact / "task_metrics.csv", artifact / "laya_decisions.csv"
    task_header, tasks = _read_index_csv(task_path, TASK_REQUIRED)
    decision_header, decisions = _read_index_csv(decision_path, DECISION_REQUIRED)
    task_ids, decision_ids = set(tasks), set(decisions)
    missing_decisions = task_ids - decision_ids
    unmatched_decisions = decision_ids - task_ids
    if missing_decisions or unmatched_decisions:
        raise ExportError(
            f"Task/decision mismatch for {record}: missing decisions={len(missing_decisions)}, "
            f"unmatched decisions={len(unmatched_decisions)}"
        )
    summary = _read_json(artifact / "episode_summary.json")
    metadata = _read_json(artifact / "run_metadata.json")
    agent_summary = _read_json(artifact / "laya_agent_summary.json")
    identity = _expected_key(record.get("trace_label"), record.get("target_load"), record.get("seed"))
    trace_metadata = metadata.get("trace", {})
    actual_identity = _expected_key(trace_metadata.get("trace_label"), metadata.get("load_target"),
                                    metadata.get("environment_seed"))
    schedule_hash = record.get("schedule_sha256")
    if actual_identity != identity or metadata.get("schedule_sha256") != schedule_hash:
        raise ExportError(
            f"Episode identity mismatch for {identity}: metadata identity={actual_identity}, "
            f"schedule hash={metadata.get('schedule_sha256')!r}, expected={schedule_hash!r}"
        )
    counts = summary.get("counts", {})
    if (counts.get("scheduled_tasks") != len(tasks) or counts.get("arrived_tasks") != len(tasks)
            or len(decisions) != len(tasks) or agent_summary.get("total_decisions") != len(tasks)):
        raise ExportError(
            f"Task/decision row counts do not reconcile for {identity}: task_rows={len(tasks)}, "
            f"decision_rows={len(decisions)}, summary={counts}, agent_decisions={agent_summary.get('total_decisions')}"
        )
    outcomes = {"completed_on_time": "completed_on_time_tasks",
                "completed_late": "completed_late_tasks", "expired_while_waiting": "expired_while_waiting_tasks",
                "rejected": "rejected_tasks", "residual_waiting": "residual_waiting_tasks",
                "residual_in_service": "residual_in_service_tasks"}
    observed = {name: 0 for name in outcomes}
    for task_id, row in tasks.items():
        outcome = row.get("outcome")
        if outcome not in observed:
            raise ExportError(f"Unknown/missing task outcome {outcome!r} for {task_id} in {task_path}")
        observed[outcome] += 1
        if not (row.get("attempted_destination") or "").strip():
            raise ExportError(f"Missing attempted destination for task {task_id} in {task_path}")
    for outcome, summary_key in outcomes.items():
        if counts.get(summary_key) != observed[outcome]:
            raise ExportError(
                f"Lifecycle mismatch for {identity}, {outcome}: task CSV={observed[outcome]}, "
                f"summary={counts.get(summary_key)!r}"
            )
    if sum(observed.values()) != len(tasks):
        raise ExportError(f"Task lifecycle categories do not partition arrivals for {identity}")
    if counts.get("completed_tasks") != observed["completed_on_time"] + observed["completed_late"]:
        raise ExportError(f"Completed task count does not reconcile for {identity}")
    valid_decisions = fallback_decisions = 0
    for task_id, row in decisions.items():
        valid = (row.get("valid_laya_decision") or "").strip().lower()
        fallback = (row.get("fallback_used") or "").strip().lower()
        if valid not in {"true", "false"} or fallback not in {"true", "false"}:
            raise ExportError(f"Invalid LAYA decision flags for task {task_id} in {decision_path}")
        if valid == "true" and fallback == "true":
            raise ExportError(f"Decision marked both valid and fallback for task {task_id} in {decision_path}")
        valid_decisions += int(valid == "true")
        fallback_decisions += int(fallback == "true")
        if fallback == "true" and not (row.get("fallback_reason") or "").strip():
            raise ExportError(f"Fallback reason missing for task {task_id} in {decision_path}")
    if (agent_summary.get("valid_decisions") != valid_decisions
            or agent_summary.get("fallback_decisions") != fallback_decisions
            or valid_decisions + fallback_decisions != len(decisions)):
        raise ExportError(f"LAYA decision validity/fallback counts do not reconcile for {identity}")
    return {
        "identity": {"trace": identity[0], "target_load": identity[1], "seed": identity[2],
                     "schedule_sha256": schedule_hash, "episode_id": "episode_001"},
        "task_rows": len(tasks), "decision_rows": len(decisions),
        "task_columns": task_header, "decision_columns": decision_header,
        "outcome_counts": observed, "summary": summary,
        "metadata": metadata, "agent_summary": agent_summary,
        "tasks": tasks, "decisions": decisions,
    }


def _joined_gzip(path: Path, episode: dict) -> int:
    task_header = episode["task_columns"]
    decision_header = episode["decision_columns"]
    fields = ["trace", "target_load", "seed", "schedule_sha256", "episode_id"]
    fields += [f"task__{name}" for name in task_header]
    fields += [f"decision__{name}" for name in decision_header]
    count = 0
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(text, fieldnames=fields, extrasaction="raise")
                writer.writeheader()
                identity = episode["identity"]
                for task_id in sorted(episode["tasks"],
                                      key=lambda x: (0, int(x)) if x.isdigit() else (1, x)):
                    task = episode["tasks"][task_id]
                    decision = episode["decisions"][task_id]
                    row = {"trace": identity["trace"], "target_load": identity["target_load"],
                           "seed": identity["seed"], "schedule_sha256": identity["schedule_sha256"],
                           "episode_id": identity["episode_id"]}
                    row.update({f"task__{name}": task.get(name, "") for name in task_header})
                    row.update({f"decision__{name}": decision.get(name, "") for name in decision_header})
                    writer.writerow(row)
                    count += 1
    return count


def _file_record(path: Path, package_root: Path, source_path: Path | None = None,
                 row_count: int | None = None, episode_identity: dict | None = None) -> dict:
    return {"file": path.relative_to(package_root).as_posix(), "size_bytes": path.stat().st_size,
            "sha256": _sha256(path), "source_path": str(source_path) if source_path else None,
            "row_count": row_count, "episode_identity": episode_identity}


def export_evidence(run_dir: Path, analysis_dir: Path, counterfactual_dir: Path,
                    inference_dir: Path, output_dir: Path, dry_run: bool = False) -> dict:
    run_dir, analysis_dir = run_dir.resolve(), analysis_dir.resolve()
    counterfactual_dir, inference_dir, output_dir = (
        counterfactual_dir.resolve(), inference_dir.resolve(), output_dir.resolve())
    if output_dir.exists() and not dry_run:
        raise ExportError(f"Refusing to overwrite existing export destination: {output_dir}")
    matrix, matrix_validation, records = _validate_sources(
        run_dir, analysis_dir, counterfactual_dir, inference_dir)
    validated = []
    for record in records:
        artifact = _episode_path(run_dir, record)
        episode = _validate_episode(record, artifact)
        episode["artifact_directory"] = artifact
        validated.append(episode)
    if dry_run:
        return {"status": "DRY_RUN_PASS", "episodes": len(validated),
                "joined_task_rows": sum(item["task_rows"] for item in validated),
                "destination": str(output_dir), "source_matrix_validation": matrix_validation.get("status")}

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    try:
        file_records = []
        episode_manifest = []
        for episode in sorted(validated, key=lambda item: (item["identity"]["trace"],
                                                            item["identity"]["target_load"],
                                                            item["identity"]["seed"])):
            ident = episode["identity"]
            slug = f"{ident['trace']}__load_{ident['target_load']:.2f}__seed_{ident['seed']}"
            target = staging / "episodes" / slug
            target.mkdir(parents=True)
            joined = target / "task_decisions.csv.gz"
            joined_rows = _joined_gzip(joined, episode)
            if joined_rows != episode["task_rows"]:
                raise ExportError(f"Joined output row count mismatch for {ident}")
            joined_record = _file_record(joined, staging, episode_identity=ident, row_count=joined_rows)
            joined_record["source_path"] = {
                "task_metrics": str(episode["artifact_directory"] / "task_metrics.csv"),
                "laya_decisions": str(episode["artifact_directory"] / "laya_decisions.csv"),
            }
            joined_record["source_sha256"] = {
                "task_metrics": _sha256(episode["artifact_directory"] / "task_metrics.csv"),
                "laya_decisions": _sha256(episode["artifact_directory"] / "laya_decisions.csv"),
            }
            file_records.append(joined_record)
            source = episode["artifact_directory"]
            episode_files = []
            for name in ("episode_summary.json", "resource_metrics.csv", "run_metadata.json",
                         "laya_agent_summary.json"):
                src, dst = source / name, target / name
                shutil.copyfile(src, dst)
                rows = None
                if dst.suffix == ".csv":
                    with dst.open("r", newline="", encoding="utf-8-sig") as stream:
                        rows = sum(1 for _ in csv.DictReader(stream))
                entry = _file_record(dst, staging, src, rows, ident)
                file_records.append(entry)
                episode_files.append(entry["file"])
            episode_manifest.append({"identity": ident, "source_directory": str(source),
                                     "task_rows": episode["task_rows"], "decision_rows": episode["decision_rows"],
                                     "outcome_counts": episode["outcome_counts"],
                                     "joined_file": joined.relative_to(staging).as_posix(),
                                     "copied_files": episode_files,
                                     "validation": {"task_decision_ids_match": True,
                                                    "summary_counts_reconciled": True,
                                                    "episode_identity_matches": True}})

        sources = [(run_dir, "matrix", ("matrix_manifest.json", "matrix_validation.json",
                                          "preflight_validation.json")),
                   (analysis_dir, "analysis", (*COMPACT_ANALYSIS_FILES, *(f"plots/{p}" for p in ANALYSIS_PLOTS))),
                   (counterfactual_dir, "validation/counterfactual", DIAGNOSTIC_FILES["counterfactual"]),
                   (inference_dir, "validation/inference", DIAGNOSTIC_FILES["inference"])]
        for source_dir, package_subdir, names in sources:
            for name in names:
                src = source_dir / name
                dst = staging / package_subdir / name
                _required_file(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                rows = None
                if dst.suffix == ".csv":
                    with dst.open("r", newline="", encoding="utf-8-sig") as stream:
                        rows = sum(1 for _ in csv.DictReader(stream))
                file_records.append(_file_record(dst, staging, src, rows))

        manifest = {
            "schema_version": "futurellm-mec-research-evidence-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "validated_export",
            "source_matrix_manifest": str(run_dir / "matrix_manifest.json"),
            "source_matrix_validation": str(run_dir / "matrix_validation.json"),
            "analysis_source_directory": str(analysis_dir),
            "validation_sources": {"counterfactual": str(counterfactual_dir), "inference": str(inference_dir)},
            "matrix_episode_count": len(episode_manifest),
            "joined_task_rows_total": sum(item["task_rows"] for item in validated),
            "excluded_large_artifacts": ["timeseries_metrics.csv", "historical baseline task_metrics.csv"],
            "validation": {"all_33_configs_present": len(episode_manifest) == 33,
                           "matrix_validation_pass": matrix_validation.get("status") == "PASS",
                           "every_episode_joined_by_task_id": True,
                           "all_episode_summaries_reconciled": True,
                           "source_evidence_required_files_present": True},
            "episodes": episode_manifest,
            "files": file_records,
        }
        manifest_path = staging / "export_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                 encoding="utf-8")
        if output_dir.exists():
            raise ExportError(f"Export destination appeared during generation; refusing to replace: {output_dir}")
        staging.rename(output_dir)
        return {"status": "PASS", "output_directory": str(output_dir),
                "episodes": len(episode_manifest), "files": len(file_records) + 1,
                "joined_task_rows_total": manifest["joined_task_rows_total"]}
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and export compact Phase 4 LAYA research evidence.")
    parser.add_argument("--laya-run", type=Path, default=DEFAULT_LAYA_RUN)
    parser.add_argument("--analysis-dir", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--counterfactual-dir", type=Path, default=DEFAULT_COUNTERFACTUAL)
    parser.add_argument("--inference-dir", type=Path, default=DEFAULT_INFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and joins without writing an export.")
    args = parser.parse_args(argv)
    try:
        result = export_evidence(args.laya_run, args.analysis_dir, args.counterfactual_dir,
                                 args.inference_dir, args.output_dir, args.dry_run)
    except (ExportError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
