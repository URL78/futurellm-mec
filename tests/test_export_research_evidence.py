import csv
import gzip
import json
from pathlib import Path

import pytest

from experiments.export_research_evidence import (
    ANALYSIS_PLOTS,
    COMPACT_ANALYSIS_FILES,
    DEFAULT_OUTPUT,
    DIAGNOSTIC_FILES,
    EXPECTED_CONFIGS,
    ExportError,
    export_evidence,
)


def _write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _fixture_tree(root: Path):
    run = root / "laya-run"
    analysis = root / "analysis"
    counter = root / "counterfactual"
    inference = root / "inference"
    records = []
    for trace, load, seed in sorted(EXPECTED_CONFIGS):
        slug = f"{trace}__load_{load:.2f}__seed_{seed}"
        episode = run / "episodes" / "laya" / "LAYAAgent" / trace / f"load_{load:.2f}" / f"seed_{seed}" / "episode_001"
        episode.mkdir(parents=True)
        schedule_hash = f"hash-{slug}"
        record = {"trace_label": trace, "target_load": load, "seed": seed,
                  "schedule_sha256": schedule_hash, "validation_status": "PASS",
                  "artifact_directory": str(episode)}
        records.append(record)
        (episode / "episode_summary.json").write_text(json.dumps({"counts": {
            "scheduled_tasks": 1, "arrived_tasks": 1, "completed_tasks": 1,
            "completed_on_time_tasks": 1, "completed_late_tasks": 0,
            "expired_while_waiting_tasks": 0, "rejected_tasks": 0,
            "residual_waiting_tasks": 0, "residual_in_service_tasks": 0,
        }}), encoding="utf-8")
        (episode / "run_metadata.json").write_text(json.dumps({
            "trace": {"trace_label": trace}, "load_target": load,
            "environment_seed": seed, "schedule_sha256": schedule_hash,
        }), encoding="utf-8")
        (episode / "laya_agent_summary.json").write_text(json.dumps({
            "total_decisions": 1, "valid_decisions": 1, "fallback_decisions": 0,
        }), encoding="utf-8")
        _write_csv(episode / "task_metrics.csv", [
            "task_id", "arrival_time_ms", "outcome", "accepted", "destination",
            "attempted_destination", "response_time_ms", "deadline_missed", "service_id",
            "instance_ids", "observation_timestamp_ms", "observed_metric",
            "observed_mcr_calls_per_second", "arrival_rate_calls_per_second", "cpu_demand_cycles",
        ], [{"task_id": "1", "arrival_time_ms": "0", "outcome": "completed_on_time",
             "accepted": "True", "destination": "edge_1", "attempted_destination": "edge_1",
             "response_time_ms": "2", "deadline_missed": "False", "service_id": "svc",
             "instance_ids": "[\"inst\"]", "observation_timestamp_ms": "0",
             "observed_metric": "providerRPC_MCR", "observed_mcr_calls_per_second": "1.5",
             "arrival_rate_calls_per_second": "0.1", "cpu_demand_cycles": "100"}])
        _write_csv(episode / "laya_decisions.csv", [
            "task_id", "action", "selected_destination", "valid_laya_decision", "model_choice_raw",
            "fallback_used", "fallback_reason", "inference_latency_ms", "decision_wall_latency_ms",
            "probabilities", "confidence", "answer_confidence", "criteria_order", "model_id", "device", "backend",
        ], [{"task_id": "1", "action": "1", "selected_destination": "Edge1",
             "valid_laya_decision": "True", "model_choice_raw": "Edge1", "fallback_used": "False",
             "fallback_reason": "", "inference_latency_ms": "3", "decision_wall_latency_ms": "4",
             "probabilities": "{}", "confidence": "", "answer_confidence": "",
             "criteria_order": "[]", "model_id": "checkpoint", "device": "cuda", "backend": "eager"}])
        _write_csv(episode / "resource_metrics.csv", ["resource", "completed"], [{"resource": "edge_1", "completed": 1}])

    (run / "matrix_manifest.json").write_text(json.dumps({
        "status": "completed", "episodes_completed": 33, "episode_count_expected": 33,
        "configuration_count": 33, "algorithms": ["LAYAAgent"], "episodes": records,
    }), encoding="utf-8")
    (run / "matrix_validation.json").write_text(json.dumps({
        "status": "PASS", "expected_episodes": 33, "completed_episodes": 33,
        "passed_episodes": 33, "failed_episodes": 0,
        "episodes": [{"status": "PASS", "configuration": {
            "trace_label": record["trace_label"], "target_load": record["target_load"],
            "seed": record["seed"],
        }, "canonical_comparison_fingerprint": record["schedule_sha256"]} for record in records],
    }), encoding="utf-8")
    (run / "preflight_validation.json").write_text(json.dumps({"status": "PASS"}), encoding="utf-8")

    analysis.mkdir()
    for name in COMPACT_ANALYSIS_FILES:
        path = analysis / name
        path.write_text(json.dumps({"status": "PASS", "checks": {
            "laya_count": 33, "baseline_count": 99,
            "schedule_fingerprints_match": True,
            "task_rows_and_lifecycle_reconciled": True,
        }}) if name.endswith(".json") else "analysis evidence", encoding="utf-8")
    for name in ANALYSIS_PLOTS:
        path = analysis / "plots" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("svg", encoding="utf-8")
    for directory, kind in ((counter, "counterfactual"), (inference, "inference")):
        for name in DIAGNOSTIC_FILES[kind]:
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("diagnostic evidence", encoding="utf-8")
    return run, analysis, counter, inference


def test_dry_run_validates_all_episodes_without_writing(tmp_path):
    sources = _fixture_tree(tmp_path)
    destination = tmp_path / "export"
    result = export_evidence(*sources, destination, dry_run=True)
    assert result["status"] == "DRY_RUN_PASS"
    assert result["episodes"] == 33
    assert not destination.exists()


def test_export_writes_independent_joined_gzip_and_hash_manifest(tmp_path):
    sources = _fixture_tree(tmp_path)
    destination = tmp_path / "export"
    result = export_evidence(*sources, destination)
    assert result["status"] == "PASS"
    assert result["episodes"] == 33
    manifest = json.loads((destination / "export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["validation"]["all_33_configs_present"] is True
    record = manifest["episodes"][0]
    joined = destination / record["joined_file"]
    with gzip.open(joined, "rt", newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["task__service_id"] == "svc"
    assert row["decision__selected_destination"] == "Edge1"
    assert row["schedule_sha256"] == record["identity"]["schedule_sha256"]
    assert all(item["sha256"] for item in manifest["files"])
    with pytest.raises(ExportError, match="Refusing to overwrite"):
        export_evidence(*sources, destination)


def test_export_rejects_unmatched_decision_task_id(tmp_path):
    sources = _fixture_tree(tmp_path)
    run = sources[0]
    matrix = json.loads((run / "matrix_manifest.json").read_text(encoding="utf-8"))
    path = Path(matrix["episodes"][0]["artifact_directory"]) / "laya_decisions.csv"
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
    _write_csv(path, fields, [{"task_id": "different", "action": "1", "selected_destination": "Edge1",
                               "valid_laya_decision": "True", "fallback_used": "False",
                               "fallback_reason": "", "inference_latency_ms": "1",
                               "decision_wall_latency_ms": "1"}])
    with pytest.raises(ExportError, match="Task/decision mismatch"):
        export_evidence(*sources, tmp_path / "export", dry_run=True)


def test_export_rejects_missing_required_episode_column(tmp_path):
    sources = _fixture_tree(tmp_path)
    run = sources[0]
    matrix = json.loads((run / "matrix_manifest.json").read_text(encoding="utf-8"))
    path = Path(matrix["episodes"][0]["artifact_directory"]) / "task_metrics.csv"
    _write_csv(path, ["task_id", "outcome"], [{"task_id": "1", "outcome": "completed_on_time"}])
    with pytest.raises(ExportError, match="Missing required columns"):
        export_evidence(*sources, tmp_path / "export", dry_run=True)


def test_export_rejects_duplicate_task_ids(tmp_path):
    sources = _fixture_tree(tmp_path)
    run = sources[0]
    matrix = json.loads((run / "matrix_manifest.json").read_text(encoding="utf-8"))
    path = Path(matrix["episodes"][0]["artifact_directory"]) / "task_metrics.csv"
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        original = next(reader)
    _write_csv(path, fields, [original, original])
    with pytest.raises(ExportError, match="Duplicate task_id"):
        export_evidence(*sources, tmp_path / "export", dry_run=True)
