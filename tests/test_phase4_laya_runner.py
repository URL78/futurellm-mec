import csv
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from evaluation.phase3_metrics import schedule_fingerprint
from experiments import run_phase4_laya as runner
from simulator.trace_player import ScheduledTask, WorkloadSchedule


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture_config(tmp_path):
    trace = {
        "trace_label": "stable", "selected_metric": "providerRPC_MCR",
        "selected_service_id": runner.TRACE_CONFIGS["stable"]["service_id"],
        "selected_instance_id": runner.TRACE_CONFIGS["stable"]["instance_id"],
        "kappa": 0.012406, "trace_start_offset_ms": 0.0,
        "trace_end_policy": "stop_at_last_bucket_end", "workload_seed": 4201,
        "task_attribute_seed": 4202, "simulation_seed": 42,
        "simulation_interval_ms": 10.0,
        "input_path": r"E:\futurellm-mec\data\alibaba_v2021\filtered\providerRPC_MCR_40_services_instance_preserving.csv",
    }
    events = (
        ScheduledTask(1, 10.0, 0.5, 100.0, "background_sync", 1, 5.0,
                      "svc", ("inst",), 0, 1.2, 100.0, (("inst", 100.0),)),
        ScheduledTask(2, 20.0, 0.7, 120.0, "video_processing", 2, 15.0,
                      "svc", ("inst",), 0, 1.2, 100.0, (("inst", 100.0),)),
    )
    schedule = WorkloadSchedule(events=events, observations=(), start_ms=0,
                                end_ms=5_400_000, interval_ms=10.0,
                                metadata_json=json.dumps(trace, sort_keys=True))
    fingerprint = schedule_fingerprint(schedule)
    records = []
    for policy in runner.BASELINE_POLICIES:
        artifact = tmp_path / policy
        artifact.mkdir()
        with (artifact / "task_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["task_id"])
            writer.writerow([1])
            writer.writerow([2])
        metadata = {
            "trace": trace, "environment_seed": 42, "scheduled_tasks": 2,
            "actual_arrived_tasks": 2,
            "simulation_time_step_ms": 10.0, "arrival_horizon_ms": 5_400_000,
            "drain_timeout_ms": 60_000.0, "schedule_sha256": fingerprint,
        }
        _write_json(artifact / "run_metadata.json", metadata)
        records.append({
            "manifest_record": {"algorithm": policy, "schedule_sha256": fingerprint,
                                "trace_label": "stable", "target_load": 0.1, "seed": 42,
                                "environment_seed": 42, "workload_seed": 4201,
                                "task_attribute_seed": 4202},
            "metadata": metadata, "artifact_directory": str(artifact),
        })
    config = {"trace_label": "stable", "target_load": 0.1, "seed": 42,
              "baseline_records": records}
    return config, schedule


def test_preflight_uses_historical_none_end_offset_and_checks_all_baseline_records(tmp_path):
    config, schedule = _fixture_config(tmp_path)
    builder = Mock(return_value=schedule)
    result = runner.preflight_one(config, builder)
    assert result["status"] == "PASS"
    assert builder.call_args.kwargs["trace_end_offset_ms"] is None
    assert len([c for c in result["checks"] if c["check"].endswith("manifest_run_metadata_hash")]) == 3


def test_linux_path_canonical_fingerprint_matches_historical_hash_without_mutation(tmp_path):
    config, historical_schedule = _fixture_config(tmp_path)
    original_metadata = historical_schedule.metadata_json
    historical_path = config["baseline_records"][0]["metadata"]["trace"]["input_path"]
    linux_metadata = json.loads(original_metadata)
    linux_metadata["input_path"] = "/teamspace/studios/this_studio/futurellm-mec/data/alibaba.csv"
    linux_schedule = replace(historical_schedule,
                             metadata_json=json.dumps(linux_metadata, sort_keys=True))
    raw_fingerprint = schedule_fingerprint(linux_schedule)
    canonical = runner.canonical_comparison_fingerprint(linux_schedule, historical_path)
    historical = config["baseline_records"][0]["manifest_record"]["schedule_sha256"]
    assert raw_fingerprint != historical
    assert canonical == historical
    assert linux_schedule.metadata_json != original_metadata
    assert historical_schedule.metadata_json == original_metadata


def test_non_path_metadata_change_fails_strict_preflight(tmp_path):
    config, schedule = _fixture_config(tmp_path)
    changed = json.loads(schedule.metadata_json)
    changed["kappa"] = 0.012407
    changed_schedule = replace(schedule, metadata_json=json.dumps(changed, sort_keys=True))
    result = runner.preflight_one(config, lambda **_: changed_schedule)
    metadata_check = next(c for c in result["checks"]
                          if c["check"] == "trace_metadata_equal_except_input_path")
    assert result["status"] == "FAIL"
    assert "kappa" in metadata_check["differing_fields"]


@pytest.mark.parametrize("mutation", ["event_field", "event_order"])
def test_event_field_or_order_change_fails_canonical_fingerprint(tmp_path, mutation):
    config, schedule = _fixture_config(tmp_path)
    events = list(schedule.events)
    if mutation == "event_field":
        events[0] = replace(events[0], size_kb=events[0].size_kb + 1.0)
    else:
        events.reverse()
    changed_schedule = replace(schedule, events=tuple(events))
    result = runner.preflight_one(config, lambda **_: changed_schedule)
    canonical_checks = [c for c in result["checks"] if c["check"].startswith("canonical_hash_matches_")]
    assert result["status"] == "FAIL"
    assert len(canonical_checks) == 3
    assert all(not c["pass"] for c in canonical_checks)


def test_all_three_baseline_hashes_must_agree(tmp_path):
    config, schedule = _fixture_config(tmp_path)
    config["baseline_records"][2]["manifest_record"]["schedule_sha256"] = "different-hash"
    result = runner.preflight_one(config, lambda **_: schedule)
    check = next(c for c in result["checks"] if c["check"] == "baseline_schedule_hashes_agree")
    assert result["status"] == "FAIL"
    assert not check["pass"]


def test_manifest_loader_selects_exactly_33_original_configurations(tmp_path):
    stage_configurations = [
        [("stable", 0.1, seed) for seed in (42, 43, 44)],
        [(trace, 0.1, seed) for trace in ("variable", "transition")
         for seed in (42, 43, 44)],
        [(trace, 0.4, seed) for trace in ("stable", "variable", "transition")
         for seed in (42, 43, 44)],
        [(trace, 0.7, seed) for trace in ("stable", "variable", "transition")
         for seed in (42, 43, 44)],
        [(trace, 0.85, seed) for trace in ("stable", "variable", "transition")
         for seed in (42, 43)],
    ]
    manifests = []
    counter = 0
    for stage_index, stage_configs in enumerate(stage_configurations):
        runs = []
        for trace_label, load, seed in stage_configs:
            artifact_records = []
            for policy in runner.BASELINE_POLICIES:
                artifact = tmp_path / f"run-{counter}-{policy}"
                artifact.mkdir()
                _write_json(artifact / "run_metadata.json", {
                    "trace": {"workload_seed": seed + 4159,
                              "task_attribute_seed": seed + 4160},
                    "environment_seed": seed,
                })
                artifact_records.append({"algorithm": policy,
                                         "artifact_directory": str(artifact),
                                         "schedule_sha256": f"hash-{counter}"})
            # The manifest loader groups policies within a manifest.
            for row in artifact_records:
                runs.append({"trace_label": trace_label, "target_load": load, "seed": seed,
                             **row})
            counter += 1
        manifest = tmp_path / f"stage-{stage_index}" / "experiment_matrix.json"
        _write_json(manifest, {"status": "completed", "runs": runs})
        manifests.append(manifest)
    configurations = runner.load_phase4_configurations(manifests)
    assert len(configurations) == 33
    assert len({(c["trace_label"], c["target_load"], c["seed"]) for c in configurations}) == 33


def test_windows_manifest_artifact_path_maps_onto_current_phase4_root(tmp_path):
    phase4_root = tmp_path / "current-checkout" / "experiments" / "results" / "phase4"
    suffix = Path("phase4-stage-b") / "GreedyAgent" / "variable" / "episode_001"
    expected = phase4_root / suffix
    expected.mkdir(parents=True)
    historical = (r"E:\futurellm-mec\experiments\results\phase4"
                  r"\phase4-stage-b\GreedyAgent\variable\episode_001")
    assert runner.resolve_historical_artifact_directory(historical, phase4_root) == expected.resolve()


def test_existing_native_manifest_artifact_path_is_preserved(tmp_path):
    existing = tmp_path / "native" / "run"
    existing.mkdir(parents=True)
    assert runner.resolve_historical_artifact_directory(existing, tmp_path / "other-root") == existing.resolve()


def test_missing_artifact_error_contains_original_and_attempted_linux_paths(tmp_path):
    phase4_root = tmp_path / "mapped" / "phase4"
    historical = (r"E:\futurellm-mec\experiments\results\phase4"
                  r"\missing-stage\RandomAgent\stable\episode_001")
    with pytest.raises(FileNotFoundError) as exc_info:
        runner.resolve_historical_artifact_directory(historical, phase4_root)
    message = str(exc_info.value)
    assert historical in message
    assert str((phase4_root / "missing-stage" / "RandomAgent" / "stable" / "episode_001").resolve()) in message


def test_global_gate_finishes_all_33_checks_before_episode_execution(monkeypatch, tmp_path):
    order = []
    configs = [dict(zip(runner.CONFIG_KEY_FIELDS, key))
               for key in sorted(runner.expected_phase4_configuration_keys())]

    def fake_preflight(config, _builder):
        order.append(("preflight", config["seed"]))
        return {"status": "PASS", "configuration": {}, "regenerated_schedule_sha256": "h"}

    monkeypatch.setattr(runner, "preflight_one", fake_preflight)
    def fake_execute(*_args, **_kwargs):
        order.append(("first_episode", None))
        return ["ran"]

    monkeypatch.setattr(runner, "execute_matrix", fake_execute)
    result, episodes = runner.preflight_then_execute(
        configs, tmp_path, schedule_builder=lambda **_: None
    )
    assert result["pass_count"] == 33
    assert episodes == ["ran"]
    assert len(order) == 34
    assert all(item[0] == "preflight" for item in order[:33])
    assert order[33][0] == "first_episode"


def test_any_global_hash_mismatch_aborts_with_zero_episode_calls(monkeypatch, tmp_path):
    configs = [dict(zip(runner.CONFIG_KEY_FIELDS, key))
               for key in sorted(runner.expected_phase4_configuration_keys())]
    verified = []

    def fake_preflight(config, _builder):
        mismatch = config["seed"] == 44 and config["trace_label"] == "transition" and config["target_load"] == 0.7
        verified.append(config)
        return {"status": "FAIL" if mismatch else "PASS",
                "configuration": {k: config[k] for k in runner.CONFIG_KEY_FIELDS},
                "failure_count": int(mismatch),
                "regenerated_schedule_sha256": "actual-mismatch" if mismatch else "historical"}

    monkeypatch.setattr(runner, "preflight_one", fake_preflight)
    episode = Mock()
    monkeypatch.setattr(runner, "execute_matrix", episode)
    with pytest.raises(runner.PreflightError, match="zero episodes"):
        runner.preflight_then_execute(configs, tmp_path, schedule_builder=lambda **_: None)
    assert len(verified) == 33
    episode.assert_not_called()


def test_unique_output_directory_refuses_overwrite_and_is_isolated(tmp_path):
    baseline = tmp_path / "phase4" / "stable-baseline"
    baseline.mkdir(parents=True)
    sentinel = baseline / "episode_summary.json"
    sentinel.write_text("preserve", encoding="utf-8")
    out = runner.create_unique_run_directory(tmp_path / "phase4" / "laya_matrix", "run-fixed")
    assert out.parent != baseline
    with pytest.raises(FileExistsError):
        runner.create_unique_run_directory(tmp_path / "phase4" / "laya_matrix", "run-fixed")
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_dry_run_writes_all_matrix_validation_artifacts(monkeypatch, tmp_path):
    fake_paths = [tmp_path / f"manifest-{n}.json" for n in range(5)]
    monkeypatch.setattr(runner, "discover_baseline_manifests", lambda _root: fake_paths)
    monkeypatch.setattr(runner, "load_phase4_configurations", lambda _paths: ["configs"])
    monkeypatch.setattr(runner, "run_global_preflight", lambda _configs: {
        "status": "PASS", "configuration_count": 33, "pass_count": 33,
        "fail_count": 0, "results": [],
    })
    assert runner.main(["--dry-run", "--output-parent", str(tmp_path / "out")]) == 0
    run_dir = next((tmp_path / "out").iterdir())
    assert {"matrix_manifest.json", "preflight_validation.json", "matrix_validation.json"}.issubset(
        {path.name for path in run_dir.iterdir()}
    )
    validation = json.loads((run_dir / "matrix_validation.json").read_text())
    assert validation["status"] == "NOT_RUN_DRY_RUN"


def test_laya_fallback_decisions_are_not_counted_as_valid():
    counts = runner.decision_accounting({"total_decisions": 4, "valid_decisions": 2,
                                         "invalid_responses": 2, "fallback_decisions": 2,
                                         "model_failures": 1})
    assert counts["valid_laya_decisions"] == 2
    assert counts["fallback_decisions"] == 2
    assert counts["valid_laya_decisions"] + counts["fallback_decisions"] == counts["total_decisions"]


def test_pair_join_requires_trace_load_seed_and_hash():
    baseline = [
        {"trace_label": "stable", "target_load": 0.1, "seed": 42,
         "schedule_sha256": "hash-a", "algorithm": name, "artifact_directory": name}
        for name in runner.BASELINE_POLICIES
    ]
    laya = [
        {"trace_label": "stable", "target_load": 0.1, "seed": 42,
         "schedule_sha256": "hash-a", "artifact_directory": "laya-a"},
        {"trace_label": "stable", "target_load": 0.1, "seed": 42,
         "schedule_sha256": "hash-b", "artifact_directory": "laya-b"},
    ]
    rows = runner.join_policy_records(laya, baseline)
    laya_rows = [row for row in rows if row["algorithm"] == "LAYAAgent"]
    assert [row["paired_baseline_count"] for row in laya_rows] == [3, 0]
    assert laya_rows[0]["paired_baseline_algorithms"] == sorted(runner.BASELINE_POLICIES)
