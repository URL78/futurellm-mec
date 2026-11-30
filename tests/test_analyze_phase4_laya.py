import pytest
import csv
import json
from collections import Counter

from experiments.analyze_phase4_laya import (
    AnalysisError,
    build_episode_metric,
    compare_episode_rows,
    expected_configurations,
    percentile,
    stratified_summaries,
    validate_paired_index,
    reconcile_laya_counters,
    load_laya_records,
    normalize_destination,
    _counter_task_csv,
    _report,
    _validate_summary_task_rows,
    RECOVERY_CSV_ROWS,
    RECOVERY_PLOTS,
    recover_report,
)


def test_expected_matrix_has_33_configurations_and_correct_85_seed_count():
    configs = expected_configurations()
    assert len(configs) == 33
    assert sum(load == .85 for _, load, _ in configs) == 6
    assert sum(load == .10 for _, load, _ in configs) == 9


def test_percentile_matches_linear_type7_and_handles_empty():
    assert percentile([0, 10, 20, 30], 50) == 15
    assert percentile([], 95) is None


def _episode(policy, metric_value=0.5, seed=42):
    return {
        "trace": "stable", "target_load": .10, "target_load_pct": 10,
        "seed": seed, "policy": policy, "schedule_sha256": "abc",
        "completion_ratio": metric_value, "deadline_miss_ratio": .2,
        "rejection_ratio": .1, "waiting_expiration_ratio": .1,
        "residual_ratio": 0.0, "throughput_per_second": 2.0,
        "throughput_per_minute": 120.0, "mean_completed_response_ms": 50.0,
        "p95_completed_response_ms": 100.0,
    }


def test_paired_differences_are_laya_minus_each_policy_and_keep_keys():
    rows = []
    for index, (trace, load, seed) in enumerate(sorted(expected_configurations())):
        for policy in ("LAYAAgent", "RandomAgent", "RoundRobinAgent", "GreedyAgent"):
            row = _episode(policy, .7 if policy == "LAYAAgent" else .5, seed)
            row.update(trace=trace, target_load=load, target_load_pct=round(load * 100),
                       schedule_sha256=f"hash-{index}")
            rows.append(row)
    paired = compare_episode_rows(rows)
    assert len(paired) == 99
    assert {row["comparison"] for row in paired} == {
        "LAYAAgent - RandomAgent", "LAYAAgent - RoundRobinAgent", "LAYAAgent - GreedyAgent"
    }
    assert all(row["delta_completion_ratio"] == pytest.approx(.2) for row in paired)
    assert all(row["schedule_sha256"].startswith("hash-") for row in paired)


def test_stratified_summary_marks_85_percent_small_n():
    rows = [_episode("LAYAAgent", .5, seed) for seed in (42, 43, 44)]
    for seed in (42, 43):
        row = _episode("LAYAAgent", .7, seed)
        row.update(trace="variable", target_load=.85, target_load_pct=85)
        rows.append(row)
    summaries = stratified_summaries(rows)
    stress = next(item for item in summaries if item["target_load_pct"] == 85)
    assert stress["n_episodes"] == 2
    assert "two seeds" in stress["sample_note"]


def test_episode_task_lifecycle_reconciliation_and_failure():
    summary = {
        "counts": {"scheduled_tasks": 2, "arrived_tasks": 2, "completed_tasks": 1,
                   "completed_on_time_tasks": 1, "completed_late_tasks": 0,
                   "expired_while_waiting_tasks": 1, "rejected_tasks": 0,
                   "residual_waiting_tasks": 0, "residual_in_service_tasks": 0,
                   "deadline_missed_tasks": 1, "accounting_consistent": True,
                   "simulation_steps": 2},
        "latency_all_completed_ms": {"count": 1, "mean": 12.0, "p95": 12.0},
    }
    outcomes = {"completed_on_time": 1, "completed_late": 0,
                "expired_while_waiting": 1, "rejected": 0,
                "residual_waiting": 0, "residual_in_service": 0}
    task_data = {"outcomes": outcomes, "rows": 2, "completed_rows": 1,
                 "deadline_missed_rows": 1, "response_times_ms": [12.0],
                 "decision_wall_times_ms": [1.0, 1.0]}
    checks = _validate_summary_task_rows(
        summary, task_data, {"status": "completed", "schedule_sha256": "abc"}, "abc", False
    )
    assert all(checks.values())
    outcomes["rejected"] = 1
    with pytest.raises(AnalysisError, match="Episode reconciliation failed"):
        _validate_summary_task_rows(
            summary, task_data, {"status": "completed", "schedule_sha256": "abc"}, "abc", False
        )


def test_analysis_metric_definitions_keep_horizon_and_completed_population():
    counts = {"arrived_tasks": 4, "completed_tasks": 2, "scheduled_tasks": 4,
              "completed_on_time_tasks": 1, "completed_late_tasks": 1,
              "deadline_missed_tasks": 3, "rejected_tasks": 1,
              "expired_while_waiting_tasks": 1, "residual_waiting_tasks": 0,
              "residual_in_service_tasks": 0, "actual_steps": 10}
    summary = {"counts": counts,
               "throughput": {"arrival_horizon_seconds": 10,
                              "total_simulation_seconds_including_drain": 11},
               "deadline": {"deadline_miss_ratio": .75, "rejection_ratio": .25},
               "latency_all_completed_ms": {"count": 2, "mean": 40, "p95": 70}}
    task_data = {"rows": 4, "outcomes": {}, "completed_rows": 2}
    row = build_episode_metric({"trace_label": "stable", "target_load": .1, "seed": 42,
                                "schedule_sha256": "abc", "artifact_directory": "episode"},
                               "LAYAAgent", summary, {"actual_steps": 10}, task_data,
                               {"valid": 4}, 10)
    assert row["completion_ratio"] == .5
    assert row["deadline_miss_ratio"] == .75
    assert row["throughput_per_second"] == .2
    assert row["response_population"] == "completed_tasks_only"


def test_pair_index_rejects_missing_policy_rows(tmp_path):
    path = tmp_path / "paired.csv"
    path.write_text(
        "trace_label,target_load,seed,schedule_sha256,algorithm,artifact_directory,paired_baseline_count,paired_baseline_algorithms\n"
        "stable,0.1,42,abc,LAYAAgent,/a,3,\"[\\\"RandomAgent\\\",\\\"RoundRobinAgent\\\",\\\"GreedyAgent\\\"]\"\n",
        encoding="utf-8",
    )
    with pytest.raises(AnalysisError, match="Expected 132 paired-index rows"):
        validate_paired_index(path, [], [])


def _write_task_csv(path, *, outcome="completed_on_time", response="12.0",
                    destination="edge_1", attempted="Edge1", accepted="True"):
    fields = ["task_id", "outcome", "accepted", "destination", "attempted_destination",
              "response_time_ms", "deadline_missed", "decision_latency_ms"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"task_id": "1", "outcome": outcome, "accepted": accepted,
                         "destination": destination, "attempted_destination": attempted,
                         "response_time_ms": response, "deadline_missed": "False",
                         "decision_latency_ms": "1.0"})


def test_completed_task_requires_response_time(tmp_path):
    path = tmp_path / "tasks.csv"
    _write_task_csv(path, outcome="completed_late", response="")
    with pytest.raises(AnalysisError, match="response_time_ms required"):
        _counter_task_csv(path)


@pytest.mark.parametrize("outcome", ["rejected", "expired_while_waiting", "residual_waiting", "residual_in_service"])
def test_noncompleted_task_must_not_have_response_time(tmp_path, outcome):
    path = tmp_path / "tasks.csv"
    _write_task_csv(path, outcome=outcome, response="12.0", accepted="False",
                    destination="", attempted="edge_1")
    with pytest.raises(AnalysisError, match="response_time_ms must be absent"):
        _counter_task_csv(path)


def test_task_destinations_are_normalized_and_accepted_destination_matches_attempt(tmp_path):
    assert normalize_destination("Edge1") == "edge_1"
    assert normalize_destination(" EDGE_1 ") == "edge_1"
    assert normalize_destination("LOCAL") == "local"
    path = tmp_path / "tasks.csv"
    _write_task_csv(path, destination="Edge1", attempted="edge_1")
    task_data = _counter_task_csv(path)
    assert task_data["accepted_by_destination"] == {"edge_1": 1}
    assert task_data["attempted_by_destination"] == {"edge_1": 1}


def test_accepted_task_must_preserve_attempted_destination(tmp_path):
    path = tmp_path / "tasks.csv"
    _write_task_csv(path, destination="edge_2", attempted="Edge1")
    with pytest.raises(AnalysisError, match="differs from its attempted destination"):
        _counter_task_csv(path)


def test_missing_attempted_destination_fails_for_task_records(tmp_path):
    path = tmp_path / "tasks.csv"
    _write_task_csv(path, outcome="rejected", response="", accepted="False",
                    destination="", attempted="")
    with pytest.raises(AnalysisError, match="Missing attempted_destination"):
        _counter_task_csv(path)


def test_laya_counter_reconciliation_tracks_overlapping_supported_categories():
    summary = {"invalid_responses": 3, "model_failures": 1, "model_load_error": None}
    reasons = Counter({
        "invalid_choice_label": 1,
        "malformed_or_missing_choice_response": 1,
        "inference_error:RuntimeError: timeout": 1,
    })
    result = reconcile_laya_counters(reasons, summary)
    assert all(result["checks"].values())
    assert result["response_error_count"] == 3
    assert result["inference_failure_count"] == 1


def test_laya_load_failure_fallbacks_are_not_all_counted_as_model_failures():
    summary = {"invalid_responses": 0, "model_failures": 1,
               "model_load_error": "RuntimeError: unavailable"}
    result = reconcile_laya_counters(Counter({"model_load_failed": 4}), summary)
    assert all(result["checks"].values())
    assert result["model_load_fallback_decisions"] == 4
    assert result["response_error_count"] == 0


def test_laya_counter_rejects_undercounted_model_load_failure():
    summary = {"invalid_responses": 0, "model_failures": 0,
               "model_load_error": "RuntimeError: unavailable"}
    result = reconcile_laya_counters(Counter({"model_load_failed": 3}), summary)
    assert not result["checks"]["model_failure_counter_matches_inference_and_load_failures"]


def test_unknown_fallback_reason_is_reported_without_forcing_counter_category():
    result = reconcile_laya_counters(Counter({"future_fallback_kind": 2}),
                                    {"invalid_responses": 0, "model_failures": 0,
                                     "model_load_error": None})
    assert all(result["checks"].values())
    assert result["other_fallback_reasons"] == {"future_fallback_kind": 2}


def test_laya_matrix_validation_json_is_authoritative_completion_gate(tmp_path):
    expected = sorted(expected_configurations())
    manifest = {
        "status": "completed", "configuration_count": 33, "episode_count_expected": 33,
        "episodes_completed": 33,
        "episodes": [{"trace_label": trace, "target_load": load, "seed": seed,
                      "schedule_sha256": f"hash-{i}", "validation_status": "PASS",
                      "artifact_directory": str(tmp_path / f"ep-{i}")}
                     for i, (trace, load, seed) in enumerate(expected)],
    }
    matrix_validation = {"status": "PASS", "expected_episodes": 33,
                         "completed_episodes": 33, "passed_episodes": 33, "failed_episodes": 0}
    (tmp_path / "matrix_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "matrix_validation.json").write_text(json.dumps(matrix_validation), encoding="utf-8")
    (tmp_path / "paired_comparison_index.csv").write_text("header\n", encoding="utf-8")
    records, _, _ = load_laya_records(tmp_path)
    assert len(records) == 33

    matrix_validation["status"] = "INCOMPLETE"
    (tmp_path / "matrix_validation.json").write_text(json.dumps(matrix_validation), encoding="utf-8")
    with pytest.raises(AnalysisError, match="matrix_validation.json is not authoritative PASS"):
        load_laya_records(tmp_path)


def test_report_reads_paired_index_counts_from_validation_checks(tmp_path):
    validation = {
        "status": "PASS",
        "episode_validation_count": 132,
        "checks": {"paired_index": {"rows": 132, "schedule_groups": 33}},
    }
    provenance = {
        "analysis_timestamp_utc": "2026-11-30T00:00:00+00:00",
        "laya_run_directory": "/results/laya-run",
        "analysis_script_sha256": "test-hash",
        "input_artifacts": [],
    }
    _report(tmp_path, [], [], [], [], [], [], validation, provenance, [])
    report = (tmp_path / "analysis_report.md").read_text(encoding="utf-8")
    assert "Paired index: 132 rows, 33 schedules, four policies per schedule." in report


def _make_recovery_fixture(out_dir):
    def write_rows(filename, rows):
        fields = list(rows[0])
        with (out_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    for filename, count in RECOVERY_CSV_ROWS.items():
        if filename == "stratified_summary.csv":
            row = {"trace": "stable", "target_load_pct": 10, "policy": "LAYAAgent",
                   "n_episodes": 3, "completion_ratio_mean": .8,
                   "deadline_miss_ratio_mean": .2, "throughput_per_minute_mean": 50,
                   "p95_completed_response_ms_mean": 100}
        elif filename == "paired_summary.csv":
            row = {"trace": "stable", "target_load_pct": 10,
                   "comparison": "LAYAAgent - GreedyAgent", "n_paired_schedules": 3,
                   "delta_completion_ratio_mean": .1, "delta_deadline_miss_ratio_mean": -.1,
                   "delta_throughput_per_minute_mean": 2,
                   "delta_p95_completed_response_ms_mean": -5}
        elif filename == "destination_analysis.csv":
            row = {"policy": "LAYAAgent", "destination": "edge_3",
                   "laya_selected_count": 1, "accepted_assignment_count": 1,
                   "rejected_attempt_count": 0}
        elif filename == "decision_overhead.csv":
            row = {"policy": "LAYAAgent", "decision_wall_mean_ms": 10,
                   "inference_mean_ms": 9, "model_load_latency_ms": 100}
            # Historical baseline rows have no LAYA inference/model-load timing;
            # CSV serialization represents those unavailable metrics as blanks.
            overhead_rows = [row.copy() for _ in range(count // 4)]
            for policy in ("RandomAgent", "RoundRobinAgent", "GreedyAgent"):
                overhead_rows.extend({
                    "policy": policy, "decision_wall_mean_ms": 10,
                    "inference_mean_ms": "", "model_load_latency_ms": "",
                } for _ in range(count // 4))
            write_rows(filename, overhead_rows)
            continue
        else:
            row = {"run_id": "fixture"}
        write_rows(filename, [row.copy() for _ in range(count)])

    for plot in RECOVERY_PLOTS:
        path = out_dir / plot
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("existing plot artifact", encoding="utf-8")
    metadata = {
        "analysis_timestamp_utc": "2026-11-30T00:00:00+00:00",
        "laya_run_directory": "/results/laya-run",
        "analysis_script_sha256": "original-script-hash",
        "input_artifacts": [],
        "plots": list(RECOVERY_PLOTS),
    }
    validation = {
        "status": "FAIL", "errors": ["KeyError: 'paired_index'"],
        "episode_validation_count": 132,
        "checks": {
            "baseline_count": 99, "laya_count": 33,
            "four_policies_per_schedule": True,
            "schedule_fingerprints_match": True,
            "paired_index": {"rows": 132, "schedule_groups": 33,
                             "rows_per_schedule": 4, "laya_keys_match_manifest": True},
            "episode_reconciliation": True,
            "task_rows_and_lifecycle_reconciled": True,
            "laya_decisions_reconciled": True,
            "time_series_steps_reconciled": True,
        },
    }
    (out_dir / "analysis_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (out_dir / "validation_report.json").write_text(json.dumps(validation), encoding="utf-8")


def test_report_recovery_uses_compact_outputs_and_preserves_validation_details(tmp_path):
    _make_recovery_fixture(tmp_path)
    validation = recover_report(tmp_path)
    report = (tmp_path / "analysis_report.md").read_text(encoding="utf-8")
    persisted = json.loads((tmp_path / "validation_report.json").read_text(encoding="utf-8"))
    assert "Paired index: 132 rows, 33 schedules, four policies per schedule." in report
    assert "report-only recovery" in report
    assert validation["status"] == persisted["status"] == "PASS"
    assert persisted["checks"]["paired_index"]["rows"] == 132
    assert persisted["report_recovery"]["original_errors"] == ["KeyError: 'paired_index'"]
    assert persisted["report_recovery"]["episode_task_or_timeseries_csvs_read"] is False
    assert "| RandomAgent | 33 | 10 | NA | NA |" in report


def test_report_recovery_treats_blank_optional_numeric_fields_as_unavailable(tmp_path):
    _make_recovery_fixture(tmp_path)
    validation = recover_report(tmp_path)
    report = (tmp_path / "analysis_report.md").read_text(encoding="utf-8")
    assert validation["status"] == "PASS"
    assert "| RandomAgent | 33 | 10 | NA | NA |" in report


def test_report_recovery_rejects_blank_required_destination_count(tmp_path):
    _make_recovery_fixture(tmp_path)
    path = tmp_path / "destination_analysis.csv"
    with path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
        fields = rows[0].keys()
    rows[0]["laya_selected_count"] = ""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(AnalysisError, match="destination_analysis.csv, column laya_selected_count"):
        recover_report(tmp_path)


def test_report_recovery_rejects_missing_compact_output(tmp_path):
    _make_recovery_fixture(tmp_path)
    (tmp_path / "paired_summary.csv").unlink()
    with pytest.raises(AnalysisError, match="Missing or empty report recovery inputs"):
        recover_report(tmp_path)
    assert not (tmp_path / "report_recovery.json").exists()


def test_report_recovery_rejects_failed_reconciliation_check(tmp_path):
    _make_recovery_fixture(tmp_path)
    validation_path = tmp_path / "validation_report.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation["checks"].pop("laya_decisions_reconciled")
    validation_path.write_text(json.dumps(validation), encoding="utf-8")
    with pytest.raises(AnalysisError, match="Existing validation checks are missing or failed"):
        recover_report(tmp_path)

