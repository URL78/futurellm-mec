import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.phase3_metrics import (
    EpisodeMetricsCollector, create_run_directory, json_safe,
    non_overwriting_path, summarize_values,
)
from simulator.environment import MECEnvironment


class MetricHarness:
    def __init__(self, end_ms=20.0):
        self.device = SimpleNamespace(
            device_id=0, cpu_speed_ghz=1.2, battery_capacity_mah=4000,
            current_time_ms=0.0, local_queue=[], current_local_task=None,
            busy_time_last_step_ms=0.0, queue_area_last_step_task_ms=0.0,
            total_energy_mah=0.0,
        )
        self.servers = [SimpleNamespace(
            server_id=i, cpu_speed_ghz=2.0, capacity_tasks_per_sec=5,
            max_queue_length=10, queue=[], current_task=None,
            busy_time_last_step_ms=0.0, queue_area_last_step_task_ms=0.0,
        ) for i in range(1, 5)]
        self._trace_end_ms = end_ms
        self.episode_length = 100
        self.time_step_ms = 10.0
        self.drain_timeout_ms = 20.0
        self.seed = 42


def arrival(task_id, arrival=1.0, deadline=100.0):
    return {
        "task_id": task_id, "arrival_time_ms": arrival, "deadline_ms": deadline,
        "cpu_demand_cycles": 0.5, "input_size_kb": 10.0, "priority": 1,
        "task_type": "background_sync", "service_id": "svc",
        "instance_ids": ["instance"], "observation_timestamp_ms": 0,
        "observed_metric": "providerRPC_MCR", "observed_mcr_calls_per_second": 2.0,
        "arrival_rate_calls_per_second": 0.2, "source_observations": [["instance", 2.0]],
    }


def life(task_ids=(1,), late=(), rejected=(), expired=(), residual_wait=(), residual_service=(),
         end=30.0):
    late, rejected, expired = set(late), set(rejected), set(expired)
    residual_wait, residual_service = set(residual_wait), set(residual_service)
    all_ids = set(task_ids)
    ontime = all_ids - late - rejected - expired - residual_wait - residual_service
    misses = late | expired
    return {
        "scheduled_tasks": len(all_ids), "arrived_tasks": len(all_ids),
        "completed_tasks": len(ontime | late),
        "completed_before_deadline_tasks": len(ontime),
        "completed_before_deadline_task_ids": sorted(ontime),
        "completed_after_deadline_tasks": len(late),
        "completed_after_deadline_task_ids": sorted(late),
        "deadline_missed_tasks": len(misses), "deadline_missed_task_ids": sorted(misses),
        "expired_while_waiting_tasks": len(expired), "expired_task_ids": sorted(expired),
        "rejected_tasks": len(rejected), "rejected_task_ids": sorted(rejected),
        "expired_tasks": len(expired), "waiting_tasks": len(residual_wait),
        "decision_waiting_tasks": 0, "resource_waiting_tasks": len(residual_wait),
        "in_service_tasks": len(residual_service),
        "residual_tasks_after_drain_timeout": len(residual_wait | residual_service),
        "residual_waiting_after_drain_timeout": len(residual_wait),
        "residual_in_service_after_drain_timeout": len(residual_service),
        "residual_waiting_task_ids": sorted(residual_wait),
        "residual_in_service_task_ids": sorted(residual_service),
        "residual_task_ids": sorted(residual_wait | residual_service),
        "residual_overdue_task_ids": [], "mean_response_time_ms": 10.0,
        "response_time_by_task_id_ms": {}, "drain_timed_out": bool(residual_wait or residual_service),
        "simulation_time_ms": end, "arrival_horizon_ms": 20.0,
        "drain_timeout_ms": 20.0, "accounting_consistent": True, "total_steps": 3,
    }


def completed(task_id, arrival_ms, assigned_ms, start_ms, finish_ms, late=False):
    return {
        "task_id": task_id, "arrival_time_ms": arrival_ms,
        "assigned_time_ms": assigned_ms, "start_time_ms": start_ms,
        "finish_time_ms": finish_ms, "response_time_ms": finish_ms - arrival_ms,
        "deadline_missed": late,
    }


def make_collector(tmp_path, tasks=(1,), late=(), rejected=(), expired=(),
                   residual_wait=(), residual_service=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    env = MetricHarness()
    collector = EpisodeMetricsCollector(tmp_path, env, {"trace": {"trace_label": "fixture"}})
    return env, collector


def record_two_resource_completions(env, collector):
    env.device.local_queue = [object(), object()]
    env.device.busy_time_last_step_ms = 5.0
    env.device.queue_area_last_step_task_ms = 20.0
    env.device.current_time_ms = 10.0
    collector.record_step({"simulation_time_ms": 10.0, "phase": "arrivals",
                           "arrived_task_metrics": [arrival(1, 1.0), arrival(2, 2.0)],
                           "task_id": None, "queue_lengths": []}, 0.2)
    env.device.local_queue = []
    env.device.busy_time_last_step_ms = 0.0
    env.device.busy_time_last_step_ms = 5.0
    env.device.queue_area_last_step_task_ms = 0.0
    env.servers[0].queue = []
    env.device.current_time_ms = 20.0
    collector.record_step({"simulation_time_ms": 20.0, "phase": "arrivals",
                           "task_id": 1, "action": 0, "accepted": True,
                           "completed_task_metrics": [completed(1, 1.0, 10.0, 10.0, 18.0)]}, 0.3)
    env.servers[0].queue = [object(), object(), object()]
    env.device.busy_time_last_step_ms = 0.0
    env.servers[0].busy_time_last_step_ms = 5.0
    env.device.queue_area_last_step_task_ms = 0.0
    env.servers[0].queue_area_last_step_task_ms = 0.0
    env.device.current_time_ms = 30.0
    collector.record_step({"simulation_time_ms": 30.0, "phase": "draining",
                           "task_id": 2, "action": 1, "accepted": True,
                           "completed_task_metrics": [completed(2, 2.0, 20.0, 20.0, 28.0)]}, 0.4)


def test_percentiles_use_linear_type7_convention():
    result = summarize_values([1, 2, 3, 4, 5])
    assert result["mean"] == 3
    assert result["median_p50"] == 3
    assert result["p90"] == pytest.approx(4.6)
    assert result["p95"] == pytest.approx(4.8)
    assert result["p99"] == pytest.approx(4.96)
    assert result["std_population"] == pytest.approx(np.std([1, 2, 3, 4, 5]))


def test_empty_latency_collection_is_null_not_zero():
    result = summarize_values([])
    assert result["count"] == 0
    assert result["mean"] is None
    assert result["p95"] is None


def test_local_and_edge_completion_groups_are_separate(tmp_path):
    env, collector = make_collector(tmp_path, tasks=(1, 2))
    record_two_resource_completions(env, collector)
    summary = collector.finalize({"lifecycle": life((1, 2), end=30.0)})
    resources = {r["resource"]: r for r in summary["resources"]}
    assert resources["local"]["response_time"]["count"] == 1
    assert resources["edge_1"]["response_time"]["count"] == 1
    assert resources["edge_2"]["response_time"]["count"] == 0
    assert resources["edge_2"]["response_time"]["mean"] is None
    assert summary["counts"]["task_rows_match_arrivals"]
    assert summary["counts"]["task_completion_rows_match_count"]
    assert summary["counts"]["task_terminal_rows_match_arrivals"]


def test_response_time_comes_from_original_arrival_and_finish(tmp_path):
    env, collector = make_collector(tmp_path)
    record_two_resource_completions(env, collector)
    collector.finalize({"lifecycle": life((1, 2), end=30.0)})
    rows = list(csv.DictReader((tmp_path / "task_metrics.csv").open(encoding="utf-8")))
    row = next(row for row in rows if row["task_id"] == "1")
    assert float(row["response_time_ms"]) == 17.0
    assert float(row["arrival_time_ms"]) == 1.0


def test_on_time_and_late_completion_classification_is_preserved(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.record_step({"simulation_time_ms": 10, "arrived_task_metrics": [arrival(1, deadline=5)],
                           "task_id": 1, "action": 1, "accepted": True,
                           "completed_task_metrics": [completed(1, 1, 1, 2, 8, late=True)]}, 1.0)
    result = collector.finalize({"lifecycle": life((1,), late=(1,), end=10)})
    assert result["counts"]["completed_late_tasks"] == 1
    assert result["deadline"]["deadline_miss_ratio"] == 1.0


def test_deadline_miss_ratio_uses_arrived_task_denominator(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.record_step({"simulation_time_ms": 10,
                           "arrived_task_metrics": [arrival(1), arrival(2)],
                           "task_id": 2, "action": 1, "accepted": False}, 0.1)
    result = collector.finalize({"lifecycle": life((1, 2), rejected=(2,), late=(1,), end=10)})
    assert result["deadline"]["deadline_miss_ratio"] == 0.5
    assert result["deadline"]["rejection_ratio"] == 0.5
    assert result["counts"]["rejected_tasks"] == 1


def test_rejection_is_not_implicitly_counted_as_deadline_miss(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.record_step({"simulation_time_ms": 10,
                           "arrived_task_metrics": [arrival(1)],
                           "task_id": 1, "action": 1, "accepted": False}, 0.1)
    result = collector.finalize({"lifecycle": life((1,), rejected=(1,), end=10)})
    assert result["counts"]["deadline_missed_tasks"] == 0
    assert result["deadline"]["rejection_ratio"] == 1.0


def test_throughput_primary_denominator_is_arrival_horizon(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.record_step({"simulation_time_ms": 10, "arrived_task_metrics": [arrival(1)],
                           "task_id": 1, "action": 1, "accepted": True,
                           "completed_task_metrics": [completed(1, 1, 1, 2, 8)]}, 0.1)
    result = collector.finalize({"lifecycle": life((1,), end=30)})
    assert result["throughput"]["arrival_horizon_seconds"] == 0.02
    assert result["throughput"]["total_simulation_seconds_including_drain"] == 0.03
    assert result["throughput"]["completed_per_second_arrival_horizon"] == 50.0
    assert result["throughput"]["completed_per_second_total_simulation"] == pytest.approx(33.3333333333)


def test_queue_snapshots_are_written_and_time_weighted(tmp_path):
    env, collector = make_collector(tmp_path, tasks=(1, 2))
    record_two_resource_completions(env, collector)
    result = collector.finalize({"lifecycle": life((1, 2), end=30)})
    local = next(r for r in result["resources"] if r["resource"] == "local")
    assert local["average_waiting_queue_length"] == pytest.approx(2 / 3)
    assert local["maximum_waiting_queue_length"] == 2
    with (tmp_path / "timeseries_metrics.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert rows[-1]["edge_1_waiting_queue"] == "3"


def test_cpu_busy_time_is_separate_from_queue_occupancy(tmp_path):
    env, collector = make_collector(tmp_path, tasks=(1, 2))
    record_two_resource_completions(env, collector)
    result = collector.finalize({"lifecycle": life((1, 2), end=30)})
    local = next(r for r in result["resources"] if r["resource"] == "local")
    assert local["cpu_utilization_arrival"] == pytest.approx(0.5)
    assert local["average_waiting_queue_length"] == pytest.approx(2 / 3)
    assert local["cpu_utilization_total"] == pytest.approx(1 / 3)


def test_busy_time_counters_measure_active_execution_only():
    from simulator.edge_server import EdgeServer, Task
    server = EdgeServer(1, 2.0, 5.0, seed=7)
    task = Task(1, 1.0, 1000.0, 1000.0, "test", 1, 0.0)
    waiting = Task(2, 1.0, 1000.0, 1000.0, "test", 1, 0.0)
    server.accept_task(task)
    server.accept_task(waiting)
    server.step(10.0)
    assert server.busy_time_last_step_ms == 10.0
    assert server.total_busy_time_ms == 10.0
    assert server.queue_area_last_step_task_ms == 10.0
    server.reset()
    assert server.total_busy_time_ms == 0.0

    from simulator.mobile_device import MobileDevice
    device = MobileDevice(0, seed=8)
    local_1 = Task(3, 1.0, 1000.0, 1000.0, "test", 1, 0.0)
    local_2 = Task(4, 1.0, 1000.0, 1000.0, "test", 1, 0.0)
    assert device.process_locally(local_1)
    assert device.process_locally(local_2)
    device.step(10.0)
    assert device.busy_time_last_step_ms == 10.0
    assert device.queue_area_last_step_task_ms == 10.0


def test_queue_full_rejections_are_attributed_to_attempted_resource(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.record_step({"simulation_time_ms": 10, "arrived_task_metrics": [arrival(1)],
                           "task_id": 1, "action": 2, "accepted": False}, 0.2)
    result = collector.finalize({"lifecycle": life((1,), rejected=(1,), end=10)})
    resources = {r["resource"]: r for r in result["resources"]}
    assert resources["edge_2"]["queue_full_rejections"] == 1
    assert resources["edge_1"]["queue_full_rejections"] == 0


def test_expired_and_residual_outcomes_remain_distinct(tmp_path):
    env, collector = make_collector(tmp_path, tasks=(1, 2))
    collector.record_step({"simulation_time_ms": 10,
                           "arrived_task_metrics": [arrival(1), arrival(2)],
                           "task_id": 1, "action": 1, "accepted": True,
                           "expired_task_metrics": [{"task_id": 1, "waiting_time_ms": 9.0}]}, 0.1)
    result = collector.finalize({"lifecycle": life((1, 2), expired=(1,), residual_wait=(2,), end=10)})
    rows = {row["task_id"]: row for row in csv.DictReader(
        (tmp_path / "task_metrics.csv").open(encoding="utf-8"))}
    assert rows["1"]["outcome"] == "expired_while_waiting"
    assert rows["2"]["outcome"] == "residual_waiting"
    assert result["counts"]["expired_while_waiting_tasks"] == 1
    assert result["counts"]["residual_waiting_tasks"] == 1


def test_energy_is_unavailable_when_models_are_not_defensible(tmp_path):
    env, collector = make_collector(tmp_path)
    result = collector.finalize({"lifecycle": life((), end=0)})
    assert result["energy"]["mobile_execution_energy"] is None
    assert result["energy"]["edge_execution_energy_by_server"] is None
    assert result["energy"]["communication_energy"] is None
    assert result["energy"]["total_system_energy"] is None
    assert "internally inconsistent" in result["energy"]["status"]


def test_decision_latency_is_distinct_from_simulated_response_time(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.record_step({"simulation_time_ms": 10, "arrived_task_metrics": [arrival(1)],
                           "task_id": 1, "action": 1, "accepted": True,
                           "completed_task_metrics": [completed(1, 1, 1, 2, 8)]}, 12.5, 7.0)
    result = collector.finalize({"lifecycle": life((1,), end=10)})
    assert result["decision_wall_latency_ms"]["mean"] == 12.5
    assert result["llm_api_latency_ms"]["mean"] == 7.0
    assert result["latency_all_completed_ms"]["mean"] == 7.0


def test_llm_call_latency_telemetry_handles_api_error_without_network():
    from agents.llm_agent import LLMAgent
    agent = LLMAgent(min_call_interval_s=0.0)
    agent._get_client = lambda: (_ for _ in ()).throw(RuntimeError("controlled test error"))
    result = agent._call_llm("test prompt", 100.0)
    assert result.parse_method == "fallback"
    assert agent.last_call_kind == "api_error"
    assert agent.last_call_latency_ms is not None
    assert agent.last_call_latency_ms >= 0.0


def test_json_serialization_preserves_null_metrics(tmp_path):
    env, collector = make_collector(tmp_path)
    collector.finalize({"lifecycle": life((), end=0)})
    summary = json.loads((tmp_path / "episode_summary.json").read_text(encoding="utf-8"))
    assert summary["latency_all_completed_ms"]["mean"] is None
    assert json_safe(float("nan")) is None


def test_task_csv_rows_match_arrival_and_completion_aggregates(tmp_path):
    env, collector = make_collector(tmp_path, tasks=(1, 2))
    record_two_resource_completions(env, collector)
    result = collector.finalize({"lifecycle": life((1, 2), end=30)})
    rows = list(csv.DictReader((tmp_path / "task_metrics.csv").open(encoding="utf-8")))
    assert len(rows) == result["counts"]["arrived_tasks"] == 2
    assert sum(row["outcome"].startswith("completed") for row in rows) == result["counts"]["completed_tasks"]


def test_identical_events_produce_equivalent_metrics(tmp_path):
    results = []
    for run in ("one", "two"):
        env, collector = make_collector(tmp_path / run)
        record_two_resource_completions(env, collector)
        results.append(collector.finalize({"lifecycle": life((1, 2), end=30)}))
    assert results[0]["latency_all_completed_ms"] == results[1]["latency_all_completed_ms"]
    assert results[0]["counts"] == results[1]["counts"]
    assert results[0]["resources"] == results[1]["resources"]


def test_output_directory_refuses_to_overwrite(tmp_path):
    first = create_run_directory(tmp_path, "exp", "greedy", "stable", "load_0.1", 42)
    assert first.is_dir()
    with pytest.raises(FileExistsError):
        create_run_directory(tmp_path, "exp", "greedy", "stable", "load_0.1", 42)


def test_existing_summary_path_gets_run_qualified_name(tmp_path):
    original = tmp_path / "baselines.csv"
    original.write_text("old", encoding="utf-8")
    output = non_overwriting_path(original, "run-123")
    assert output.name == "baselines__run-123.csv"
    assert original.read_text(encoding="utf-8") == "old"


def test_agent_state_and_action_dimensions_are_unchanged():
    env = MECEnvironment(num_servers=4, time_step_ms=10.0, seed=42)
    assert env.state_dim == 45
    assert env.action_space_size == 5

