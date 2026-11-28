"""Run the one approved Phase 3 instrumentation validation episode.

This is a fixed Edge 1 action-policy validation, not an algorithm comparison.
It performs no LLM calls and never overwrites an existing run directory.
"""

from __future__ import annotations

import csv
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from experiments.run_baselines import (
    DATA_DIR, DRAIN_TIMEOUT_MS, NUM_SERVERS, SEED, TARGET_LOAD_LEVEL,
    TASK_ATTRIBUTE_SEED, TRACE_END_OFFSET_MS, TRACE_END_POLICY,
    TRACE_LABEL, TRACE_START_OFFSET_MS, WORKLOAD_SEED, make_env,
)
from evaluation.phase3_metrics import (
    EpisodeMetricsCollector, build_run_metadata, episode_output_directory,
    new_experiment_id,
)
from simulator.trace_player import TracePlayer


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 3 metrics on a stable trace window.")
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="use a 2-second trace window to verify the complete runner/output path",
    )
    parser.add_argument("--output-root", default=None,
                        help="optional result root; defaults to experiments/results/phase3")
    args = parser.parse_args()
    schedule_started = time.perf_counter()
    player = TracePlayer(
        csv_path=DATA_DIR,
        interval_ms=10.0,
        workload_seed=WORKLOAD_SEED,
        simulation_seed=SEED,
        trace_label="stable",
        target_load_level=0.10,
        task_attribute_seed=TASK_ATTRIBUTE_SEED,
        trace_start_offset_ms=TRACE_START_OFFSET_MS,
        trace_end_offset_ms=2_000.0 if args.smoke_test else TRACE_END_OFFSET_MS,
        trace_end_policy=TRACE_END_POLICY,
    ).load(verbose=False)
    schedule = player.schedule
    schedule_seconds = time.perf_counter() - schedule_started
    env = make_env(seed=SEED, workload_schedule=schedule,
                   drain_timeout_ms=DRAIN_TIMEOUT_MS)

    output_root = (Path(args.output_root).resolve() if args.output_root else
                   Path(__file__).resolve().parent / "results" / "phase3")
    experiment_id = new_experiment_id("phase3-smoke" if args.smoke_test else "phase3-validation")
    output_dir = episode_output_directory(
        output_root, experiment_id, "fixed_edge_1", "stable", "load_0.10", SEED, 1
    )
    metadata = build_run_metadata(env, "fixed_edge_1", 1, SEED, 0.10)
    metadata.update({
        "experiment_id": experiment_id,
        "policy": "fixed action 1 (Edge Server 1) whenever a task decision is pending",
        "validation_only": True,
        "smoke_test": args.smoke_test,
        "external_llm_calls": 0,
        "task_generation_seed": TASK_ATTRIBUTE_SEED,
        "workload_generation_seed": WORKLOAD_SEED,
        "schedule_generation_wall_seconds": schedule_seconds,
    })
    collector = EpisodeMetricsCollector(output_dir, env, metadata)

    simulation_started = time.perf_counter()
    state = env.reset()
    for _ in range(env.max_episode_steps):
        # Constant action policy: selecting Edge 1 is not an algorithm decision.
        # No-task steps are still advanced, but no inference latency is recorded.
        decision_started = time.perf_counter_ns()
        action = 1
        decision_latency_ms = ((time.perf_counter_ns() - decision_started) / 1_000_000.0
                               if state.get("task") else None)
        next_state, _, done, info = env.step(action)
        collector.record_step(info, decision_latency_ms)
        state = next_state
        if done:
            break
    simulation_seconds = time.perf_counter() - simulation_started
    episode_stats = env.get_episode_stats()
    collector.metadata["simulation_wall_clock_seconds"] = simulation_seconds
    summary = collector.finalize(episode_stats)

    if not summary["counts"]["accounting_consistent"]:
        raise RuntimeError("Lifecycle task accounting failed validation")
    if summary["counts"]["task_rows"] != summary["counts"]["arrived_tasks"]:
        raise RuntimeError("Task CSV row count does not match arrived-task count")
    if not all(summary["counts"][key] for key in (
            "task_rows_match_arrivals", "task_completion_rows_match_count",
            "task_terminal_rows_match_arrivals")):
        raise RuntimeError("Task event rows do not reconcile with lifecycle totals")
    resources = summary["resources"]
    if sum(row["response_time"]["count"] for row in resources) != summary["counts"]["completed_tasks"]:
        raise RuntimeError("Per-resource completion records do not match episode total")
    if summary["energy"]["total_system_energy"] is not None:
        raise RuntimeError("Unsupported total energy must remain unavailable")

    task_csv = output_dir / "task_metrics.csv"
    with task_csv.open(newline="", encoding="utf-8") as task_file:
        task_rows = list(csv.DictReader(task_file))
    completed_latencies = [float(row["response_time_ms"]) for row in task_rows
                           if row["response_time_ms"] not in ("", None)]
    expected = np.percentile(completed_latencies, [50, 90, 95, 99], method="linear") if completed_latencies else []
    actual = summary["latency_all_completed_ms"]
    if completed_latencies and not np.allclose(
            expected, [actual["median_p50"], actual["p90"], actual["p95"], actual["p99"]]):
        raise RuntimeError("Episode percentile summary does not match task-level CSV")
    if not (output_dir / "episode_summary.json").is_file():
        raise RuntimeError("Episode summary JSON was not written")
    if not (output_dir / "resource_metrics.csv").is_file():
        raise RuntimeError("Resource metrics CSV was not written")
    if not (output_dir / "timeseries_metrics.csv").is_file():
        raise RuntimeError("Time-series CSV was not written")
    if not (output_dir / "run_metadata.json").is_file():
        raise RuntimeError("Run metadata JSON was not written")

    print(json.dumps({
        "output_directory": str(output_dir),
        "schedule_generation_seconds": schedule_seconds,
        "simulation_wall_seconds": simulation_seconds,
        "steps": summary["counts"]["simulation_steps"],
        "scheduled_tasks": summary["counts"]["scheduled_tasks"],
        "arrived_tasks": summary["counts"]["arrived_tasks"],
        "completed_tasks": summary["counts"]["completed_tasks"],
        "accounting_consistent": summary["counts"]["accounting_consistent"],
        "latency_p50_p90_p95_p99_ms": [actual["median_p50"], actual["p90"], actual["p95"], actual["p99"]],
        "task_csv_rows": len(task_rows),
        "resources": [{"resource": row["resource"],
                       "completed": row["response_time"]["count"],
                       "cpu_utilization_arrival": row["cpu_utilization_arrival"],
                       "cpu_utilization_total": row["cpu_utilization_total"]}
                      for row in resources],
        "energy_status": summary["energy"]["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
