"""Run paired Random, Round Robin and Greedy Alibaba-trace baseline runs.

This runner is prepared for Phase 4. It is intentionally not invoked by tests
or by the Phase 4 preparation workflow; a normal invocation runs the requested
matrix, so use the CLI selectors deliberately.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from agents.round_robin_agent import RoundRobinAgent
from evaluation.phase3_metrics import new_experiment_id, schedule_fingerprint
from experiments.run_baselines import (
    DRAIN_TIMEOUT_MS, NUM_SERVERS, SEED, TARGET_LOAD_LEVEL, TASK_ATTRIBUTE_SEED,
    TRACE_END_POLICY, TRACE_START_OFFSET_MS, WORKLOAD_SEED, build_workload_schedule,
    make_env, run_agent,
)
from simulator.trace_player import TRACE_CONFIGS, TARGET_LOAD_LEVELS


def matrix_configurations(traces, load_targets, seeds) -> list[dict]:
    traces = list(traces)
    load_targets = [float(value) for value in load_targets]
    seeds = [int(value) for value in seeds]
    if not traces or any(trace not in TRACE_CONFIGS for trace in traces):
        raise ValueError(f"traces must be selected from {sorted(TRACE_CONFIGS)}")
    if not load_targets or any(value not in TARGET_LOAD_LEVELS for value in load_targets):
        raise ValueError(f"load targets must be selected from {TARGET_LOAD_LEVELS}")
    if not seeds or any(seed < 0 for seed in seeds):
        raise ValueError("at least one non-negative seed is required")
    if len(set(traces)) != len(traces) or len(set(load_targets)) != len(load_targets) \
            or len(set(seeds)) != len(seeds):
        raise ValueError("trace, load, and seed selections must not contain duplicates")
    return [
        {"trace_label": trace, "target_load": load, "seed": seed}
        for trace in traces for load in load_targets for seed in seeds
    ]


def seed_bundle(seed: int) -> dict[str, int]:
    """Keep the established seed triple at seed 42; vary it deterministically."""
    offset = int(seed) - SEED
    return {
        "environment_seed": int(seed),
        "workload_seed": WORKLOAD_SEED + offset,
        "task_attribute_seed": TASK_ATTRIBUTE_SEED + offset,
    }


def baseline_agents(seed: int, num_servers: int = NUM_SERVERS):
    return [
        RandomAgent(num_servers=num_servers, seed=seed),
        RoundRobinAgent(num_servers=num_servers),
        GreedyAgent(num_servers=num_servers),
    ]


def run_configuration(
    config: dict,
    experiment_id: str,
    output_root: str | Path,
    drain_timeout_ms: float = DRAIN_TIMEOUT_MS,
    start_offset_ms: float = TRACE_START_OFFSET_MS,
    end_offset_ms: float | None = None,
    schedule_builder: Callable = build_workload_schedule,
    env_builder: Callable = make_env,
    episode_runner: Callable = run_agent,
    agents=None,
) -> list[dict]:
    """Build one schedule and pass it unchanged to each baseline environment."""
    seeds = seed_bundle(config["seed"])
    schedule = schedule_builder(
        seed=seeds["environment_seed"],
        trace_label=config["trace_label"],
        target_load_level=config["target_load"],
        workload_seed=seeds["workload_seed"],
        task_attribute_seed=seeds["task_attribute_seed"],
        trace_start_offset_ms=start_offset_ms,
        trace_end_offset_ms=end_offset_ms,
        trace_end_policy=TRACE_END_POLICY,
        drain_timeout_ms=drain_timeout_ms,
        persist_metadata=False,
    )
    if schedule is None:
        raise RuntimeError("Phase 4 baseline matrix requires the Alibaba trace schedule")
    fingerprint = schedule_fingerprint(schedule)
    run_records = []
    for agent in (agents if agents is not None else baseline_agents(config["seed"])):
        env = env_builder(
            seed=seeds["environment_seed"], workload_schedule=schedule,
            drain_timeout_ms=drain_timeout_ms,
        )
        episode_runner(
            agent, env, 1,
            phase3_output_root=str(output_root),
            phase3_experiment_id=experiment_id,
            phase3_load_target=config["target_load"],
        )
        run_records.append({
            **config,
            **seeds,
            "algorithm": agent.name,
            "schedule_sha256": fingerprint,
            "artifact_directory": str(
                Path(output_root) / experiment_id / agent.name / config["trace_label"]
                / f"load_{config['target_load']:.2f}" / f"seed_{config['seed']}"
                / "episode_001"
            ),
        })
    return run_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired Phase 4 baseline configurations.")
    parser.add_argument("--traces", nargs="+", choices=tuple(TRACE_CONFIGS),
                        default=["stable", "variable", "transition"])
    parser.add_argument("--loads", nargs="+", type=float, choices=TARGET_LOAD_LEVELS,
                        default=list(TARGET_LOAD_LEVELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED],
                        help="reproducible paired simulation seeds; default: 42")
    parser.add_argument("--start-offset-ms", type=float, default=TRACE_START_OFFSET_MS)
    parser.add_argument("--end-offset-ms", type=float, default=None,
                        help="optional trace-window end; omit for the full 90-minute horizon")
    parser.add_argument("--drain-timeout-ms", type=float, default=DRAIN_TIMEOUT_MS)
    parser.add_argument("--output-root", default=str(
        Path(__file__).resolve().parent / "results" / "phase4"
    ))
    args = parser.parse_args()

    configs = matrix_configurations(args.traces, args.loads, args.seeds)
    experiment_id = new_experiment_id("phase4-baselines")
    output_root = Path(args.output_root).resolve()
    experiment_dir = output_root / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running",
        "experiment_id": experiment_id,
        "algorithms": ["RandomAgent", "RoundRobinAgent", "GreedyAgent"],
        "trace_labels": args.traces,
        "load_targets": args.loads,
        "seeds": args.seeds,
        "arrival_horizon_policy": "full selected trace unless --end-offset-ms is supplied",
        "drain_timeout_ms": args.drain_timeout_ms,
        "same_schedule_per_configuration_across_algorithms": True,
        "configuration_count": len(configs),
        "run_count": len(configs) * 3,
        "runs": [],
    }
    manifest_path = experiment_dir / "experiment_matrix.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    for index, config in enumerate(configs, start=1):
        manifest["runs"].extend(run_configuration(
            config, experiment_id, output_root, args.drain_timeout_ms,
            args.start_offset_ms, args.end_offset_ms,
        ))
        manifest["configurations_completed"] = index
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
        print(f"Completed configuration {index}/{len(configs)}: {config}")
    manifest["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    print(f"Phase 4 baseline outputs: {experiment_dir}")


if __name__ == "__main__":
    main()
