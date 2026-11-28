"""
experiments/run_baselines.py
=============================
Runs all baseline agents and prints a comparison table.

What this does:
  1. Creates the MEC environment with Alibaba trace data
  2. Runs Random, RoundRobin, and Greedy agents for N episodes each
  3. Prints a side-by-side comparison table
  4. Saves results to experiments/results/baselines.csv

Why we run this BEFORE building the LLM:
  These numbers are your research targets.
  Your LLM must beat Greedy on:
    - mean latency
    - deadline miss rate (especially under bursts)
    - queue overflow rate

  If Greedy misses 12% of deadlines under burst traffic,
  your paper needs to show LLM misses <8%. These baselines
  define what "improvement" means.

Run from project root:
    python experiments/run_baselines.py

Runtime: ~2-5 minutes for 20 episodes per agent.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import csv
import json
import argparse
import time
import numpy as np
from simulator.environment import MECEnvironment
from simulator.trace_player import TracePlayer
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from agents.round_robin_agent import RoundRobinAgent
from agents.laya_agent import LAYAAgent, check_laya_dependency
from evaluation.metrics import MetricsTracker, EpisodeResult
from evaluation.phase3_metrics import (
    EpisodeMetricsCollector, build_run_metadata, episode_output_directory,
    new_experiment_id, non_overwriting_path, trace_load_label,
)

# ── Config ────────────────────────────────────────────────────────
DATA_DIR = os.path.abspath(os.path.join(
    os.path.dirname(__file__), "..", "data", "alibaba_v2021", "filtered",
    "providerRPC_MCR_40_services_instance_preserving.csv",
))
NUM_EPISODES = 20       # increase to 100 for final results
NUM_SERVERS  = 4
EPISODE_LEN  = 200      # timesteps per episode
SEED         = 42
WORKLOAD_SEED = 4201
TASK_ATTRIBUTE_SEED = 4202
TRACE_LABEL = "stable"       # stable, variable, or transition; exactly one series per schedule
TARGET_LOAD_LEVEL = 0.10      # supported levels: 0.10, 0.40, 0.70, 0.85
KAPPA = None                  # set a positive explicit value to override target-load calibration
TRACE_START_OFFSET_MS = 0.0
TRACE_END_OFFSET_MS = None    # None uses the selected trace-end policy
TRACE_END_POLICY = "stop_at_last_bucket_end"
DRAIN_TIMEOUT_MS = 60_000.0
USE_TRACE    = True     # set False to use synthetic TaskGenerator instead
# ──────────────────────────────────────────────────────────────────

def build_workload_schedule(
    seed: int = SEED,
    trace_label: str = TRACE_LABEL,
    target_load_level=None,
    kappa=KAPPA,
    workload_seed: int = WORKLOAD_SEED,
    task_attribute_seed: int = TASK_ATTRIBUTE_SEED,
    trace_start_offset_ms: float = TRACE_START_OFFSET_MS,
    trace_end_offset_ms=TRACE_END_OFFSET_MS,
    trace_end_policy: str = TRACE_END_POLICY,
    drain_timeout_ms: float = DRAIN_TIMEOUT_MS,
    persist_metadata: bool = True,
):
    if not USE_TRACE:
        return None
    if kappa is None and target_load_level is None:
        target_load_level = TARGET_LOAD_LEVEL
    player = TracePlayer(
        csv_path=DATA_DIR,
        interval_ms=10.0,
        workload_seed=workload_seed,
        simulation_seed=seed,
        trace_label=trace_label,
        target_load_level=target_load_level,
        kappa=kappa,
        task_attribute_seed=task_attribute_seed,
        trace_start_offset_ms=trace_start_offset_ms,
        trace_end_offset_ms=trace_end_offset_ms,
        trace_end_policy=trace_end_policy,
    ).load(verbose=False)
    schedule = player.schedule
    metadata = json.loads(schedule.metadata_json)
    metadata["simulation_lifecycle"] = {
        "time_step_ms": 10.0,
        "arrival_horizon_ms": schedule.end_ms,
        "drain_timeout_ms": drain_timeout_ms,
        "drain_generates_arrivals": False,
        "window_steps": int(np.ceil(schedule.end_ms / 10.0)),
    }
    if persist_metadata:
        metadata_root = os.path.join(os.path.dirname(__file__), "results")
        os.makedirs(metadata_root, exist_ok=True)
        metadata_path = non_overwriting_path(
            os.path.join(metadata_root, "workload_metadata.json"), new_experiment_id("workload")
        )
        with open(metadata_path, "w", encoding="utf-8") as metadata_file:
            json.dump(metadata, metadata_file, indent=2, sort_keys=True)
    return schedule


def make_env(seed: int = SEED, workload_schedule=None,
             drain_timeout_ms: float = DRAIN_TIMEOUT_MS) -> MECEnvironment:
    env = MECEnvironment(
        num_servers=NUM_SERVERS,
        arrival_rate=8.0,
        arrival_pattern="bursty",   # bursty = harder = more realistic
        episode_length=EPISODE_LEN,
        seed=seed,
        drain_timeout_ms=drain_timeout_ms,
        reward_weights={
            "latency_weight":      1.0,
            "queue_growth_weight": 0.5,
            "energy_weight":       0.1,
        }
    )
    if USE_TRACE:
        if workload_schedule is None:
            workload_schedule = build_workload_schedule(seed)
        from simulator.trace_player import ScheduleReplay
        env.set_task_schedule(ScheduleReplay(workload_schedule), drain_timeout_ms)
        print("  [TracePlayer] providerRPC_MCR schedule loaded.")
    return env


def run_agent(agent, env, num_episodes: int, phase3_output_root=None,
              phase3_experiment_id=None, phase3_load_target=None) -> MetricsTracker:
    tracker = MetricsTracker(agent.name)

    for ep in range(num_episodes):
        state = env.reset()
        agent.reset()
        collector = None
        laya_decision_rows = []
        if phase3_output_root is not None:
            trace_name = TRACE_LABEL
            if getattr(env, "_trace_replay", None) is not None:
                trace_name = json.loads(env._trace_replay.schedule.metadata_json).get(
                    "trace_label", trace_name
                )
            output_dir = episode_output_directory(
                phase3_output_root, phase3_experiment_id or new_experiment_id(),
                agent.name, trace_name, trace_load_label(env, phase3_load_target),
                env.seed, ep + 1,
            )
            run_metadata = build_run_metadata(
                env, agent.name, ep + 1, env.seed, phase3_load_target
            )
            run_metadata["policy_seed"] = getattr(agent, "seed", None)
            if isinstance(agent, LAYAAgent):
                run_metadata["laya"] = {
                    "model_id": agent.model_id,
                    "device": agent.device,
                    "backend": agent.backend,
                    "fallback_action": agent.fallback_action,
                    "choice_interface": "native typed choice via system_one",
                }
            collector = EpisodeMetricsCollector(
                output_dir, env, run_metadata,
            )
        total_reward = 0.0
        queue_overflows = 0

        steps_run = 0
        for step in range(env.max_episode_steps):
            steps_run += 1
            llm_owner = getattr(agent, "llm_agent", agent)
            llm_calls_before = getattr(llm_owner, "total_calls", 0)
            if state.get("task"):
                decision_started = time.perf_counter_ns()
                action = agent.decide(state)
                decision_latency_ms = (time.perf_counter_ns() - decision_started) / 1_000_000.0
                if isinstance(agent, LAYAAgent) and agent.last_decision is not None:
                    laya_decision_rows.append({
                        "task_id": state["task"].get("task_id"),
                        **agent.last_decision,
                        "decision_wall_latency_ms": decision_latency_ms,
                    })
            else:
                # Empty steps advance the simulator without consuming policy
                # state (notably RandomAgent RNG or RoundRobin position).
                action = 0
                decision_latency_ms = None
            next_state, reward, done, info = env.step(action)
            if collector is not None:
                llm_called = getattr(llm_owner, "total_calls", 0) > llm_calls_before
                llm_latency = (getattr(llm_owner, "last_call_latency_ms", None)
                               if llm_called and getattr(llm_owner, "last_call_kind", None)
                               in ("api", "api_error") else None)
                collector.record_step(info, decision_latency_ms, llm_latency)
            total_reward += reward

            # Count queue overflow events
            if any(s["queue_length"] >= s["max_queue_length"] - 1
                   for s in state.get("servers", [])):
                queue_overflows += 1

            state = next_state
            if done:
                break

        # Collect episode stats from environment
        ep_stats = env.get_episode_stats()
        if collector is not None:
            collector.finalize(ep_stats)
            if isinstance(agent, LAYAAgent):
                with (collector.output_dir / "laya_decisions.csv").open(
                        "w", newline="", encoding="utf-8") as output:
                    fields = ["task_id", "action", "selected_destination", "valid_laya_decision",
                              "model_choice_raw", "fallback_used", "fallback_reason", "inference_latency_ms",
                              "decision_wall_latency_ms", "probabilities", "confidence",
                              "answer_confidence", "criteria_order", "model_id", "device", "backend"]
                    writer = csv.DictWriter(output, fieldnames=fields)
                    writer.writeheader()
                    for decision_row in laya_decision_rows:
                        row = dict(decision_row)
                        row["probabilities"] = json.dumps(row.get("probabilities"), sort_keys=True)
                        row["criteria_order"] = json.dumps(row.get("criteria_order"))
                        writer.writerow(row)
                with (collector.output_dir / "laya_agent_summary.json").open(
                        "w", encoding="utf-8") as output:
                    json.dump(agent.episode_summary(), output, indent=2, sort_keys=True)
                metadata_path = collector.output_dir / "run_metadata.json"
                with metadata_path.open("r", encoding="utf-8") as source:
                    metadata = json.load(source)
                metadata["laya_episode"] = agent.episode_summary()
                with metadata_path.open("w", encoding="utf-8") as output:
                    json.dump(metadata, output, indent=2, sort_keys=True)
        server_stats = ep_stats["server_stats"]

        lifecycle = ep_stats["lifecycle"]
        tasks_completed = lifecycle["completed_tasks"]
        tasks_dropped = lifecycle["rejected_tasks"] + lifecycle["expired_tasks"]

        result = EpisodeResult(
            agent_name=agent.name,
            episode=ep,
            total_reward=total_reward,
            steps=steps_run,
            tasks_completed=tasks_completed,
            tasks_dropped=tasks_dropped,
            queue_overflows=queue_overflows,
            latencies_ms=[s["avg_latency_ms"] for s in server_stats if s["avg_latency_ms"] > 0],
        )
        tracker.add(result)

        if (ep + 1) % 5 == 0:
            print(f"    Episode {ep+1}/{num_episodes} — reward: {total_reward:.2f}, "
                  f"dropped: {tasks_dropped}, overflows: {queue_overflows}")

    return tracker


def main():
    parser = argparse.ArgumentParser(description="Run MEC baselines on a trace window.")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--trace-label", choices=("stable", "variable", "transition"),
                        default=TRACE_LABEL)
    parser.add_argument("--target-load", type=float, choices=(0.10, 0.40, 0.70, 0.85),
                        default=TARGET_LOAD_LEVEL)
    parser.add_argument("--kappa", type=float, default=None)
    parser.add_argument("--start-offset-ms", type=float, default=TRACE_START_OFFSET_MS)
    parser.add_argument("--end-offset-ms", type=float, default=TRACE_END_OFFSET_MS)
    parser.add_argument("--drain-timeout-ms", type=float, default=DRAIN_TIMEOUT_MS)
    parser.add_argument("--agents", nargs="+",
                        choices=("random", "round_robin", "greedy", "laya"),
                        default=("random", "round_robin", "greedy"),
                        help="Policies to run; default preserves the existing three baselines.")
    parser.add_argument("--laya-model", default=os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya"))
    parser.add_argument("--laya-device", default=os.getenv("LAYA_DEVICE", "cuda"))
    parser.add_argument("--laya-backend", default=os.getenv("LAYA_BACKEND", "eager"))
    parser.add_argument("--laya-fallback-action", type=int,
                        default=int(os.getenv("LAYA_FALLBACK_ACTION", "0")),
                        choices=range(5), metavar="0..4")
    args = parser.parse_args()
    print("\nFUTURELLM-MEC — Baseline Evaluation")
    print("=" * 50)

    if "laya" in args.agents:
        check_laya_dependency()

    schedule = build_workload_schedule(
        trace_label=args.trace_label,
        target_load_level=None if args.kappa is not None else args.target_load,
        kappa=args.kappa,
        trace_start_offset_ms=args.start_offset_ms,
        trace_end_offset_ms=args.end_offset_ms,
        drain_timeout_ms=args.drain_timeout_ms,
    ) if USE_TRACE else None
    print(f"Environment: {NUM_SERVERS} servers, {schedule.end_ms if schedule else EPISODE_LEN * 10:g} ms arrival window\n")

    agent_factories = {
        "random": lambda: RandomAgent(num_servers=NUM_SERVERS, seed=SEED),
        "round_robin": lambda: RoundRobinAgent(num_servers=NUM_SERVERS),
        "greedy": lambda: GreedyAgent(num_servers=NUM_SERVERS),
        "laya": lambda: LAYAAgent(
            num_servers=NUM_SERVERS, model_id=args.laya_model,
            device=args.laya_device, backend=args.laya_backend,
            fallback_action=args.laya_fallback_action,
        ),
    }
    agents = [agent_factories[name]() for name in args.agents]

    all_summaries = []
    phase3_experiment_id = new_experiment_id("baselines")
    for agent in agents:
        print(f"\nRunning {agent.name} for {NUM_EPISODES} episodes...")
        env = make_env(workload_schedule=schedule,
                       drain_timeout_ms=args.drain_timeout_ms)
        tracker = run_agent(
            agent, env, args.episodes,
            phase3_output_root=os.path.join(os.path.dirname(__file__), "results", "phase3"),
            phase3_experiment_id=phase3_experiment_id,
            phase3_load_target=(args.target_load if USE_TRACE and args.kappa is None else None),
        )
        tracker.print_summary()
        all_summaries.append(tracker.summary())

    # Print comparison table
    print("\n\n" + "=" * 70)
    print("  BASELINE COMPARISON TABLE")
    print("=" * 70)
    print(f"  {'Agent':<18} {'Reward':>8} {'Latency':>10} {'MissRate':>10} {'Overflow':>10}")
    print(f"  {'-'*18} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    for s in all_summaries:
        print(f"  {s['agent']:<18} "
              f"{s['mean_reward']:>8.3f} "
              f"{s['mean_latency_ms']:>9.2f}ms "
              f"{s['deadline_miss_rate']*100:>9.2f}% "
              f"{s['queue_overflow_rate']*100:>9.2f}%")
    print("=" * 70)
    print("\n  -> These are your research targets.")
    print("  -> Your LLM+GRPO must beat GreedyAgent on all three metrics.")
    print("  -> Save this table — it goes in your paper's results section.\n")

    # Save to CSV
    os.makedirs("experiments/results", exist_ok=True)
    out_path = str(non_overwriting_path(
        "experiments/results/baselines.csv", phase3_experiment_id
    ))
    if all_summaries:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_summaries[0].keys())
            writer.writeheader()
            writer.writerows(all_summaries)
        print(f"  Results saved to {out_path}")


if __name__ == "__main__":
    main()
