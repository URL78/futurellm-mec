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
import numpy as np
from simulator.environment import MECEnvironment
from simulator.trace_player import TracePlayer
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from agents.round_robin_agent import RoundRobinAgent
from evaluation.metrics import MetricsTracker, EpisodeResult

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
ARRIVAL_INTERPRETATION = "instance_independent"  # explicit assumption; not established by Alibaba docs
USE_TRACE    = True     # set False to use synthetic TaskGenerator instead
# ──────────────────────────────────────────────────────────────────

def build_workload_schedule(seed: int = SEED):
    if not USE_TRACE:
        return None
    player = TracePlayer(csv_path=DATA_DIR, interval_ms=10.0,
                         workload_seed=WORKLOAD_SEED,
                         simulation_seed=seed,
                         interpretation_mode=ARRIVAL_INTERPRETATION,
                         task_attribute_seed=TASK_ATTRIBUTE_SEED).load(verbose=False)
    schedule = player.schedule
    metadata_path = os.path.join(os.path.dirname(__file__), "results", "workload_metadata.json")
    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as metadata_file:
        metadata_file.write(schedule.metadata_json)
    return schedule


def make_env(seed: int = SEED, workload_schedule=None) -> MECEnvironment:
    env = MECEnvironment(
        num_servers=NUM_SERVERS,
        arrival_rate=8.0,
        arrival_pattern="bursty",   # bursty = harder = more realistic
        episode_length=EPISODE_LEN,
        seed=seed,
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
        env.set_task_schedule(ScheduleReplay(workload_schedule))
        print("  [TracePlayer] providerRPC_MCR schedule loaded.")
    return env


def run_agent(agent, env, num_episodes: int) -> MetricsTracker:
    tracker = MetricsTracker(agent.name)

    for ep in range(num_episodes):
        state = env.reset()
        agent.reset()
        total_reward = 0.0
        queue_overflows = 0

        for step in range(EPISODE_LEN):
            action = agent.decide(state)
            next_state, reward, done, info = env.step(action)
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
        server_stats = ep_stats["server_stats"]

        tasks_completed = sum(s["tasks_completed"] for s in server_stats)
        tasks_dropped   = sum(s["tasks_dropped"]   for s in server_stats)

        result = EpisodeResult(
            agent_name=agent.name,
            episode=ep,
            total_reward=total_reward,
            steps=EPISODE_LEN,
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
    print("\nFUTURELLM-MEC — Baseline Evaluation")
    print("=" * 50)

    schedule = build_workload_schedule() if USE_TRACE else None
    print(f"Environment: {NUM_SERVERS} servers, {EPISODE_LEN} steps/episode\n")

    agents = [
        RandomAgent(num_servers=NUM_SERVERS, seed=SEED),
        RoundRobinAgent(num_servers=NUM_SERVERS),
        GreedyAgent(num_servers=NUM_SERVERS),
    ]

    all_summaries = []
    for agent in agents:
        print(f"\nRunning {agent.name} for {NUM_EPISODES} episodes...")
        env = make_env(workload_schedule=schedule)
        tracker = run_agent(agent, env, NUM_EPISODES)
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
    out_path = "experiments/results/baselines.csv"
    if all_summaries:
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_summaries[0].keys())
            writer.writeheader()
            writer.writerows(all_summaries)
        print(f"  Results saved to {out_path}")


if __name__ == "__main__":
    main()
