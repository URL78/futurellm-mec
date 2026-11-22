"""
experiments/run_llm.py
=======================
Evaluates the LLM and Hybrid agents and compares them to the baselines.

This is the moment of truth for the whole project: does LLM reasoning
(and the LLM+PolicyNetwork hybrid) actually beat Greedy on deadline
miss rate, latency, and queue overflow?

Design decisions (why it's written this way):
  1. Uses run_baselines.make_env VERBATIM.
     The comparison is only valid if the LLM/Hybrid see the EXACT same
     environment (servers, arrival pattern, trace, seeds, episode length)
     as Random/RoundRobin/Greedy. Reusing make_env guarantees that.

  2. Skips the LLM call on "no-task" steps.
     Many timesteps have no pending task; the env ignores the action on
     those steps (returns reward 0, note="no_task"). Calling the LLM there
     would burn Groq API quota for nothing and change nothing in the
     metrics — so we pass action 0 without calling the agent. Env dynamics
     and results are identical; we just don't pay for wasted calls.

  3. Metrics are collected IDENTICALLY to run_baselines.run_agent
     (same EpisodeResult fields, same server-stats source) so the numbers
     are directly comparable, row for row.

  4. Small default budget (few episodes).
     Every real task = one Groq API call (~0.3-2s). Keep NUM_EPISODES low
     while iterating; raise it for final paper numbers. Set via CLI:
         python experiments/run_llm.py --episodes 5 --agents llm,hybrid

Run from project root (needs GROQ_API_KEY in .env):
    python experiments/run_llm.py                 # default: 3 episodes, both agents
    python experiments/run_llm.py --episodes 5
    python experiments/run_llm.py --agents hybrid
"""

import sys, os, csv, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Reuse the baseline's environment builder so the comparison is apples-to-apples.
from experiments.run_baselines import make_env, build_workload_schedule, NUM_SERVERS, SEED, USE_TRACE, EPISODE_LEN
from agents.llm_agent import LLMAgent
from agents.hybrid_agent import HybridAgent
from evaluation.metrics import MetricsTracker, EpisodeResult

RESULTS_DIR      = os.path.join(os.path.dirname(__file__), "results")
BASELINES_CSV    = os.path.join(RESULTS_DIR, "baselines.csv")
LLM_CSV          = os.path.join(RESULTS_DIR, "llm_results.csv")
COMPARISON_CSV   = os.path.join(RESULTS_DIR, "comparison.csv")
POLICY_CKPT      = os.path.join(RESULTS_DIR, "policy_net.pt")
LLM_CACHE        = os.path.join(RESULTS_DIR, "llm_cache.json")


def run_agent(agent, env, num_episodes: int) -> MetricsTracker:
    """
    Same metric collection as run_baselines.run_agent, with one change:
    on steps with no pending task we skip agent.decide() (and thus the
    LLM API call), because the env ignores the action anyway.
    """
    tracker = MetricsTracker(agent.name)

    for ep in range(num_episodes):
        state = env.reset()
        agent.reset()
        total_reward = 0.0
        queue_overflows = 0

        for _ in range(env.episode_length):
            if state.get("task"):
                action = agent.decide(state)        # real decision (may hit the LLM)
            else:
                action = 0                          # ignored by env; no API call

            next_state, reward, done, info = env.step(action)
            total_reward += reward

            # Count queue overflow events (identical to baseline runner)
            if any(s["queue_length"] >= s["max_queue_length"] - 1
                   for s in state.get("servers", [])):
                queue_overflows += 1

            state = next_state
            if done:
                break

        ep_stats = env.get_episode_stats()
        server_stats = ep_stats["server_stats"]
        tasks_completed = sum(s["tasks_completed"] for s in server_stats)
        tasks_dropped   = sum(s["tasks_dropped"]   for s in server_stats)

        tracker.add(EpisodeResult(
            agent_name=agent.name,
            episode=ep,
            total_reward=total_reward,
            steps=env.episode_length,
            tasks_completed=tasks_completed,
            tasks_dropped=tasks_dropped,
            queue_overflows=queue_overflows,
            latencies_ms=[s["avg_latency_ms"] for s in server_stats if s["avg_latency_ms"] > 0],
        ))

        print(f"    Episode {ep+1}/{num_episodes} - reward: {total_reward:.2f}, "
              f"dropped: {tasks_dropped}, overflows: {queue_overflows}")

    return tracker


def load_baseline_rows() -> list:
    """Read existing baseline summaries so we can print one merged table."""
    if not os.path.exists(BASELINES_CSV):
        return []
    with open(BASELINES_CSV, newline="") as f:
        return list(csv.DictReader(f))


def print_comparison(rows: list):
    print("\n\n" + "=" * 74)
    print("  LLM vs BASELINE COMPARISON TABLE")
    print("=" * 74)
    print(f"  {'Agent':<20} {'Reward':>8} {'Latency':>10} {'MissRate':>10} {'Overflow':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    for s in rows:
        print(f"  {s['agent']:<20} "
              f"{float(s['mean_reward']):>8.3f} "
              f"{float(s['mean_latency_ms']):>9.2f}ms "
              f"{float(s['deadline_miss_rate'])*100:>9.2f}% "
              f"{float(s['queue_overflow_rate'])*100:>9.2f}%")
    print("=" * 74)
    print("  -> Goal: LLM/Hybrid beat GreedyAgent on MissRate (and ideally Latency).\n")


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM and Hybrid agents.")
    parser.add_argument("--episodes", type=int, default=3,
                        help="episodes per agent (keep low: each real task = 1 API call)")
    parser.add_argument("--agents", type=str, default="llm,hybrid",
                        help="comma-separated: llm,hybrid")
    parser.add_argument("--model", type=str, default="llama-3.1-8b-instant",
                        help="Groq model id")
    parser.add_argument("--throttle", type=float, default=5.0,
                        help="min seconds between API calls (respects Groq free-tier TPM/RPM)")
    parser.add_argument("--no-cache", action="store_true",
                        help="disable the persistent decision cache")
    args = parser.parse_args()

    cache_path = None if args.no_cache else LLM_CACHE

    print("\nFUTURELLM-MEC - LLM / Hybrid Evaluation")
    print("=" * 50)

    if not os.path.exists(POLICY_CKPT):
        print(f"\n[!] No policy checkpoint at {POLICY_CKPT}")
        print("    Run:  python experiments/train_policy.py   (needed for HybridAgent)\n")

    workload_schedule = build_workload_schedule(SEED) if USE_TRACE else None
    print(f"Environment: {NUM_SERVERS} servers, {EPISODE_LEN} steps/episode")
    print(f"Model: {args.model} | episodes/agent: {args.episodes}\n")

    wanted = [a.strip().lower() for a in args.agents.split(",") if a.strip()]
    summaries = []

    if "llm" in wanted:
        print("\nRunning LLMAgent (zero-shot)...")
        env = make_env(seed=SEED, workload_schedule=workload_schedule)
        llm = LLMAgent(num_servers=NUM_SERVERS, model=args.model,
                       min_call_interval_s=args.throttle, cache_path=cache_path)
        tracker = run_agent(llm, env, args.episodes)
        llm.flush_cache()                  # persist any new decisions
        tracker.print_summary()
        llm.print_latency_stats()          # Innovation 2 data
        summaries.append(tracker.summary())

    if "hybrid" in wanted:
        print("\nRunning HybridAgent (LLM + PolicyNetwork)...")
        env = make_env(seed=SEED, workload_schedule=workload_schedule)
        hybrid = HybridAgent(
            num_servers=NUM_SERVERS,
            groq_model=args.model,
            policy_checkpoint=POLICY_CKPT if os.path.exists(POLICY_CKPT) else None,
            min_call_interval_s=args.throttle,
            cache_path=cache_path,
        )
        tracker = run_agent(hybrid, env, args.episodes)
        hybrid.llm_agent.flush_cache()     # persist any new decisions
        tracker.print_summary()
        hybrid.print_decision_stats()      # LLM-vs-fallback breakdown
        summaries.append(tracker.summary())

    if not summaries:
        print("No agents selected. Use --agents llm,hybrid")
        return

    # ── Persist LLM/Hybrid rows and a merged comparison file ──────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(LLM_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)
    print(f"\n  LLM/Hybrid results saved to {LLM_CSV}")

    # Merge with baselines for the paper's single comparison table/file.
    merged = load_baseline_rows() + summaries
    if merged:
        with open(COMPARISON_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=merged[0].keys())
            writer.writeheader()
            writer.writerows(merged)
        print(f"  Merged comparison saved to {COMPARISON_CSV}")
        print_comparison(merged)


if __name__ == "__main__":
    main()
