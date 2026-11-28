"""One-task real-checkpoint integration smoke test; intended for CUDA T4 runtime."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.laya_agent import LAYAAgent, check_laya_dependency
from simulator.edge_server import Task
from simulator.environment import MECEnvironment


class OneTaskGenerator:
    """Deterministic test fixture; it does not alter production task generation."""
    def __init__(self):
        self.emitted = False

    def reset(self):
        self.emitted = False

    def generate_batch(self, current_time_ms, dt_ms):
        if self.emitted:
            return []
        self.emitted = True
        return [Task(
            task_id=1, size_kb=100.0, cpu_demand_cycles=0.01,
            deadline_ms=10_000.0, task_type="smoke_test", priority=1,
            arrival_time=float(current_time_ms),
        )]


def main():
    parser = argparse.ArgumentParser(description="Run one real LAYA decision against one controlled MEC task.")
    parser.add_argument("--model", default=os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya"))
    parser.add_argument("--device", default=os.getenv("LAYA_DEVICE", "cuda"))
    parser.add_argument("--backend", default=os.getenv("LAYA_BACKEND", "eager"))
    parser.add_argument("--fallback-action", type=int, default=0, choices=range(5))
    args = parser.parse_args()
    check_laya_dependency()

    env = MECEnvironment(num_servers=4, arrival_rate=0.0, episode_length=3, seed=42)
    generator = OneTaskGenerator()
    env.task_generator = generator
    env.device.task_generator = generator
    state = env.reset()
    state, _, _, _ = env.step(0)  # advance one tick to admit the deterministic fixture
    if not state.get("task"):
        raise RuntimeError("Smoke fixture did not produce an actionable task")

    agent = LAYAAgent(
        model_id=args.model, device=args.device, backend=args.backend,
        fallback_action=args.fallback_action,
    )
    action = agent.decide(state)
    next_state, _, _, info = env.step(action)
    print({
        "task_id": state["task"]["task_id"],
        "action": action,
        "destination": agent.last_decision["selected_destination"],
        "accepted": info["accepted"],
        "valid_laya_decision": agent.last_decision["valid_laya_decision"],
        "fallback_used": agent.last_decision["fallback_used"],
        "inference_latency_ms": agent.last_decision["inference_latency_ms"],
        "model_load_latency_ms": agent.model_load_latency_ms,
        "next_state_has_task": bool(next_state.get("task")),
    })
    if not agent.last_decision["valid_laya_decision"]:
        raise RuntimeError("LAYA did not return a valid named choice; inspect fallback details above")
    if not info["accepted"]:
        raise RuntimeError("Simulator rejected the selected destination in the smoke fixture")


if __name__ == "__main__":
    main()
