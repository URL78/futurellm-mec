"""
prompts/prompt_builder.py
==========================
PromptBuilder — converts MEC state dict into structured English
that the LLM can reason over.

Why this exists:
  LLMs cannot meaningfully process raw number arrays like
  [0.42, 0.81, 0.12, 0.63]. They need language. This class
  translates every numeric feature into plain English sentences
  that trigger the LLM's pre-trained reasoning ability.

Why the prompt is structured this way:
  1. State section first — gives context before the question
  2. Task section — the specific decision that needs to be made
  3. Step-by-step instruction — forces chain-of-thought reasoning
     (proven to improve LLM decision quality significantly)
  4. JSON output format — makes parsing reliable and unambiguous

The prompt is a hyperparameter. Small wording changes affect
decision quality. Every change should be logged in your research
diary with the resulting miss rate.
"""

from __future__ import annotations
from typing import Dict, Any, List


# Urgency labels mapped from deadline ranges
# These give the LLM semantic context it cannot derive from numbers alone
def _deadline_label(deadline_ms: float) -> str:
    if deadline_ms < 50:
        return "CRITICAL (< 50ms)"
    elif deadline_ms < 100:
        return "TIGHT (50-100ms)"
    elif deadline_ms < 150:
        return "MODERATE (100-150ms)"
    else:
        return "RELAXED (> 150ms)"


def _queue_label(queue_len: int, max_queue: int) -> str:
    ratio = queue_len / max_queue if max_queue > 0 else 0
    if ratio >= 0.8:
        return "OVERLOADED"
    elif ratio >= 0.5:
        return "BUSY"
    elif ratio >= 0.2:
        return "MODERATE"
    else:
        return "FREE"


def _wait_vs_deadline(wait_ms: float, deadline_ms: float) -> str:
    if wait_ms >= deadline_ms:
        return "WILL MISS DEADLINE"
    elif wait_ms >= deadline_ms * 0.7:
        return "RISKY"
    elif wait_ms >= deadline_ms * 0.4:
        return "FEASIBLE"
    else:
        return "COMFORTABLE"


class PromptBuilder:
    """
    Converts MEC environment state into LLM-readable prompt.

    Usage:
        builder = PromptBuilder()
        prompt = builder.build(state)
        # → string ready to send to LLM
    """

    def __init__(self, include_reasoning_steps: bool = True):
        """
        include_reasoning_steps: if True, prompt asks LLM to reason
        step by step before deciding. Improves accuracy but uses more
        tokens (slower). Set False for latency-critical fallback mode.
        """
        self.include_reasoning_steps = include_reasoning_steps

    def build(self, state: Dict[str, Any]) -> str:
        """
        Build the complete prompt string from a MEC state dict.

        Args:
            state: dict from MECEnvironment._build_state()
                   keys: servers, device, channel, task, step

        Returns:
            str: formatted prompt ready for LLM
        """
        servers  = state.get("servers", [])
        device   = state.get("device", {})
        channel  = state.get("channel", {})
        task     = state.get("task", {})
        step     = state.get("step", 0)

        lines = []

        # ── Header ───────────────────────────────────────────────
        lines.append("You are an intelligent MEC (Mobile Edge Computing) scheduler.")
        lines.append(f"Simulation timestep: {step}")
        lines.append("")

        # ── Server states ─────────────────────────────────────────
        lines.append("=== EDGE SERVER STATUS ===")
        for s in servers:
            wait    = s.get("estimated_wait_ms", 0)
            deadline = task.get("deadline_ms", 100) if task else 100
            q_label = _queue_label(s["queue_length"], s["max_queue_length"])
            w_label = _wait_vs_deadline(wait, deadline)

            lines.append(
                f"Server {s['server_id']}: "
                f"queue={s['queue_length']}/{s['max_queue_length']} [{q_label}], "
                f"wait={wait:.0f}ms [{w_label}], "
                f"CPU={s['cpu_speed_ghz']}GHz, "
                f"utilisation={s['utilisation']*100:.0f}%"
            )

        # ── Local device ──────────────────────────────────────────
        lines.append("")
        lines.append("=== LOCAL DEVICE ===")
        lines.append(
            f"Local device: "
            f"CPU available={device.get('local_cpu_available', 0)*100:.0f}%, "
            f"battery={device.get('battery_level', 1)*100:.0f}%, "
            f"local_wait={device.get('local_wait_ms', 0):.0f}ms"
        )

        # ── Channel ───────────────────────────────────────────────
        lines.append(
            f"Channel quality: {channel.get('channel_quality', 1)*100:.0f}% "
            f"({channel.get('effective_bandwidth_mbps', 100):.0f} Mbps effective)"
        )

        # ── Incoming task ─────────────────────────────────────────
        if task:
            lines.append("")
            lines.append("=== INCOMING TASK ===")
            lines.append(f"Type: {task.get('task_type', 'unknown')} "
                        f"(priority {task.get('priority', 1)}/5)")
            lines.append(f"Size: {task.get('size_kb', 0):.0f} KB")
            lines.append(
                f"Deadline: {task.get('deadline_ms', 100):.0f}ms "
                f"[{_deadline_label(task.get('deadline_ms', 100))}]"
            )
            lines.append(f"CPU demand: {task.get('cpu_demand_cycles', 0):.2f}B cycles")
        else:
            lines.append("")
            lines.append("=== INCOMING TASK ===")
            lines.append("No task pending.")

        # ── Decision instructions ─────────────────────────────────
        num_servers = len(servers)
        action_options = "0 (process locally)" + "".join(
            f", {s['server_id']} (Server {s['server_id']})" for s in servers
        )

        lines.append("")
        lines.append("=== YOUR DECISION ===")

        if self.include_reasoning_steps:
            lines.append("Think step by step:")
            lines.append("Step 1: Identify any servers at risk of missing the deadline "
                        "(wait_ms close to or exceeding deadline_ms).")
            lines.append("Step 2: Consider the task priority — safety_critical tasks "
                        "must be routed to the fastest available server.")
            lines.append("Step 3: Avoid servers marked OVERLOADED or WILL MISS DEADLINE.")
            lines.append("Step 4: Choose the action that minimises latency while "
                        "keeping queues balanced for future tasks.")
            lines.append("")

        lines.append(f"Available actions: {action_options}")
        lines.append("")
        lines.append('Output ONLY a JSON object on the last line, nothing after it:')
        lines.append('{"server": <action_number>, "reason": "<one sentence>"}')

        return "\n".join(lines)

    def build_fast(self, state: Dict[str, Any]) -> str:
        """
        Minimal prompt for latency-critical situations.
        Skips reasoning steps, reduces tokens by ~60%.
        Used when LLM inference must be as fast as possible.
        """
        original = self.include_reasoning_steps
        self.include_reasoning_steps = False
        prompt = self.build(state)
        self.include_reasoning_steps = original
        return prompt

    def token_estimate(self, state: Dict[str, Any]) -> int:
        """Rough token count estimate (1 token ≈ 4 chars)."""
        return len(self.build(state)) // 4
