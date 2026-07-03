"""
agents/greedy_agent.py
=======================
GreedyAgent — always picks the server with the shortest queue
(or lowest estimated wait time).

What it does:
  Looks at the current queue length of every server and picks
  the one with the fewest tasks waiting. If all servers are
  worse than local processing, it keeps the task local.

Why this matters for the project:
  This IS the current state of production schedulers.
  Kubernetes default scheduler, NGINX least-connections,
  AWS ELB — they all do a version of this.

  The critical weakness: it's MYOPIC.
  It only sees the queue RIGHT NOW.
  It cannot predict that a burst of 20 tasks is arriving
  in the next 500ms, which will overflow that "shortest queue."

  Your LLM, trained with GRPO's queue_growth penalty (ΔQ),
  will learn to avoid sending tasks to servers that are ABOUT
  to get overloaded — even if they look free right now.
  That's the core research contribution over greedy.

Expected behaviour:
  - Steady traffic: GOOD (near-optimal load balancing)
  - Burst traffic: POOR (floods one server, misses deadlines)
  - Topology change: must be reconfigured manually
"""

from __future__ import annotations
from typing import Dict, Any
from agents.base_agent import BaseAgent


class GreedyAgent(BaseAgent):
    """
    Greedy shortest-queue agent.

    Decision logic:
      1. Find the server with lowest estimated_wait_ms
      2. Compare that wait against local processing time
      3. Pick whichever is faster
    """

    def __init__(self, num_servers: int, include_local: bool = True):
        super().__init__(num_servers, name="GreedyAgent")
        self.include_local = include_local

    def decide(self, state: Dict[str, Any]) -> int:
        """
        Pick the action with the lowest estimated wait time.

        Uses state["servers"] (list of server state dicts) and
        state["device"] for local processing estimate.
        """
        servers = state.get("servers", [])
        device  = state.get("device", {})
        task    = state.get("task", {})

        if not servers:
            return 0  # fallback to local if no server info

        # ── Find best edge server ──────────────────────────────
        best_server_id   = None
        best_server_wait = float("inf")

        for s in servers:
            # Skip servers with full queues
            if s["queue_length"] >= s["max_queue_length"]:
                continue

            wait = s["estimated_wait_ms"]
            if wait < best_server_wait:
                best_server_wait = wait
                best_server_id   = s["server_id"]

        # ── Compare against local processing ───────────────────
        if self.include_local:
            local_wait = device.get("local_wait_ms", float("inf"))
            # Only go local if device has CPU available
            if device.get("local_cpu_available", 0) > 0.3:
                if local_wait < best_server_wait:
                    return 0  # keep local

        # ── Return best server (or local if all servers full) ──
        if best_server_id is None:
            return 0  # all servers full — keep local as last resort
        return best_server_id
