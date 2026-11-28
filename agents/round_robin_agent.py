"""
agents/round_robin_agent.py
============================
RoundRobinAgent — cycles through servers in fixed order.

What it does:
  Assigns tasks to Server 1, then 2, then 3, then 4, then back
  to 1 — regardless of queue lengths or task properties.

Why we need it:
  Round robin is the default for many real load balancers
  (HAProxy, AWS Classic ELB in round-robin mode).
  It achieves even distribution across servers but ignores
  server capacity differences and task deadlines entirely.

Expected behaviour:
  - Uniform server specs: DECENT (distributes evenly)
  - Mixed server specs: POOR (treats slow and fast equally)
  - Safety-critical tasks: POOR (no priority awareness)
"""

from __future__ import annotations
from typing import Dict, Any
from agents.base_agent import BaseAgent


class RoundRobinAgent(BaseAgent):

    def __init__(self, num_servers: int):
        super().__init__(num_servers, name="RoundRobinAgent")
        self._counter = 0

    def decide(self, state: Dict[str, Any]) -> int:
        """Cycle through servers 1..N ignoring all state."""
        self._counter += 1
        return ((self._counter - 1) % self.num_servers) + 1

    def reset(self):
        self._counter = 0
