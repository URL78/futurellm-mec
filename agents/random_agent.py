"""
agents/random_agent.py
=======================
RandomAgent — picks a server uniformly at random.

What it does:
  Ignores ALL state information. Every timestep it rolls a dice
  and picks action 0 (local) or 1..N (any server) with equal probability.

Why we need it:
  1. Sets the absolute performance floor — everything must beat this.
  2. Validates the reward function: random should reliably score worst.
  3. Gives the evaluation loop something to compare on Day 1,
     before any other agent is built.

Expected behaviour:
  - Average latency: HIGH (often picks overloaded servers)
  - Queue overflow: FREQUENT (no load balancing)
  - Deadline miss rate: HIGH
"""

from __future__ import annotations
import random
from typing import Dict, Any
from agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):

    def __init__(self, num_servers: int, seed: int = 42):
        super().__init__(num_servers, name="RandomAgent")
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

    def decide(self, state: Dict[str, Any]) -> int:
        """Ignore state entirely. Pick any action at random."""
        return self._rng.randint(0, self.num_servers)
