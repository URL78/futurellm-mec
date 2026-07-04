"""
agents/base_agent.py
=====================
Abstract base class for all agents.

Why a base class?
  All agents share the same interface: decide(state) → action.
  This lets the evaluation loop work with ANY agent without
  changing a single line of evaluation code.
  Swap random for greedy for LLM by changing one line.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseAgent(ABC):
    """
    Every agent in this project inherits from this.
    Must implement: decide(state) → int
    """

    def __init__(self, num_servers: int, name: str = "BaseAgent"):
        self.num_servers = num_servers
        self.name = name
        # action 0 = local, 1..num_servers = edge servers
        self.action_space = list(range(num_servers + 1))

    @abstractmethod
    def decide(self, state: Dict[str, Any]) -> int:
        """
        Given the current MEC state, return an action.

        Args:
            state: dict with keys "numeric", "task", "servers",
                   "device", "channel" — from MECEnvironment._build_state()

        Returns:
            int: 0 = keep local, 1..num_servers = assign to that server
        """
        pass

    def reset(self):
        """Called at the start of each episode. Override if needed."""
        pass

    def __repr__(self) -> str:
        return f"{self.name}(servers={self.num_servers})"
