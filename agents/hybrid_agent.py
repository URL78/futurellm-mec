"""
agents/hybrid_agent.py
========================
HybridAgent — combines LLM (semantic reasoning) with Policy Network
(precise arithmetic + fast fallback). This is your project's actual
research contribution architecture — addresses Gap 3 and Innovation 2
simultaneously.

How the hybrid decision works:
  1. Start both LLM call AND policy network prediction
  2. Policy network finishes almost instantly (<1ms) — kept as fallback
  3. If LLM finishes within the deadline buffer → use LLM's decision
  4. If LLM is too slow OR fails to parse → use policy network's decision
  5. Every decision is logged with which path was taken

Why hybrid beats either alone:
  - Pure LLM: smart about task semantics (safety_critical priority)
            but slow and occasionally imprecise with close numbers
  - Pure NN:  fast and precise but has no semantic understanding
            (treats all task types identically unless explicitly trained)
  - Hybrid:   LLM reasoning when time allows, NN precision/speed always available

This directly demonstrates Gap 3 fix: no critic model needed,
just a lightweight 2M-parameter network alongside the LLM.
"""

from __future__ import annotations
import time
from typing import Dict, Any, Optional
from dataclasses import dataclass

from agents.base_agent import BaseAgent
from agents.llm_agent import LLMAgent
from agents.policy_network import PolicyNetworkAgent


@dataclass
class HybridDecisionLog:
    """One decision record — used for analysis and your paper's plots."""
    action: int
    source: str          # "llm" or "policy_network"
    llm_latency_ms: float
    deadline_ms: float
    used_fallback: bool


class HybridAgent(BaseAgent):
    """
    Combines LLMAgent and PolicyNetworkAgent.

    Usage:
        agent = HybridAgent(num_servers=4, groq_model="llama-3.1-8b-instant")
        action = agent.decide(state)
        agent.print_decision_stats()   # see LLM vs NN usage breakdown
    """

    def __init__(
        self,
        num_servers: int = 4,
        groq_model: str = "llama-3.1-8b-instant",
        deadline_safety_margin: float = 0.7,  # use LLM only if it has 70%+ of deadline time left
        policy_checkpoint: Optional[str] = None,
        min_call_interval_s: float = 5.0,     # forwarded throttle (respects Groq free-tier limits)
        cache_path: Optional[str] = None,     # forwarded decision cache
        verbose: bool = False,
    ):
        super().__init__(num_servers, name="HybridAgent")

        self.deadline_safety_margin = deadline_safety_margin
        self.verbose = verbose

        self.llm_agent = LLMAgent(
            num_servers=num_servers,
            model=groq_model,
            min_call_interval_s=min_call_interval_s,
            cache_path=cache_path,
            verbose=False,
        )
        self.policy_agent = PolicyNetworkAgent(
            num_servers=num_servers,
            checkpoint_path=policy_checkpoint,
        )

        self.decision_log: list[HybridDecisionLog] = []

    def decide(self, state: Dict[str, Any]) -> int:
        """
        Hybrid decision logic:
          - Always compute policy network action first (instant, free)
          - Call LLM with timing
          - If LLM responds within safety margin of deadline → use LLM
          - Otherwise → use policy network action (already computed)
        """
        task = state.get("task", {})
        deadline_ms = task.get("deadline_ms", 200.0) if task else 200.0

        # Step 1: instant policy network prediction (always available)
        policy_action = self.policy_agent.decide(state)

        # Step 2: call LLM, timed
        prompt = self.llm_agent.prompt_builder.build(state)
        llm_result = self.llm_agent._call_llm(prompt, deadline_ms)

        # Step 3: decide which to use
        time_budget = deadline_ms * self.deadline_safety_margin
        used_fallback = llm_result.latency_ms > time_budget or llm_result.confidence < 0.4

        if used_fallback:
            final_action = policy_action
            source = "policy_network"
        else:
            final_action = llm_result.action
            source = "llm"

        self.decision_log.append(HybridDecisionLog(
            action=final_action,
            source=source,
            llm_latency_ms=llm_result.latency_ms,
            deadline_ms=deadline_ms,
            used_fallback=used_fallback,
        ))

        if self.verbose:
            print(f"[Hybrid] source={source}, action={final_action}, "
                  f"llm_latency={llm_result.latency_ms:.0f}ms, "
                  f"deadline={deadline_ms:.0f}ms")

        return final_action

    def reset(self):
        self.llm_agent.reset()
        # Don't clear decision_log — accumulate across episodes for stats

    def get_decision_stats(self) -> dict:
        """
        Breakdown of LLM vs policy network usage.
        This data is critical for your paper — shows how often
        the system relies on the fast fallback vs full LLM reasoning.
        """
        if not self.decision_log:
            return {}

        total = len(self.decision_log)
        llm_used = sum(1 for d in self.decision_log if d.source == "llm")
        fallback_used = total - llm_used

        return {
            "total_decisions":     total,
            "llm_decisions":       llm_used,
            "fallback_decisions":  fallback_used,
            "llm_usage_rate":      round(llm_used / total, 3),
            "fallback_usage_rate": round(fallback_used / total, 3),
        }

    def print_decision_stats(self):
        s = self.get_decision_stats()
        print(f"\n[HybridAgent] Decision Source Breakdown")
        print(f"  Total decisions:    {s.get('total_decisions', 0)}")
        print(f"  LLM used:           {s.get('llm_decisions', 0)} "
              f"({s.get('llm_usage_rate', 0)*100:.1f}%)")
        print(f"  Policy NN fallback: {s.get('fallback_decisions', 0)} "
              f"({s.get('fallback_usage_rate', 0)*100:.1f}%)")
        self.llm_agent.print_latency_stats()
