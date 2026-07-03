"""
evaluation/metrics.py
======================
MetricsTracker — records and summarises episode performance.

What it tracks:
  - Average task latency (ms)           → primary metric
  - Deadline miss rate (%)              → % tasks that exceeded deadline
  - Queue overflow rate (%)             → % timesteps where a queue was full
  - Mean reward per episode             → training signal quality

Why these metrics:
  These are the exact metrics from your paper's gap analysis.
  Gap 1 (myopic) → shown by high deadline miss rate under bursts
  Gap 4 (no semantics) → shown by safety_critical miss rate specifically
  Your LLM must improve ALL of these over greedy.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict
import numpy as np


@dataclass
class EpisodeResult:
    agent_name: str
    episode: int
    total_reward: float
    steps: int
    tasks_completed: int
    tasks_dropped: int          # deadline missed
    queue_overflows: int        # timesteps where any queue was full
    latencies_ms: List[float] = field(default_factory=list)
    missed_by_type: Dict[str, int] = field(default_factory=dict)

    @property
    def deadline_miss_rate(self) -> float:
        total = self.tasks_completed + self.tasks_dropped
        if total == 0:
            return 0.0
        return self.tasks_dropped / total

    @property
    def avg_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return float(np.mean(self.latencies_ms))

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return float(np.percentile(self.latencies_ms, 95))


class MetricsTracker:
    """Collects results across multiple episodes for one agent."""

    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.results: List[EpisodeResult] = []

    def add(self, result: EpisodeResult):
        self.results.append(result)

    def summary(self) -> dict:
        if not self.results:
            return {}
        return {
            "agent": self.agent_name,
            "episodes": len(self.results),
            "mean_reward":          round(np.mean([r.total_reward for r in self.results]), 3),
            "mean_latency_ms":      round(np.mean([r.avg_latency_ms for r in self.results]), 2),
            "p95_latency_ms":       round(np.mean([r.p95_latency_ms for r in self.results]), 2),
            "deadline_miss_rate":   round(np.mean([r.deadline_miss_rate for r in self.results]), 4),
            "queue_overflow_rate":  round(np.mean([r.queue_overflows / max(r.steps,1) for r in self.results]), 4),
            "tasks_completed_avg":  round(np.mean([r.tasks_completed for r in self.results]), 1),
        }

    def print_summary(self):
        s = self.summary()
        print(f"\n{'='*50}")
        print(f"  Agent: {s['agent']}")
        print(f"{'='*50}")
        print(f"  Mean reward:          {s['mean_reward']:>10.3f}")
        print(f"  Mean latency:         {s['mean_latency_ms']:>10.2f} ms")
        print(f"  P95 latency:          {s['p95_latency_ms']:>10.2f} ms")
        print(f"  Deadline miss rate:   {s['deadline_miss_rate']*100:>10.2f} %")
        print(f"  Queue overflow rate:  {s['queue_overflow_rate']*100:>10.2f} %")
        print(f"  Tasks completed/ep:   {s['tasks_completed_avg']:>10.1f}")
