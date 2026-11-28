"""
simulator/task_generator.py
============================
TaskGenerator — produces a stream of Tasks with realistic distributions.

Why this matters for the project:
  - Tasks must vary in size, deadline, type, and CPU demand
  - The distribution of task types should be controllable (for testing)
  - Arrival rate can be steady-state or bursty (to test Gap 1: future awareness)
  - Seeds must be set for reproducibility

Task type distribution (from config):
  background_sync   → small, low priority, loose deadline
  video_processing  → medium, medium priority
  ar_rendering      → medium-large, high priority, tight deadline
  safety_critical   → variable size, HIGHEST priority, very tight deadline
"""

from __future__ import annotations
import random
import math
from dataclasses import dataclass
from typing import List, Optional, Dict
from simulator.edge_server import Task


# ── Task type definitions ──────────────────────────────────────────
TASK_TYPES: Dict[str, dict] = {
    "background_sync": {
        "priority": 1,
        "cpu_demand_factor": 0.5,    # multiplied by base demand
        "size_range_kb": (50, 300),
        "deadline_range_ms": (100, 200),
        "description": "Low-priority background data sync",
    },
    "video_processing": {
        "priority": 2,
        "cpu_demand_factor": 1.5,
        "size_range_kb": (500, 1500),
        "deadline_range_ms": (80, 150),
        "description": "Real-time video frame analysis",
    },
    "ar_rendering": {
        "priority": 3,
        "cpu_demand_factor": 2.0,
        "size_range_kb": (200, 800),
        "deadline_range_ms": (50, 100),
        "description": "Augmented reality scene rendering",
    },
    "safety_critical": {
        "priority": 5,
        "cpu_demand_factor": 1.0,
        "size_range_kb": (100, 500),
        "deadline_range_ms": (20, 60),
        "description": "Safety-critical alert (autonomous vehicle, etc.)",
    },
}

# Default type distribution (probabilities must sum to 1.0)
DEFAULT_TYPE_DIST = {
    "background_sync":  0.40,
    "video_processing": 0.30,
    "ar_rendering":     0.20,
    "safety_critical":  0.10,
}


class TaskGenerator:
    """
    Generates Tasks with configurable arrival patterns.

    Arrival patterns:
      "poisson"  — standard random Poisson process (λ tasks/sec)
      "bursty"   — occasional high-load bursts (tests Gap 1)
      "uniform"  — one task every fixed interval (for debugging)

    Usage:
        gen = TaskGenerator(arrival_rate=5.0, seed=42)
        tasks = gen.generate_batch(current_time_ms=0.0, dt_ms=10.0)
        # → list of Task objects arriving in this time window
    """

    def __init__(
        self,
        arrival_rate: float = 5.0,        # average tasks per second
        arrival_pattern: str = "poisson",  # "poisson", "bursty", "uniform"
        type_distribution: Optional[Dict[str, float]] = None,
        base_cpu_demand: float = 0.5,      # baseline billion cycles per task
        seed: Optional[int] = None,
    ):
        self.arrival_rate = arrival_rate
        self.arrival_pattern = arrival_pattern
        self.type_dist = type_distribution or DEFAULT_TYPE_DIST
        self.base_cpu_demand = base_cpu_demand

        # Validate distribution
        total = sum(self.type_dist.values())
        assert abs(total - 1.0) < 1e-6, f"Type distribution must sum to 1.0, got {total}"

        self._task_counter = 0
        self._seed = seed
        self._rng = random.Random(seed)
        self._burst_active = False
        self._burst_remaining_ms = 0.0
        self._burst_multiplier = 3.0       # during burst, rate × this
        self._burst_interval_ms = 5000.0   # avg time between bursts
        self._burst_duration_ms = 500.0    # avg duration of a burst

        # Pre-compute cumulative distribution for fast type sampling
        self._types = list(self.type_dist.keys())
        probs = [self.type_dist[t] for t in self._types]
        self._cumulative = []
        cumsum = 0.0
        for p in probs:
            cumsum += p
            self._cumulative.append(cumsum)

    # ──────────────────────────────────────────────────────────────
    # Main API
    # ──────────────────────────────────────────────────────────────

    def generate_batch(self, current_time_ms: float, dt_ms: float) -> List[Task]:
        """
        Generate all tasks arriving within the time window
        [current_time_ms, current_time_ms + dt_ms].

        Returns a list (possibly empty) of Task objects.
        """
        if self.arrival_pattern == "uniform":
            return self._generate_uniform(current_time_ms, dt_ms)
        elif self.arrival_pattern == "bursty":
            return self._generate_bursty(current_time_ms, dt_ms)
        else:  # "poisson"
            return self._generate_poisson(current_time_ms, dt_ms)

    def generate_single(self, arrival_time_ms: float) -> Task:
        """Generate one task with randomised properties."""
        task_type = self._sample_type()
        spec = TASK_TYPES[task_type]

        size_kb = self._rng.uniform(*spec["size_range_kb"])
        deadline_ms = self._rng.uniform(*spec["deadline_range_ms"])
        cpu_demand = self.base_cpu_demand * spec["cpu_demand_factor"] * self._rng.uniform(0.8, 1.2)

        self._task_counter += 1
        return Task(
            task_id=self._task_counter,
            size_kb=round(size_kb, 2),
            cpu_demand_cycles=round(cpu_demand, 4),
            deadline_ms=round(deadline_ms, 2),
            task_type=task_type,
            priority=spec["priority"],
            arrival_time=round(arrival_time_ms, 2),
        )

    def reset(self):
        """Reset task counter and burst state (call at episode start)."""
        self._task_counter = 0
        self._burst_active = False
        self._burst_remaining_ms = 0.0
        self._rng = random.Random(self._seed)

    # ──────────────────────────────────────────────────────────────
    # Arrival pattern implementations
    # ──────────────────────────────────────────────────────────────

    def _generate_poisson(self, current_time_ms: float, dt_ms: float) -> List[Task]:
        """
        Standard Poisson arrivals.
        Expected number in window = arrival_rate * dt_ms / 1000.
        Actual number drawn from Poisson distribution.
        """
        expected = self.arrival_rate * dt_ms / 1000.0
        n_tasks = self._poisson_sample(expected)

        tasks = []
        for _ in range(n_tasks):
            # Spread arrival times uniformly within the window
            arrival = current_time_ms + self._rng.uniform(0, dt_ms)
            tasks.append(self.generate_single(arrival))

        return sorted(tasks, key=lambda t: t.arrival_time)

    def _generate_bursty(self, current_time_ms: float, dt_ms: float) -> List[Task]:
        """
        Bursty arrivals — simulates real-world traffic spikes.
        Used to test Gap 1 (short-sighted decisions): a greedy policy
        will flood a server during a burst; a future-aware policy won't.
        """
        # Update burst state
        if self._burst_active:
            self._burst_remaining_ms -= dt_ms
            if self._burst_remaining_ms <= 0:
                self._burst_active = False
                self._burst_remaining_ms = 0.0
        else:
            # Probability of a burst starting this step
            prob_burst = dt_ms / self._burst_interval_ms
            if self._rng.random() < prob_burst:
                self._burst_active = True
                self._burst_remaining_ms = self._rng.expovariate(1.0 / self._burst_duration_ms)

        effective_rate = self.arrival_rate * (self._burst_multiplier if self._burst_active else 1.0)
        expected = effective_rate * dt_ms / 1000.0
        n_tasks = self._poisson_sample(expected)

        tasks = []
        for _ in range(n_tasks):
            arrival = current_time_ms + self._rng.uniform(0, dt_ms)
            tasks.append(self.generate_single(arrival))

        return sorted(tasks, key=lambda t: t.arrival_time)

    def _generate_uniform(self, current_time_ms: float, dt_ms: float) -> List[Task]:
        """
        One task per fixed interval. Good for unit testing and debugging
        because results are deterministic and easy to trace.
        """
        interval_ms = 1000.0 / self.arrival_rate
        tasks = []
        t = current_time_ms
        while t < current_time_ms + dt_ms:
            tasks.append(self.generate_single(t))
            t += interval_ms
        return tasks

    # ──────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────

    def _sample_type(self) -> str:
        """Sample a task type using the configured distribution."""
        r = self._rng.random()
        for i, cumulative_prob in enumerate(self._cumulative):
            if r <= cumulative_prob:
                return self._types[i]
        return self._types[-1]  # fallback

    def _poisson_sample(self, lam: float) -> int:
        """
        Sample from Poisson(lambda) using Knuth's algorithm.
        Returns integer number of events.
        """
        if lam <= 0:
            return 0
        # For large lambda, Gaussian approximation is faster
        if lam > 20:
            return max(0, round(self._rng.gauss(lam, math.sqrt(lam))))
        # Exact Knuth algorithm
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= self._rng.random()
        return k - 1

    def get_stats(self) -> dict:
        """Return generator statistics for logging."""
        return {
            "total_tasks_generated": self._task_counter,
            "arrival_rate": self.arrival_rate,
            "pattern": self.arrival_pattern,
            "burst_active": self._burst_active,
        }

    def __repr__(self) -> str:
        return (
            f"TaskGenerator(rate={self.arrival_rate}/s, "
            f"pattern={self.arrival_pattern}, "
            f"generated={self._task_counter})"
        )
