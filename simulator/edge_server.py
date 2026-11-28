"""
simulator/edge_server.py
========================
EdgeServer — models a single MEC server with:
  - A task queue (FIFO)
  - CPU-based processing simulation
  - Per-timestep queue advancement
  - Metrics logging (utilisation, avg latency, queue length)

Static config (set once at init):
  server_id, cpu_speed_ghz, capacity_tasks_per_sec, max_queue

Dynamic state (changes every timestep):
  queue, tasks_completed, total_latency_ms, time_step
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Task:
    """A single compute task arriving at a server."""
    task_id: int
    size_kb: float          # data size — affects transfer time
    cpu_demand_cycles: float  # billions of cycles needed
    deadline_ms: float      # hard deadline from task creation
    task_type: str          # e.g. "safety_critical", "background_sync"
    priority: int           # 1 (low) to 5 (high)
    arrival_time: float     # simulation time (ms) when task arrived
    assigned_time: float = 0.0   # when it was assigned to this server
    start_time: float = 0.0      # when processing actually started
    finish_time: float = 0.0     # when processing completed
    # Optional trace provenance; these fields are labels, not agent features.
    service_id: Optional[str] = None
    instance_ids: tuple[str, ...] = ()
    observation_timestamp_ms: Optional[int] = None
    observed_metric: Optional[str] = None
    arrival_rate_calls_per_second: Optional[float] = None
    observed_mcr_calls_per_second: Optional[float] = None
    source_observations: tuple[tuple[str, float], ...] = ()
    response_time_ms: Optional[float] = None
    deadline_missed: Optional[bool] = None


class EdgeServer:
    """
    Simulates one edge server in the MEC environment.

    The server maintains a FIFO queue. Each call to step()
    advances the simulation by one time step, processing tasks
    according to CPU capacity.
    """

    def __init__(
        self,
        server_id: int,
        cpu_speed_ghz: float,
        capacity_tasks_per_sec: float,
        max_queue_length: int = 20,
        seed: Optional[int] = None,
    ):
        # ── Static configuration ──────────────────────────────────
        self.server_id = server_id
        self.cpu_speed_ghz = cpu_speed_ghz          # raw compute power
        self.capacity_tasks_per_sec = capacity_tasks_per_sec  # throughput
        self.max_queue_length = max_queue_length
        self.time_step_ms = 10.0                    # default; set by env

        # ── Dynamic state (reset each episode) ────────────────────
        self.queue: List[Task] = []
        self.current_task: Optional[Task] = None    # task being processed
        self.processing_remaining_ms: float = 0.0   # time left on current task

        # ── Metrics (accumulate across episode) ────────────────────
        self.tasks_completed: int = 0
        self.tasks_dropped: int = 0       # deadline missed
        self.tasks_rejected: int = 0
        self.tasks_expired: int = 0
        self.last_expired_tasks: List[Task] = []
        self.total_latency_ms: float = 0.0
        self.current_time_ms: float = 0.0
        # Passive instrumentation: simulated CPU time consumed by the last
        # step and cumulatively. These counters do not affect scheduling.
        self.busy_time_last_step_ms: float = 0.0
        self.total_busy_time_ms: float = 0.0
        self.queue_area_last_step_task_ms: float = 0.0
        self.total_queue_area_task_ms: float = 0.0
        self._seed = seed
        self._rng = random.Random(seed)

    # ──────────────────────────────────────────────────────────────
    # Core API
    # ──────────────────────────────────────────────────────────────

    def accept_task(self, task: Task) -> bool:
        """
        Try to add a task to this server's queue.
        Returns True if accepted, False if queue is full.

        This is what the offloading policy calls after deciding
        which server to use.
        """
        if len(self.queue) >= self.max_queue_length:
            self.tasks_rejected += 1
            return False  # queue full — task must go elsewhere

        task.assigned_time = self.current_time_ms
        self.queue.append(task)
        return True

    def step(self, time_step_ms: float) -> List[Task]:
        """
        Advance simulation by time_step_ms milliseconds.

        Returns a list of tasks completed this step (so the
        environment can compute rewards).

        What happens inside:
          1. If no current task, pull next from queue.
          2. Reduce remaining processing time.
          3. If task finishes mid-step, start next one immediately.
          4. Check for deadline misses in the queue.
        """
        self.current_time_ms += time_step_ms
        completed = []
        self.last_expired_tasks = []
        self.busy_time_last_step_ms = 0.0
        self.queue_area_last_step_task_ms = 0.0
        time_left = time_step_ms  # budget to spend this step

        while time_left > 0:
            # Start processing next task if idle
            if self.current_task is None:
                if not self.queue:
                    break  # nothing to do
                self.current_task = self.queue.pop(0)
                self.current_task.start_time = self.current_time_ms - time_step_ms + (time_step_ms - time_left)
                self.processing_remaining_ms = self._compute_processing_time(self.current_task)

            # Process current task
            if self.processing_remaining_ms <= time_left:
                # Task finishes this step
                elapsed = self.processing_remaining_ms
                self.queue_area_last_step_task_ms += len(self.queue) * elapsed
                time_left -= self.processing_remaining_ms
                self.current_task.finish_time = self.current_time_ms - time_left
                latency = self.current_task.finish_time - self.current_task.arrival_time
                self.total_latency_ms += latency
                self.tasks_completed += 1
                completed.append(self.current_task)
                self.current_task = None
                self.processing_remaining_ms = 0.0
            else:
                # Task continues into next step
                self.queue_area_last_step_task_ms += len(self.queue) * time_left
                self.processing_remaining_ms -= time_left
                time_left = 0

        # Check for deadline violations in queue
        expired = []
        for task in self.queue:
            task_age_ms = self.current_time_ms - task.arrival_time
            if task_age_ms > task.deadline_ms:
                expired.append(task)
                self.tasks_dropped += 1
                self.tasks_expired += 1

        for task in expired:
            self.queue.remove(task)

        self.last_expired_tasks = expired
        self.busy_time_last_step_ms = min(time_step_ms, max(0.0, time_step_ms - time_left))
        self.total_busy_time_ms += self.busy_time_last_step_ms
        self.total_queue_area_task_ms += self.queue_area_last_step_task_ms

        return completed

    def reset(self):
        """Reset dynamic state for a new episode."""
        self.queue = []
        self.current_task = None
        self.processing_remaining_ms = 0.0
        self.tasks_completed = 0
        self.tasks_dropped = 0
        self.tasks_rejected = 0
        self.tasks_expired = 0
        self.last_expired_tasks = []
        self.total_latency_ms = 0.0
        self.current_time_ms = 0.0
        self.busy_time_last_step_ms = 0.0
        self.total_busy_time_ms = 0.0
        self.queue_area_last_step_task_ms = 0.0
        self.total_queue_area_task_ms = 0.0
        self._rng = random.Random(self._seed)

    # ──────────────────────────────────────────────────────────────
    # State queries (used by MEC State Encoder)
    # ──────────────────────────────────────────────────────────────

    @property
    def queue_length(self) -> int:
        """Current number of tasks waiting (not counting the one being processed)."""
        return len(self.queue)

    @property
    def utilisation(self) -> float:
        """Fraction of capacity currently used. 1.0 = fully loaded."""
        if self.capacity_tasks_per_sec == 0:
            return 1.0
        active = 1 if self.current_task is not None else 0
        return min(1.0, (len(self.queue) + active) / self.max_queue_length)

    @property
    def estimated_wait_ms(self) -> float:
        """
        Estimated time (ms) a new task would wait before being processed.
        = remaining time on current task + sum of processing times of queued tasks.
        This is what the policy network and LLM use to reason about congestion.
        """
        wait = self.processing_remaining_ms
        for task in self.queue:
            wait += self._compute_processing_time(task)
        return wait

    @property
    def avg_latency_ms(self) -> float:
        """Average latency of completed tasks this episode."""
        if self.tasks_completed == 0:
            return 0.0
        return self.total_latency_ms / self.tasks_completed

    def get_state_dict(self) -> dict:
        """
        Return all dynamic state as a dictionary.
        Used by the MEC State Encoder to build text prompts.
        """
        return {
            "server_id": self.server_id,
            "queue_length": self.queue_length,
            "max_queue_length": self.max_queue_length,
            "utilisation": round(self.utilisation, 3),
            "estimated_wait_ms": round(self.estimated_wait_ms, 2),
            "cpu_speed_ghz": self.cpu_speed_ghz,
            "capacity_tasks_per_sec": self.capacity_tasks_per_sec,
            "tasks_completed": self.tasks_completed,
            "tasks_dropped": self.tasks_dropped,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }

    # ──────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────

    def _compute_processing_time(self, task: Task) -> float:
        """
        Estimate processing time in ms for a task on this server.

        Formula: processing_time = cpu_demand_cycles / cpu_speed_ghz
        (billions of cycles / billions of cycles per second = seconds)
        Converted to ms and scaled by a load factor.
        """
        base_time_ms = (task.cpu_demand_cycles / self.cpu_speed_ghz) * 1000.0
        # Add a small noise term to simulate real-world variance
        # Key the environment draw by executor and task so another policy's
        # queueing decisions cannot shift this task's processing noise.
        task_rng = random.Random(f"{self._seed}:edge:{self.server_id}:task:{task.task_id}")
        noise = task_rng.gauss(0, base_time_ms * 0.05)
        return max(0.1, base_time_ms + noise)

    def __repr__(self) -> str:
        return (
            f"EdgeServer(id={self.server_id}, "
            f"queue={self.queue_length}/{self.max_queue_length}, "
            f"util={self.utilisation:.2f}, "
            f"wait={self.estimated_wait_ms:.1f}ms)"
        )
