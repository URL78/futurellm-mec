"""
simulator/mobile_device.py
===========================
MobileDevice — models a user device that:
  1. Generates tasks (via TaskGenerator)
  2. Can process tasks locally (as an alternative to offloading)
  3. Reports its own resource state (battery, CPU availability)

The local device is a FIRST-CLASS participant in offloading decisions.
Your paper explicitly says: "The local device's compute capacity is
included as a first-class input, so the policy can and will choose
to keep the task local when that is genuinely the best option."

This means server_id = 0 → "keep local" in the action space.
"""

from __future__ import annotations
import random
from typing import Optional, List
from simulator.edge_server import Task
from simulator.task_generator import TaskGenerator


class MobileDevice:
    """
    Simulates a mobile device (the task source and possible executor).

    Key properties:
      - cpu_speed_ghz: determines local processing speed
      - battery_level: 0.0 to 1.0 (affects energy reward)
      - local_queue: tasks being processed locally

    The device's local processing is slower and more energy-expensive
    than edge servers, but avoids network transfer time.
    """

    def __init__(
        self,
        device_id: int,
        cpu_speed_ghz: float = 1.2,
        battery_capacity_mah: float = 4000.0,
        task_generator: Optional[TaskGenerator] = None,
        seed: Optional[int] = None,
    ):
        self.device_id = device_id
        self.cpu_speed_ghz = cpu_speed_ghz
        self.battery_capacity_mah = battery_capacity_mah
        self.battery_level: float = 1.0         # 0.0 to 1.0

        self.task_generator = task_generator or TaskGenerator(seed=seed)

        # Local processing state
        self.local_queue: List[Task] = []
        self.current_local_task: Optional[Task] = None
        self.local_processing_remaining_ms: float = 0.0

        # Metrics
        self.tasks_processed_locally: int = 0
        self.tasks_offloaded: int = 0
        self.total_energy_mah: float = 0.0
        self.current_time_ms: float = 0.0
        self.last_expired_tasks: List[Task] = []
        # Passive CPU busy-time counters for utilization measurement.
        self.busy_time_last_step_ms: float = 0.0
        self.total_busy_time_ms: float = 0.0
        self.queue_area_last_step_task_ms: float = 0.0
        self.total_queue_area_task_ms: float = 0.0

        self._seed = seed
        self._rng = random.Random(seed)

    # ──────────────────────────────────────────────────────────────
    # Core API
    # ──────────────────────────────────────────────────────────────

    def generate_tasks(self, dt_ms: float) -> List[Task]:
        """
        Generate arriving tasks for the current time window.
        Called by the environment each timestep.
        """
        schedule = getattr(self.task_generator, "schedule", None)
        if schedule is not None:
            remaining_ms = schedule.end_ms - self.current_time_ms
            if remaining_ms <= 0:
                return []
            dt_ms = min(dt_ms, remaining_ms)
        tasks = self.task_generator.generate_batch(self.current_time_ms, dt_ms)
        return tasks

    def process_locally(self, task: Task) -> bool:
        """
        Accept a task for local processing (action: keep local).
        Returns True if accepted (local queue not full).
        """
        max_local_queue = 5  # device can't handle many concurrent tasks
        if len(self.local_queue) >= max_local_queue:
            return False
        task.assigned_time = self.current_time_ms
        self.local_queue.append(task)
        self.tasks_offloaded -= 1  # cancel the offload count if already counted
        self.tasks_processed_locally += 1
        return True

    def step(self, dt_ms: float) -> List[Task]:
        """
        Advance local processing by dt_ms milliseconds.
        Returns list of locally completed tasks.
        """
        self.current_time_ms += dt_ms
        completed = []
        self.last_expired_tasks = []
        self.busy_time_last_step_ms = 0.0
        self.queue_area_last_step_task_ms = 0.0
        time_left = dt_ms

        while time_left > 0:
            if self.current_local_task is None:
                if not self.local_queue:
                    break
                self.current_local_task = self.local_queue.pop(0)
                self.current_local_task.start_time = self.current_time_ms - time_left
                # Local processing is slower than edge servers
                self.local_processing_remaining_ms = self._local_processing_time(
                    self.current_local_task
                )

            if self.local_processing_remaining_ms <= time_left:
                elapsed = self.local_processing_remaining_ms
                self.queue_area_last_step_task_ms += len(self.local_queue) * elapsed
                time_left -= self.local_processing_remaining_ms
                self.current_local_task.finish_time = self.current_time_ms - time_left
                energy = self._compute_energy(self.current_local_task)
                self.total_energy_mah += energy
                self.battery_level = max(0.0, self.battery_level - energy / self.battery_capacity_mah)
                completed.append(self.current_local_task)
                self.current_local_task = None
                self.local_processing_remaining_ms = 0.0
            else:
                self.queue_area_last_step_task_ms += len(self.local_queue) * time_left
                self.local_processing_remaining_ms -= time_left
                time_left = 0

        expired = [task for task in self.local_queue
                   if self.current_time_ms - task.arrival_time > task.deadline_ms]
        for task in expired:
            self.local_queue.remove(task)
        self.last_expired_tasks = expired
        self.busy_time_last_step_ms = min(dt_ms, max(0.0, dt_ms - time_left))
        self.total_busy_time_ms += self.busy_time_last_step_ms
        self.total_queue_area_task_ms += self.queue_area_last_step_task_ms

        return completed

    def reset(self):
        """Reset for a new episode."""
        self.local_queue = []
        self.current_local_task = None
        self.local_processing_remaining_ms = 0.0
        self.tasks_processed_locally = 0
        self.tasks_offloaded = 0
        self.total_energy_mah = 0.0
        self.current_time_ms = 0.0
        self.battery_level = 1.0
        self.last_expired_tasks = []
        self.busy_time_last_step_ms = 0.0
        self.total_busy_time_ms = 0.0
        self.queue_area_last_step_task_ms = 0.0
        self.total_queue_area_task_ms = 0.0
        self._rng = random.Random(self._seed)
        self.task_generator.reset()

    # ──────────────────────────────────────────────────────────────
    # State queries
    # ──────────────────────────────────────────────────────────────

    @property
    def local_cpu_available(self) -> float:
        """
        Fraction of local CPU not currently in use.
        1.0 = fully free, 0.0 = fully occupied.
        """
        active = 1 if self.current_local_task is not None else 0
        busy = len(self.local_queue) + active
        return max(0.0, 1.0 - busy / 5)

    @property
    def local_wait_ms(self) -> float:
        """Estimated time (ms) to start processing a new local task."""
        wait = self.local_processing_remaining_ms
        for task in self.local_queue:
            wait += self._local_processing_time(task)
        return wait

    def get_state_dict(self) -> dict:
        """For the MEC State Encoder."""
        return {
            "device_id": self.device_id,
            "cpu_speed_ghz": self.cpu_speed_ghz,
            "battery_level": round(self.battery_level, 3),
            "local_queue_length": len(self.local_queue),
            "local_cpu_available": round(self.local_cpu_available, 3),
            "local_wait_ms": round(self.local_wait_ms, 2),
            "tasks_processed_locally": self.tasks_processed_locally,
            "tasks_offloaded": self.tasks_offloaded,
        }

    # ──────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────

    def _local_processing_time(self, task: Task) -> float:
        """
        Local processing takes longer because the device CPU is slower.
        Also add overhead for context switching.
        """
        base_time_ms = (task.cpu_demand_cycles / self.cpu_speed_ghz) * 1000.0
        overhead = 1.3  # 30% overhead vs. edge server (no specialised hardware)
        # Stable per-task environment noise: a policy's number of local jobs
        # cannot shift the random values assigned to later tasks.
        task_rng = random.Random(f"{self._seed}:local:task:{task.task_id}")
        noise = task_rng.gauss(0, base_time_ms * 0.08)
        return max(0.1, base_time_ms * overhead + noise)

    def _compute_energy(self, task: Task) -> float:
        """
        Estimate energy consumed (mAh) processing this task locally.
        Higher CPU demand → more energy.
        """
        processing_time_s = (task.finish_time - task.start_time) / 1000.0
        cpu_power_mw = 800.0  # typical smartphone CPU power draw
        energy_mwh = cpu_power_mw * (processing_time_s / 3600.0)
        return energy_mwh / 1000.0  # convert mWh to mAh (approx at 3.7V)

    def __repr__(self) -> str:
        return (
            f"MobileDevice(id={self.device_id}, "
            f"battery={self.battery_level:.2f}, "
            f"cpu_avail={self.local_cpu_available:.2f})"
        )
