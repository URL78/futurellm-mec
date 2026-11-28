"""
simulator/environment.py
=========================
MECEnvironment — the main RL environment tying everything together.

This is what agents interact with. It follows a simplified Gymnasium-style
interface: reset() → step() → step() → ...

Action space:
  action ∈ {0, 1, 2, ..., num_servers}
  0         → process locally on the mobile device
  1..N      → assign to edge server 1..N

State (returned as a dict with two representations):
  "numeric"  → flat numpy array (for the policy network)
  "text"     → structured English text (for the LLM prompt builder)

Reward:
  r = -latency  -  λ × queue_growth  -  μ × energy
  (negative because we minimise latency and congestion)

Gap 1 & 5 fix: the queue_growth term penalises decisions that bloat
future queues, training the policy to be future-aware.
"""

from __future__ import annotations
import random
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from simulator.edge_server import EdgeServer, Task
from simulator.task_generator import TaskGenerator
from simulator.mobile_device import MobileDevice
from simulator.channel_model import ChannelModel


class MECEnvironment:
    """
    MEC task offloading environment.

    Typical usage:
        env = MECEnvironment.from_config(config)
        state = env.reset()
        for _ in range(episode_length):
            action = agent.decide(state)
            next_state, reward, done, info = env.step(action)
            state = next_state
    """

    def __init__(
        self,
        num_servers: int = 4,
        server_configs: Optional[List[dict]] = None,
        arrival_rate: float = 5.0,
        arrival_pattern: str = "poisson",
        time_step_ms: float = 10.0,
        episode_length: int = 500,
        reward_weights: Optional[dict] = None,
        lookahead_steps: int = 3,
        seed: int = 42,
        drain_timeout_ms: float = 60_000.0,
    ):
        if time_step_ms <= 0:
            raise ValueError("time_step_ms must be positive")
        if drain_timeout_ms < 0:
            raise ValueError("drain_timeout_ms must be non-negative")
        self.num_servers = num_servers
        self.time_step_ms = time_step_ms
        self.episode_length = episode_length
        self.lookahead_steps = lookahead_steps
        self.seed = seed
        self.drain_timeout_ms = float(drain_timeout_ms)

        # Reward weights: r = -τ - λ·ΔQ - μ·E
        rw = reward_weights or {}
        self.w_latency = rw.get("latency_weight", 1.0)
        self.w_queue = rw.get("queue_growth_weight", 0.5)
        self.w_energy = rw.get("energy_weight", 0.1)

        # Build servers
        if server_configs is None:
            # Default: 4 servers with varying specs
            server_configs = [
                {"cpu_speed_ghz": 2.4, "capacity_tasks_per_sec": 10},
                {"cpu_speed_ghz": 1.8, "capacity_tasks_per_sec":  8},
                {"cpu_speed_ghz": 3.0, "capacity_tasks_per_sec": 12},
                {"cpu_speed_ghz": 2.1, "capacity_tasks_per_sec":  9},
            ][:num_servers]
            # If more servers requested than defaults, generate extras
            config_rng = random.Random(seed)
            while len(server_configs) < num_servers:
                server_configs.append({
                    "cpu_speed_ghz": config_rng.uniform(1.5, 3.5),
                    "capacity_tasks_per_sec": config_rng.randint(6, 15),
                })

        self.servers: List[EdgeServer] = [
            EdgeServer(
                server_id=i + 1,
                cpu_speed_ghz=cfg["cpu_speed_ghz"],
                capacity_tasks_per_sec=cfg["capacity_tasks_per_sec"],
                seed=seed + 1_000 + i,
            )
            for i, cfg in enumerate(server_configs[:num_servers])
        ]

        # Task generator and device
        self.task_generator = TaskGenerator(
            arrival_rate=arrival_rate,
            arrival_pattern=arrival_pattern,
            seed=seed + 2_000,
        )
        self.device = MobileDevice(
            device_id=0,
            task_generator=self.task_generator,
            seed=seed + 3_000,
        )

        # Channel model
        self.channel = ChannelModel(seed=seed + 4_000)

        # Episode state
        self._step_count: int = 0
        self._current_task: Optional[Task] = None
        self._pending_tasks: List[Task] = []
        self._episode_rewards: List[float] = []
        self._rng = random.Random(seed + 5_000)
        self._trace_replay = None
        self._trace_end_ms: Optional[float] = None
        self._drain_started_ms: Optional[float] = None
        self._drain_timed_out = False
        self._arrived_task_ids: set[int] = set()
        self._completed_task_ids: set[int] = set()
        self._completed_on_time_task_ids: set[int] = set()
        self._completed_late_task_ids: set[int] = set()
        self._response_time_by_task_id_ms: dict[int, float] = {}
        self._rejected_task_ids: set[int] = set()
        self._expired_task_ids: set[int] = set()
        self._generated_task_count = 0
        self._last_completed_ids: list[int] = []
        self._last_arrived_ids: list[int] = []

    def set_task_schedule(self, replay, drain_timeout_ms: Optional[float] = None):
        if drain_timeout_ms is not None:
            if drain_timeout_ms < 0:
                raise ValueError("drain_timeout_ms must be non-negative")
            self.drain_timeout_ms = float(drain_timeout_ms)
        ids = [event.task_id for event in replay.schedule.events]
        if len(ids) != len(set(ids)):
            raise ValueError("Workload schedule contains duplicate task IDs")
        self._trace_replay = replay
        self.task_generator = replay
        self.device.task_generator = replay
        self._trace_end_ms = replay.schedule.end_ms

    @property
    def arrival_horizon_steps(self) -> int:
        if self._trace_end_ms is None:
            return self.episode_length
        return int(np.ceil(self._trace_end_ms / self.time_step_ms))

    @property
    def max_episode_steps(self) -> int:
        if self._trace_end_ms is None:
            return self.episode_length
        return (self.arrival_horizon_steps
                + int(np.ceil(self.drain_timeout_ms / self.time_step_ms)) + 2)

    def _episode_done(self) -> bool:
        if self._trace_end_ms is None:
            return self._step_count >= self.episode_length
        now = self.device.current_time_ms
        if now < self._trace_end_ms:
            return False
        if self._drain_started_ms is None:
            self._drain_started_ms = self._trace_end_ms
        if self._all_work_finished():
            return True
        if now - self._drain_started_ms >= self.drain_timeout_ms:
            self._drain_timed_out = True
            return True
        return False

    def _all_work_finished(self) -> bool:
        return (self._current_task is None and not self._pending_tasks
                and all(server.current_task is None and not server.queue
                        for server in self.servers)
                and self.device.current_local_task is None
                and not self.device.local_queue)

    # ──────────────────────────────────────────────────────────────
    # Gymnasium-style interface
    # ──────────────────────────────────────────────────────────────

    def reset(self) -> Dict[str, Any]:
        """
        Reset for a new episode.
        Returns the initial state (no task pending yet).
        """
        for server in self.servers:
            server.reset()
        self.device.reset()
        self.channel.reset()

        self._step_count = 0
        self._current_task = None
        self._pending_tasks = []
        self._episode_rewards = []
        self._drain_started_ms = None
        self._drain_timed_out = False
        self._arrived_task_ids.clear()
        self._completed_task_ids.clear()
        self._completed_on_time_task_ids.clear()
        self._completed_late_task_ids.clear()
        self._response_time_by_task_id_ms.clear()
        self._rejected_task_ids.clear()
        self._expired_task_ids.clear()
        self._generated_task_count = 0
        self._last_completed_ids = []
        self._last_arrived_ids = []
        if self._trace_replay is not None:
            self._trace_replay.reset()

        return self._build_state()

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, dict]:
        """Make at most one task decision, advance time, then admit due arrivals.

        Trace arrivals in [old_time, new_time) become visible only after the
        clock reaches new_time. This preserves original arrival timestamps while
        preventing the policy from seeing future arrivals within the tick.
        Rejected decisions still advance every simulated resource by one tick.
        """
        assert 0 <= action <= self.num_servers, f"Invalid action {action}"
        if self._episode_done():
            raise RuntimeError("step() called after episode termination; call reset() first")

        task = self._current_task
        queue_before = sum(server.queue_length for server in self.servers)
        accepted: Optional[bool] = None
        transfer_time_ms = 0.0
        rejected_id = None
        reward = 0.0

        if task is not None:
            if action == 0:
                accepted = self.device.process_locally(task)
            else:
                transfer_time_ms = self.channel.transfer_time_ms(task.size_kb)
                accepted = self.servers[action - 1].accept_task(task)

            if not accepted:
                reward = -1000.0
                rejected_id = task.task_id
                self._rejected_task_ids.add(task.task_id)
            self._current_task = None

        old_time = self.device.current_time_ms
        resource_queue_lengths_at_service_start = {
            "local": len(self.device.local_queue),
            **{f"edge_{server.server_id}": len(server.queue) for server in self.servers},
        }
        dt_ms = self.time_step_ms
        if self._trace_end_ms is not None and old_time < self._trace_end_ms:
            dt_ms = min(dt_ms, self._trace_end_ms - old_time)

        completed = self._advance_resources(dt_ms)
        self._step_count += 1
        new_time = self.device.current_time_ms

        arrivals: list[Task] = []
        if self._trace_replay is not None:
            if old_time < self._trace_end_ms:
                arrivals = self._trace_replay.generate_batch(old_time, new_time - old_time)
        elif self._step_count <= self.episode_length:
            arrivals = self.task_generator.generate_batch(old_time, new_time - old_time)
        self._register_arrivals(arrivals)

        if task is not None and accepted:
            queue_after = sum(server.queue_length for server in self.servers)
            delta_queue = queue_after - queue_before
            if action == 0:
                latency_ms = self.device.local_wait_ms + (
                    task.cpu_demand_cycles / self.device.cpu_speed_ghz * 1000.0
                )
            else:
                latency_ms = transfer_time_ms + self.servers[action - 1].estimated_wait_ms
            energy_cost = 0.0 if action != 0 else 0.1
            reward = (
                -self.w_latency * latency_ms
                - self.w_queue * max(0, delta_queue)
                - self.w_energy * energy_cost
            ) / 100.0
        if task is not None:
            self._episode_rewards.append(reward)

        if self._current_task is None and self._pending_tasks:
            self._current_task = self._pending_tasks.pop(0)
        done = self._episode_done()
        info = {
            "step": self._step_count,
            "action": action,
            "task_id": task.task_id if task is not None else None,
            "task_type": task.task_type if task is not None else None,
            "accepted": accepted,
            "rejected_task_id": rejected_id,
            "arrived_task_ids": [item.task_id for item in arrivals],
            "arrived_task_metrics": [
                {
                    "task_id": item.task_id,
                    "arrival_time_ms": item.arrival_time,
                    "deadline_ms": item.deadline_ms,
                    "cpu_demand_cycles": item.cpu_demand_cycles,
                    "input_size_kb": item.size_kb,
                    "priority": item.priority,
                    "task_type": item.task_type,
                    "service_id": item.service_id,
                    "instance_ids": list(item.instance_ids),
                    "observation_timestamp_ms": item.observation_timestamp_ms,
                    "observed_metric": item.observed_metric,
                    "observed_mcr_calls_per_second": item.observed_mcr_calls_per_second,
                    "arrival_rate_calls_per_second": item.arrival_rate_calls_per_second,
                    "source_observations": [list(row) for row in item.source_observations],
                }
                for item in arrivals
            ],
            "completed_task_ids": [item.task_id for item in completed],
            "completed_task_metrics": [
                {
                    "task_id": item.task_id,
                    "arrival_time_ms": item.arrival_time,
                    "assigned_time_ms": item.assigned_time,
                    "start_time_ms": item.start_time,
                    "finish_time_ms": item.finish_time,
                    "response_time_ms": item.response_time_ms,
                    "deadline_missed": item.deadline_missed,
                }
                for item in completed
            ],
            "expired_task_metrics": [
                {
                    "task_id": item.task_id,
                    "assigned_time_ms": item.assigned_time,
                    "expired_time_ms": new_time,
                    "waiting_time_ms": max(0.0, new_time - item.assigned_time),
                }
                for resource in [*self.servers, self.device]
                for item in resource.last_expired_tasks
            ],
            "simulation_time_ms": new_time,
            "resource_queue_lengths_at_service_start": resource_queue_lengths_at_service_start,
            "phase": self._lifecycle_phase(),
            "queue_lengths": [server.queue_length for server in self.servers],
            "done": done,
        }
        return self._build_state(), reward, done, info

    def _advance_resources(self, dt_ms: float) -> list[Task]:
        completed: list[Task] = []
        for server in self.servers:
            completed.extend(server.step(dt_ms))
            for task in server.last_expired_tasks:
                task.deadline_missed = True
                self._expired_task_ids.add(task.task_id)
        completed.extend(self.device.step(dt_ms))
        for task in self.device.last_expired_tasks:
            task.deadline_missed = True
            self._expired_task_ids.add(task.task_id)
        self.channel.update()
        for task in completed:
            if task.task_id in self._completed_task_ids:
                raise RuntimeError(f"Task {task.task_id} completed more than once")
            task.response_time_ms = task.finish_time - task.arrival_time
            task.deadline_missed = task.response_time_ms > task.deadline_ms
            self._response_time_by_task_id_ms[task.task_id] = task.response_time_ms
            self._completed_task_ids.add(task.task_id)
            if task.deadline_missed:
                self._completed_late_task_ids.add(task.task_id)
            else:
                self._completed_on_time_task_ids.add(task.task_id)
        self._last_completed_ids = [task.task_id for task in completed]
        return completed

    def _register_arrivals(self, tasks: list[Task]) -> None:
        for task in tasks:
            if task.task_id in self._arrived_task_ids:
                raise RuntimeError(f"Task {task.task_id} arrived more than once")
            self._arrived_task_ids.add(task.task_id)
            self._generated_task_count += 1
        self._pending_tasks.extend(tasks)
        self._last_arrived_ids = [task.task_id for task in tasks]

    def _lifecycle_phase(self) -> str:
        if self._drain_timed_out:
            return "drain_timeout"
        if self._trace_end_ms is None:
            return "running" if self._step_count < self.episode_length else "finished"
        if self.device.current_time_ms < self._trace_end_ms:
            return "arrivals"
        if self._all_work_finished():
            return "finished"
        return "draining"

    def _build_state(self) -> Dict[str, Any]:
        """
        Build state in two representations:
          "numeric" → flat numpy array for the policy network
          "text"    → structured English for the LLM prompt builder
          "raw"     → dict of all state dicts (for logging)
        """
        server_states = [s.get_state_dict() for s in self.servers]
        device_state = self.device.get_state_dict()
        channel_state = self.channel.get_state_dict()

        task_info = {}
        if self._current_task is not None:
            t = self._current_task
            task_info = {
                "task_id": t.task_id,
                "size_kb": t.size_kb,
                "cpu_demand_cycles": t.cpu_demand_cycles,
                "deadline_ms": t.deadline_ms,
                "task_type": t.task_type,
                "priority": t.priority,
            }

        # Numeric state: [per-server features] + [device features] + [task features]
        numeric = self._build_numeric_state(server_states, device_state, task_info)

        return {
            "numeric": numeric,
            "task": task_info,
            "servers": server_states,
            "device": device_state,
            "channel": channel_state,
            "step": self._step_count,
        }

    def _build_numeric_state(
        self,
        server_states: List[dict],
        device_state: dict,
        task_info: dict,
    ) -> np.ndarray:
        """
        Build flat numeric feature vector for the policy network.

        Per server (4 features × N servers):
          queue_length / max_queue, utilisation, estimated_wait_ms / 200, cpu_speed / 4.0

        Device (2 features):
          battery_level, local_cpu_available

        Task (3 features):
          size_kb / 2000, deadline_ms / 200, priority / 5

        Total: 4×N + 5 features (padded to fixed size if num_servers < max)
        """
        MAX_SERVERS = 10  # fixed input size regardless of topology
        features = []

        for i in range(MAX_SERVERS):
            if i < len(server_states):
                s = server_states[i]
                features.extend([
                    s["queue_length"] / s["max_queue_length"],
                    s["utilisation"],
                    min(1.0, s["estimated_wait_ms"] / 200.0),
                    s["cpu_speed_ghz"] / 4.0,
                ])
            else:
                features.extend([0.0, 0.0, 0.0, 0.0])  # padding for absent servers

        # Device features
        features.append(device_state["battery_level"])
        features.append(device_state["local_cpu_available"])

        # Task features
        if task_info:
            features.append(min(1.0, task_info["size_kb"] / 2000.0))
            features.append(min(1.0, task_info["deadline_ms"] / 200.0))
            features.append(task_info["priority"] / 5.0)
        else:
            features.extend([0.0, 0.0, 0.0])

        return np.array(features, dtype=np.float32)

    # ──────────────────────────────────────────────────────────────
    # Convenience methods
    # ──────────────────────────────────────────────────────────────

    @property
    def action_space_size(self) -> int:
        """0=local, 1..N=servers."""
        return self.num_servers + 1

    @property
    def state_dim(self) -> int:
        """Dimension of the numeric state vector."""
        return 10 * 4 + 5  # MAX_SERVERS × 4 + device(2) + task(3)

    def total_queue_length(self) -> int:
        return sum(s.queue_length for s in self.servers)

    def get_episode_stats(self) -> dict:
        """Return summary statistics for the completed episode."""
        decision_waiting = list(self._pending_tasks)
        if self._current_task is not None:
            decision_waiting.append(self._current_task)
        resource_waiting = [task for server in self.servers for task in server.queue]
        resource_waiting.extend(self.device.local_queue)
        in_service = [server.current_task for server in self.servers
                      if server.current_task is not None]
        if self.device.current_local_task is not None:
            in_service.append(self.device.current_local_task)
        residual_waiting = decision_waiting + resource_waiting
        residual_waiting_ids = {task.task_id for task in residual_waiting}
        residual_in_service_ids = {task.task_id for task in in_service}
        residual_ids = residual_waiting_ids | residual_in_service_ids
        if (len(residual_waiting_ids) != len(residual_waiting)
                or len(residual_in_service_ids) != len(in_service)
                or residual_waiting_ids & residual_in_service_ids):
            raise RuntimeError("A residual task appears in more than one lifecycle location")

        completed = len(self._completed_task_ids)
        completed_on_time = len(self._completed_on_time_task_ids)
        completed_late = len(self._completed_late_task_ids)
        rejected = len(self._rejected_task_ids)
        expired = len(self._expired_task_ids)
        arrived = len(self._arrived_task_ids)
        if completed != completed_on_time + completed_late:
            raise RuntimeError("Completed task deadline categories do not sum to total completions")
        now = self.device.current_time_ms
        overdue_residual_ids = set()
        for task in residual_waiting + in_service:
            task.deadline_missed = now - task.arrival_time > task.deadline_ms
            if task.deadline_missed:
                overdue_residual_ids.add(task.task_id)

        categories = [
            set(self._completed_on_time_task_ids),
            set(self._completed_late_task_ids),
            set(self._expired_task_ids),
            set(self._rejected_task_ids),
            residual_waiting_ids,
            residual_in_service_ids,
        ]
        categorized_ids = set().union(*categories)
        categories_disjoint = sum(len(category) for category in categories) == len(categorized_ids)
        accounting_consistent = (categories_disjoint
                                 and categorized_ids == self._arrived_task_ids
                                 and arrived == sum(len(category) for category in categories))
        deadline_missed_ids = (self._completed_late_task_ids | self._expired_task_ids
                               | overdue_residual_ids)
        terminal_and_residual = sum(len(category) for category in categories)
        scheduled = (len(self._trace_replay.schedule.events)
                     if self._trace_replay is not None else self._generated_task_count)
        return {
            "total_steps": self._step_count,
            "mean_reward": float(np.mean(self._episode_rewards)) if self._episode_rewards else 0.0,
            "total_reward": float(np.sum(self._episode_rewards)) if self._episode_rewards else 0.0,
            "server_stats": [s.get_state_dict() for s in self.servers],
            "device_stats": self.device.get_state_dict(),
            "lifecycle": {
                "phase": self._lifecycle_phase(),
                "scheduled_tasks": scheduled,
                "arrived_tasks": arrived,
                "completed_tasks": completed,
                "completed_before_deadline_tasks": completed_on_time,
                "completed_before_deadline_task_ids": sorted(self._completed_on_time_task_ids),
                "completed_after_deadline_tasks": completed_late,
                "completed_after_deadline_task_ids": sorted(self._completed_late_task_ids),
                "deadline_missed_tasks": len(deadline_missed_ids),
                "deadline_missed_task_ids": sorted(deadline_missed_ids),
                "expired_while_waiting_tasks": expired,
                "expired_task_ids": sorted(self._expired_task_ids),
                "rejected_tasks": rejected,
                "rejected_task_ids": sorted(self._rejected_task_ids),
                "expired_tasks": expired,
                "waiting_tasks": len(residual_waiting),
                "decision_waiting_tasks": len(decision_waiting),
                "resource_waiting_tasks": len(resource_waiting),
                "in_service_tasks": len(in_service),
                "residual_tasks_after_drain_timeout": (
                    len(residual_ids) if self._drain_timed_out else 0
                ),
                "residual_waiting_after_drain_timeout": (
                    len(residual_waiting_ids) if self._drain_timed_out else 0
                ),
                "residual_in_service_after_drain_timeout": (
                    len(residual_in_service_ids) if self._drain_timed_out else 0
                ),
                "residual_waiting_task_ids": sorted(residual_waiting_ids),
                "residual_in_service_task_ids": sorted(residual_in_service_ids),
                "residual_task_ids": sorted(residual_ids),
                "residual_overdue_task_ids": sorted(overdue_residual_ids),
                "mean_response_time_ms": (
                    float(np.mean(list(self._response_time_by_task_id_ms.values())))
                    if self._response_time_by_task_id_ms else 0.0
                ),
                "response_time_by_task_id_ms": dict(self._response_time_by_task_id_ms),
                "drain_timed_out": self._drain_timed_out,
                "simulation_time_ms": self.device.current_time_ms,
                "arrival_horizon_ms": self._trace_end_ms,
                "drain_timeout_ms": self.drain_timeout_ms,
                "accounting_consistent": accounting_consistent and arrived == terminal_and_residual,
            },
        }

    @classmethod
    def from_config(cls, config: dict) -> "MECEnvironment":
        """Create environment from config.yaml dictionary."""
        sim = config.get("simulator", {})
        rew = config.get("reward", {})
        return cls(
            num_servers=sim.get("num_servers", 4),
            arrival_rate=5.0,
            arrival_pattern="poisson",
            time_step_ms=sim.get("time_step_ms", 10.0),
            episode_length=sim.get("episode_length", 500),
            reward_weights=rew,
            lookahead_steps=config.get("grpo", {}).get("lookahead_steps", 3),
            seed=config.get("seed", 42),
        )

    def __repr__(self) -> str:
        return (
            f"MECEnvironment(servers={self.num_servers}, "
            f"step={self._step_count}/{self.episode_length}, "
            f"total_queue={self.total_queue_length()})"
        )
