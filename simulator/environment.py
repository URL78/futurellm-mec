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
    ):
        self.num_servers = num_servers
        self.time_step_ms = time_step_ms
        self.episode_length = episode_length
        self.lookahead_steps = lookahead_steps
        self.seed = seed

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
            while len(server_configs) < num_servers:
                server_configs.append({
                    "cpu_speed_ghz": random.uniform(1.5, 3.5),
                    "capacity_tasks_per_sec": random.randint(6, 15),
                })

        self.servers: List[EdgeServer] = [
            EdgeServer(
                server_id=i + 1,
                cpu_speed_ghz=cfg["cpu_speed_ghz"],
                capacity_tasks_per_sec=cfg["capacity_tasks_per_sec"],
                seed=seed + i,
            )
            for i, cfg in enumerate(server_configs[:num_servers])
        ]

        # Task generator and device
        self.task_generator = TaskGenerator(
            arrival_rate=arrival_rate,
            arrival_pattern=arrival_pattern,
            seed=seed,
        )
        self.device = MobileDevice(
            device_id=0,
            task_generator=self.task_generator,
            seed=seed,
        )

        # Channel model
        self.channel = ChannelModel(seed=seed)

        # Episode state
        self._step_count: int = 0
        self._current_task: Optional[Task] = None
        self._pending_tasks: List[Task] = []
        self._episode_rewards: List[float] = []
        self._rng = random.Random(seed)

    def set_task_schedule(self, replay):
        self.task_generator = replay
        self.device.task_generator = replay
        self._trace_end_ms = replay.schedule.end_ms

    def _episode_done(self) -> bool:
        trace_end = getattr(self, "_trace_end_ms", None)
        return (self._step_count >= self.episode_length or
                (trace_end is not None and self.device.current_time_ms >= trace_end))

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

        # Generate first batch of tasks
        self._pending_tasks = self.device.generate_tasks(self.time_step_ms)
        if self._pending_tasks:
            self._current_task = self._pending_tasks.pop(0)

        return self._build_state()

    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, dict]:
        """
        Execute one offloading decision and advance the simulation.

        Args:
            action: 0 = keep local, 1..num_servers = assign to server

        Returns:
            (next_state, reward, done, info)
        """
        assert 0 <= action <= self.num_servers, f"Invalid action {action}"

        # If no task is pending, advance simulation and get next task
        if self._current_task is None:
            for server in self.servers:
                server.step(self.time_step_ms)
            self.device.step(self.time_step_ms)
            self.channel.update()
            self._step_count += 1
            self._pending_tasks.extend(self.device.generate_tasks(self.time_step_ms))
            if self._pending_tasks:
                self._current_task = self._pending_tasks.pop(0)
            done = self._episode_done()
            return self._build_state(), 0.0, done, {"step": self._step_count, "action": action, "note": "no_task"}

        task = self._current_task

        # ── 1. Record queue state BEFORE action ───────────────────
        queue_before = sum(s.queue_length for s in self.servers)

        # ── 2. Execute offloading decision ────────────────────────
        transfer_time_ms = 0.0
        accepted = False

        if action == 0:
            # Keep local
            accepted = self.device.process_locally(task)
            transfer_time_ms = 0.0
        else:
            server = self.servers[action - 1]
            transfer_time_ms = self.channel.transfer_time_ms(task.size_kb)
            accepted = server.accept_task(task)

        if not accepted:
            # Queue full — task dropped, penalise heavily
            reward = -1000.0
        else:
            # ── 3. Advance simulation by one time step ─────────────
            completed_tasks = []
            for server in self.servers:
                completed_tasks.extend(server.step(self.time_step_ms))
            self.device.step(self.time_step_ms)
            self.channel.update()

            # ── 4. Compute reward ──────────────────────────────────
            queue_after = sum(s.queue_length for s in self.servers)
            delta_queue = queue_after - queue_before  # positive = congestion grew

            # Estimate latency for this task
            if action == 0:
                latency_ms = self.device.local_wait_ms + (task.cpu_demand_cycles / self.device.cpu_speed_ghz * 1000)
            else:
                server = self.servers[action - 1]
                latency_ms = transfer_time_ms + server.estimated_wait_ms

            energy_cost = 0.0 if action != 0 else 0.1  # local costs battery

            reward = (
                -self.w_latency * latency_ms
                - self.w_queue * max(0, delta_queue)
                - self.w_energy * energy_cost
            )
            reward = reward / 100.0  # normalise to reasonable scale

        self._episode_rewards.append(reward)
        self._step_count += 1

        # ── 5. Get next task ──────────────────────────────────────
        self._pending_tasks.extend(self.device.generate_tasks(self.time_step_ms))

        if self._pending_tasks:
            self._current_task = self._pending_tasks.pop(0)
        else:
            self._current_task = None  # rare: no new tasks this step

        done = self._episode_done()

        info = {
            "step": self._step_count,
            "action": action,
            "task_type": task.task_type,
            "accepted": accepted,
            "queue_lengths": [s.queue_length for s in self.servers],
            "total_completed": sum(s.tasks_completed for s in self.servers),
        }

        return self._build_state(), reward, done, info

    # ──────────────────────────────────────────────────────────────
    # State building
    # ──────────────────────────────────────────────────────────────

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
        return {
            "total_steps": self._step_count,
            "mean_reward": float(np.mean(self._episode_rewards)) if self._episode_rewards else 0.0,
            "total_reward": float(np.sum(self._episode_rewards)) if self._episode_rewards else 0.0,
            "server_stats": [s.get_state_dict() for s in self.servers],
            "device_stats": self.device.get_state_dict(),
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
