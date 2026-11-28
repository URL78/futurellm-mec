"""Episode instrumentation and structured Phase 3 result output.

The collector observes simulator events and resource snapshots. It does not
choose actions, alter state, consume simulator RNGs, or change rewards.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import platform
import sys
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


TASK_FIELDS = [
    "task_id", "arrival_time_ms", "decision_time_ms", "assigned_time_ms",
    "destination", "attempted_destination",
    "accepted", "outcome", "deadline_ms", "response_time_ms",
    "deadline_missed", "queue_wait_ms", "start_time_ms", "finish_time_ms",
    "cpu_demand_cycles", "input_size_kb", "priority", "task_type",
    "service_id", "instance_ids", "observation_timestamp_ms", "observed_metric",
    "observed_mcr_calls_per_second", "arrival_rate_calls_per_second",
    "source_observations", "decision_latency_ms", "llm_api_latency_ms",
]


def summarize_values(values: Iterable[float]) -> dict[str, Any]:
    """Summarize observations with NumPy's linear (Type 7) percentile method."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {
            "count": 0, "mean": None, "median_p50": None, "p90": None,
            "p95": None, "p99": None, "min": None, "max": None,
            "std_population": None,
        }
    return {
        "count": int(array.size),
        "mean": float(np.mean(array)),
        "median_p50": float(np.percentile(array, 50, method="linear")),
        "p90": float(np.percentile(array, 90, method="linear")),
        "p95": float(np.percentile(array, 95, method="linear")),
        "p99": float(np.percentile(array, 99, method="linear")),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "std_population": float(np.std(array, ddof=0)),
    }


def json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def create_run_directory(root: str | Path, experiment_id: str,
                         algorithm: str, trace: str,
                         load_level: str, seed: int) -> Path:
    """Create a unique run directory; refuse to overwrite prior results."""
    path = Path(root) / experiment_id / algorithm / trace / load_level / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def new_experiment_id(prefix: str = "run") -> str:
    return f"{prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')}"


def non_overwriting_path(path: str | Path, experiment_id: str) -> Path:
    """Return the requested path if free, otherwise a run-qualified sibling."""
    path = Path(path)
    if not path.exists():
        return path
    candidate = path.with_name(f"{path.stem}__{experiment_id}{path.suffix}")
    index = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}__{experiment_id}_{index}{path.suffix}")
        index += 1
    return candidate


def episode_output_directory(root: str | Path, experiment_id: str,
                             algorithm: str, trace: str, load_level: str,
                             seed: int, episode: int) -> Path:
    safe = lambda value: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_") or "unknown"
    path = (Path(root) / safe(experiment_id) / safe(algorithm) / safe(trace)
            / safe(load_level) / f"seed_{seed}" / f"episode_{episode:03d}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_run_metadata(env, algorithm: str, episode: int, seed: int,
                       load_target: float | None = None) -> dict:
    replay = getattr(env, "_trace_replay", None)
    schedule = replay.schedule if replay is not None else None
    trace_metadata = json.loads(schedule.metadata_json) if schedule is not None else {}
    return {
        "algorithm": algorithm,
        "episode": episode,
        "environment_seed": seed,
        "trace": trace_metadata,
        "load_target": load_target,
        "simulation_time_step_ms": env.time_step_ms,
        "arrival_horizon_ms": schedule.end_ms if schedule else env.episode_length * env.time_step_ms,
        "drain_timeout_ms": env.drain_timeout_ms,
        "scheduled_tasks": len(schedule.events) if schedule else None,
        "schedule_sha256": schedule_fingerprint(schedule) if schedule is not None else None,
        "server_configuration": [
            {"server_id": s.server_id, "cpu_speed_ghz": s.cpu_speed_ghz,
             "capacity_tasks_per_sec_configured": s.capacity_tasks_per_sec,
             "queue_limit": s.max_queue_length}
            for s in env.servers
        ],
        "mobile_configuration": {
            "device_id": env.device.device_id,
            "cpu_speed_ghz": env.device.cpu_speed_ghz,
            "battery_capacity_mah": env.device.battery_capacity_mah,
        },
        "software": {"python": sys.version.split()[0], "numpy": np.__version__},
    }


def schedule_fingerprint(schedule) -> str:
    """Hash the immutable schedule contents in deterministic event order."""
    digest = hashlib.sha256()
    digest.update(schedule.metadata_json.encode("utf-8"))
    for event in schedule.events:
        payload = asdict(event) if is_dataclass(event) else event
        digest.update(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def trace_load_label(env, fallback_target: float | None = None) -> str:
    replay = getattr(env, "_trace_replay", None)
    if replay is None:
        return "synthetic"
    metadata = json.loads(replay.schedule.metadata_json)
    target = metadata.get("target_load_fraction_at_trace_median", fallback_target)
    if target is not None:
        return f"load_{float(target):.2f}"
    return f"kappa_{float(metadata['kappa']):g}"


class EpisodeMetricsCollector:
    """Collect task events, queue snapshots and busy-time counters for an episode."""

    def __init__(self, output_dir: str | Path, env, metadata: dict,
                 save_task_metrics: bool = True):
        self.output_dir = Path(output_dir)
        self.env = env
        self.metadata = dict(metadata)
        self.save_task_metrics = save_task_metrics
        self.resource_names = ["local"] + [f"edge_{s.server_id}" for s in env.servers]
        self.tasks: dict[int, dict[str, Any]] = {}
        self.decision_latencies_ms: list[float] = []
        self.llm_api_latencies_ms: list[float] = []
        self.queue_area_task_ms: dict[str, float] = {r: 0.0 for r in self.resource_names}
        self.queue_max: dict[str, int] = {r: 0 for r in self.resource_names}
        self.queue_observation_ms = 0.0
        self.busy_ms_arrival: dict[str, float] = {r: 0.0 for r in self.resource_names}
        self.busy_ms_total: dict[str, float] = {r: 0.0 for r in self.resource_names}
        self.queue_full_rejections: dict[str, int] = {r: 0 for r in self.resource_names}
        self.started_waits: dict[str, list[float]] = {r: [] for r in self.resource_names}
        self.step_count = 0
        self.previous_time_ms = float(env.device.current_time_ms)
        replay = getattr(env, "_trace_replay", None)
        self.arrival_start_ms = float(replay.schedule.start_ms) if replay is not None else 0.0
        self.arrival_end_ms = float(env._trace_end_ms or env.episode_length * env.time_step_ms)
        self.arrival_horizon_ms = max(0.0, self.arrival_end_ms - self.arrival_start_ms)
        self._timeseries_file = (self.output_dir / "timeseries_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        )
        self._timeseries_writer = csv.DictWriter(
            self._timeseries_file, fieldnames=self._timeseries_fields()
        )
        self._timeseries_writer.writeheader()
        self.metadata.update({
            "status": "running",
            "instrumentation_schema": "phase3-v1",
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "percentile_convention": "NumPy linear percentile (Hyndman-Fan Type 7)",
            "queue_average_method": "right-endpoint discrete snapshot, time-weighted rectangle rule",
            "cpu_utilization_method": "busy simulated CPU time divided by observation-window simulated time",
        })
        self._write_json(self.output_dir / "run_metadata.json", self.metadata)

    def _timeseries_fields(self) -> list[str]:
        fields = ["simulation_time_ms", "phase", "step_duration_ms"]
        for resource in self.resource_names:
            fields.extend([
                f"{resource}_pre_service_waiting_queue", f"{resource}_waiting_queue",
                f"{resource}_in_service",
                f"{resource}_busy_time_step_ms",
            ])
        return fields

    @staticmethod
    def _destination(action: int | None) -> str | None:
        if action is None:
            return None
        return "local" if action == 0 else f"edge_{action}"

    def record_step(self, info: dict, decision_latency_ms: float | None = None,
                    llm_api_latency_ms: float | None = None) -> None:
        """Record one already-executed environment step and its measured policy time."""
        self.step_count += 1
        if decision_latency_ms is not None:
            self.decision_latencies_ms.append(float(decision_latency_ms))
        if llm_api_latency_ms is not None:
            self.llm_api_latencies_ms.append(float(llm_api_latency_ms))

        for event in info.get("arrived_task_metrics", []):
            task_id = int(event["task_id"])
            self.tasks.setdefault(task_id, {
                **event,
                "arrival_time_ms": event.get("arrival_time_ms"),
                "accepted": None,
                "destination": None,
                "attempted_destination": None,
                "assigned_time_ms": None,
                "outcome": None,
                "response_time_ms": None,
                "deadline_missed": None,
                "queue_wait_ms": None,
                "start_time_ms": None,
                "finish_time_ms": None,
                "decision_latency_ms": None,
                "llm_api_latency_ms": None,
            })

        task_id = info.get("task_id")
        if task_id is not None:
            task = self.tasks.get(int(task_id))
            if task is not None:
                target = self._destination(info.get("action"))
                task["attempted_destination"] = target
                task["decision_time_ms"] = self.previous_time_ms
                task["accepted"] = bool(info.get("accepted"))
                task["destination"] = target if info.get("accepted") else None
                if info.get("accepted"):
                    task["assigned_time_ms"] = self.previous_time_ms
                task["decision_latency_ms"] = decision_latency_ms
                task["llm_api_latency_ms"] = llm_api_latency_ms
                if info.get("accepted") is False and target is not None:
                    self.queue_full_rejections[target] += 1

        for event in info.get("completed_task_metrics", []):
            item = dict(event)
            task = self.tasks.get(int(item["task_id"]))
            if task is not None:
                task.update({
                    "outcome": "completed_late" if item["deadline_missed"] else "completed_on_time",
                    "response_time_ms": item["response_time_ms"],
                    "deadline_missed": bool(item["deadline_missed"]),
                    "start_time_ms": item["start_time_ms"],
                    "finish_time_ms": item["finish_time_ms"],
                })
                destination = task.get("destination")
                if destination is not None:
                    wait_ms = max(0.0, float(item["start_time_ms"])
                                  - float(item["assigned_time_ms"]))
                    task["queue_wait_ms"] = wait_ms
                    self.started_waits[destination].append(wait_ms)

        for event in info.get("expired_task_metrics", []):
            item = dict(event)
            task = self.tasks.get(int(item["task_id"]))
            if task is not None:
                task.update({"outcome": "expired_while_waiting", "deadline_missed": True,
                             "queue_wait_ms": item["waiting_time_ms"]})
                destination = task.get("destination")
                if destination is not None:
                    self.started_waits[destination].append(float(item["waiting_time_ms"]))

        now = float(info["simulation_time_ms"])
        dt_ms = max(0.0, now - self.previous_time_ms)
        resources = [self.env.device] + list(self.env.servers)
        queue_at_start = info.get("resource_queue_lengths_at_service_start", {})
        snapshot: dict[str, Any] = {
            "simulation_time_ms": now,
            "phase": info.get("phase"),
            "step_duration_ms": dt_ms,
        }
        for resource, name in zip(resources, self.resource_names):
            if name == "local":
                queue = len(resource.local_queue)
                active = int(resource.current_local_task is not None)
            else:
                queue = len(resource.queue)
                active = int(resource.current_task is not None)
            busy = float(resource.busy_time_last_step_ms)
            queue_area = float(resource.queue_area_last_step_task_ms)
            self.queue_area_task_ms[name] += queue_area
            self.queue_max[name] = max(self.queue_max[name], queue,
                                       int(queue_at_start.get(name, queue)))
            self.busy_ms_total[name] += busy
            # Trace replay steps are clipped at the arrival boundary, so no step
            # straddles it; <= assigns the final arrival interval to the horizon.
            if now <= self.arrival_end_ms + 1e-9:
                self.busy_ms_arrival[name] += busy
            snapshot[f"{name}_waiting_queue"] = queue
            snapshot[f"{name}_pre_service_waiting_queue"] = int(queue_at_start.get(name, queue))
            snapshot[f"{name}_in_service"] = active
            snapshot[f"{name}_busy_time_step_ms"] = busy
        self.queue_observation_ms += dt_ms
        self._timeseries_writer.writerow(snapshot)
        self.previous_time_ms = now

    def finalize(self, episode_stats: dict) -> dict:
        life = episode_stats["lifecycle"]
        arrived_ids = set(self.tasks)
        categories = {
            "completed_on_time": set(life["completed_before_deadline_task_ids"]),
            "completed_late": set(life["completed_after_deadline_task_ids"]),
            "expired_while_waiting": set(life["expired_task_ids"]),
            "rejected": set(life["rejected_task_ids"]),
            "residual_waiting": set(life["residual_waiting_task_ids"]),
            "residual_in_service": set(life["residual_in_service_task_ids"]),
        }
        for category, ids in categories.items():
            for task_id in ids:
                if task_id in self.tasks and self.tasks[task_id]["outcome"] is None:
                    self.tasks[task_id]["outcome"] = category
        deadline_miss_ids = set(life["deadline_missed_task_ids"])
        for task_id, task in self.tasks.items():
            task["deadline_missed"] = task_id in deadline_miss_ids
        self._timeseries_file.close()

        task_fieldnames = TASK_FIELDS
        if self.save_task_metrics:
            with (self.output_dir / "task_metrics.csv").open(
                    "w", newline="", encoding="utf-8") as task_file:
                writer = csv.DictWriter(task_file, fieldnames=task_fieldnames)
                writer.writeheader()
                for task_id in sorted(self.tasks):
                    item = self.tasks[task_id]
                    row = {name: item.get(name) for name in task_fieldnames}
                    for field in ("instance_ids", "source_observations"):
                        value = item.get(field)
                        row[field] = json.dumps(value, separators=(",", ":")) if value is not None else ""
                    writer.writerow(row)

        latency_by_resource: dict[str, list[float]] = {r: [] for r in self.resource_names}
        on_time_by_resource: dict[str, int] = {r: 0 for r in self.resource_names}
        late_by_resource: dict[str, int] = {r: 0 for r in self.resource_names}
        for task in self.tasks.values():
            destination = task.get("destination")
            if destination in latency_by_resource and task.get("response_time_ms") is not None:
                latency_by_resource[destination].append(float(task["response_time_ms"]))
                if task.get("deadline_missed"):
                    late_by_resource[destination] += 1
                else:
                    on_time_by_resource[destination] += 1

        arrival_seconds = self.arrival_horizon_ms / 1000.0
        total_seconds = max(0.0, float(life["simulation_time_ms"]) / 1000.0)
        arrived = int(life["arrived_tasks"])
        completed = int(life["completed_tasks"])
        rejected = int(life["rejected_tasks"])
        expired = int(life["expired_while_waiting_tasks"])
        deadline_misses = int(life["deadline_missed_tasks"])
        task_completion_rows = sum(
            task.get("response_time_ms") is not None for task in self.tasks.values()
        )
        task_terminal_rows = sum(task.get("outcome") is not None for task in self.tasks.values())
        resources_summary = []
        for name in self.resource_names:
            busy_arrival = self.busy_ms_arrival[name]
            busy_total = self.busy_ms_total[name]
            observation_ms = float(life["simulation_time_ms"])
            row = {
                "resource": name,
                "average_waiting_queue_length": (
                    self.queue_area_task_ms[name] / self.queue_observation_ms
                    if self.queue_observation_ms else 0.0
                ),
                "maximum_waiting_queue_length": self.queue_max[name],
                "average_queue_wait_ms": (float(np.mean(self.started_waits[name]))
                                           if self.started_waits[name] else None),
                "maximum_queue_wait_ms": (max(self.started_waits[name])
                                           if self.started_waits[name] else None),
                "queue_wait_observations": len(self.started_waits[name]),
                "queue_full_rejections": self.queue_full_rejections[name],
                "completed_on_time": on_time_by_resource[name],
                "completed_late": late_by_resource[name],
                "response_time": summarize_values(latency_by_resource[name]),
                "cpu_busy_time_arrival_ms": busy_arrival,
                "cpu_utilization_arrival": (
                    busy_arrival / self.arrival_horizon_ms if self.arrival_horizon_ms else None
                ),
                "cpu_busy_time_total_ms": busy_total,
                "cpu_utilization_total": busy_total / observation_ms if observation_ms else None,
            }
            resources_summary.append(row)

        total_response = [float(t["response_time_ms"]) for t in self.tasks.values()
                          if t.get("response_time_ms") is not None]
        decision_stats = summarize_values(self.decision_latencies_ms)
        llm_api_stats = summarize_values(self.llm_api_latencies_ms)
        summary = {
            "schema_version": "phase3-v1",
            "counts": {
                "scheduled_tasks": int(life["scheduled_tasks"]),
                "simulation_steps": self.step_count,
                "arrived_tasks": arrived,
                "completed_tasks": completed,
                "completed_on_time_tasks": int(life["completed_before_deadline_tasks"]),
                "completed_late_tasks": int(life["completed_after_deadline_tasks"]),
                "expired_while_waiting_tasks": expired,
                "rejected_tasks": rejected,
                "residual_waiting_tasks": int(life["residual_waiting_after_drain_timeout"]),
                "residual_in_service_tasks": int(life["residual_in_service_after_drain_timeout"]),
                "deadline_missed_tasks": deadline_misses,
                "accounting_consistent": bool(life["accounting_consistent"]),
                "task_rows": len(self.tasks),
                "task_rows_match_arrivals": len(self.tasks) == arrived,
                "task_completion_rows": task_completion_rows,
                "task_completion_rows_match_count": task_completion_rows == completed,
                "task_terminal_rows_match_arrivals": task_terminal_rows == arrived,
            },
            "latency_all_completed_ms": summarize_values(total_response),
            "deadline": {
                "miss_ratio_denominator": "arrived_tasks",
                "deadline_miss_ratio": deadline_misses / arrived if arrived else None,
                "rejection_ratio_denominator": "arrived_tasks",
                "rejection_ratio": rejected / arrived if arrived else None,
            },
            "throughput": {
                "arrival_horizon_seconds": arrival_seconds,
                "total_simulation_seconds_including_drain": total_seconds,
                "primary_denominator": "arrival_horizon_seconds",
                "completed_per_second_arrival_horizon": completed / arrival_seconds if arrival_seconds else None,
                "completed_per_minute_arrival_horizon": completed * 60.0 / arrival_seconds if arrival_seconds else None,
                "arrived_per_second_arrival_horizon": arrived / arrival_seconds if arrival_seconds else None,
                "rejected_per_second_arrival_horizon": rejected / arrival_seconds if arrival_seconds else None,
                "expired_per_second_arrival_horizon": expired / arrival_seconds if arrival_seconds else None,
                "completed_per_second_total_simulation": completed / total_seconds if total_seconds else None,
            },
            "decision_wall_latency_ms": decision_stats,
            "llm_api_latency_ms": llm_api_stats,
            "resources": resources_summary,
            "energy": {
                "mobile_execution_energy": None,
                "edge_execution_energy_by_server": None,
                "communication_energy": None,
                "total_system_energy": None,
                "status": (
                    "Unavailable as a defensible physical-energy metric. The existing mobile model "
                    "uses a hard-coded 800 mW estimate and an internally inconsistent mWh-to-mAh "
                    "conversion; edge and communication power models are absent."
                ),
                "legacy_mobile_model_output": float(self.env.device.total_energy_mah),
                "legacy_output_unit_warning": "Existing model label is mAh; conversion is not physically consistent; do not compare as energy.",
            },
            "queue_sampling": {
                "sample_count": self.step_count,
                "time_weighted_observation_ms": self.queue_observation_ms,
                "snapshot_convention": "time-series rows contain pre-service and post-step queue snapshots; time-weighted average integrates queue length over each resource's discrete execution segments",
            },
            "lifecycle": {key: value for key, value in life.items()
                          if key not in ("server_stats", "device_stats")},
        }
        resource_fields = [
            "resource", "average_waiting_queue_length", "maximum_waiting_queue_length",
            "average_queue_wait_ms", "maximum_queue_wait_ms", "queue_wait_observations",
            "queue_full_rejections", "completed_on_time", "completed_late",
            "cpu_busy_time_arrival_ms", "cpu_utilization_arrival",
            "cpu_busy_time_total_ms", "cpu_utilization_total",
            "response_count", "response_mean_ms", "response_p50_ms", "response_p90_ms",
            "response_p95_ms", "response_p99_ms", "response_min_ms", "response_max_ms",
            "response_std_population_ms",
        ]
        with (self.output_dir / "resource_metrics.csv").open(
                "w", newline="", encoding="utf-8") as resource_file:
            writer = csv.DictWriter(resource_file, fieldnames=resource_fields)
            writer.writeheader()
            for resource in resources_summary:
                latency = resource.pop("response_time")
                writer.writerow({
                    **resource,
                    "response_count": latency["count"],
                    "response_mean_ms": latency["mean"],
                    "response_p50_ms": latency["median_p50"],
                    "response_p90_ms": latency["p90"],
                    "response_p95_ms": latency["p95"],
                    "response_p99_ms": latency["p99"],
                    "response_min_ms": latency["min"],
                    "response_max_ms": latency["max"],
                    "response_std_population_ms": latency["std_population"],
                })
        # Restore nested summaries after writing the flat resource CSV.
        for resource in resources_summary:
            values = latency_by_resource[resource["resource"]]
            resource["response_time"] = summarize_values(values)

        self.metadata.update({"status": "completed", "actual_steps": self.step_count,
                              "actual_arrived_tasks": arrived,
                              "actual_completed_tasks": completed})
        self._write_json(self.output_dir / "run_metadata.json", self.metadata)
        self._write_json(self.output_dir / "episode_summary.json", summary)
        return summary

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        with path.open("w", encoding="utf-8") as output:
            json.dump(json_safe(value), output, indent=2, sort_keys=True, allow_nan=False)
            output.write("\n")
