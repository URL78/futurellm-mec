"""Build deterministic synthetic MEC tasks from Alibaba MSRTQps observations.

One sampled RPC arrival is represented as one synthetic MEC task. Task CPU demand,
payload size, deadline, priority, and type come from simulator configuration; none
of these attributes is observed in the Alibaba trace.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from simulator.edge_server import Task
from simulator.task_generator import DEFAULT_TYPE_DIST, TASK_TYPES


METRIC = "providerRPC_MCR"
BUCKET_MS = 60_000
EXPECTED_COLUMNS = ["timestamp", "msname", "msinstanceid", "metric", "value"]
INTERPRETATIONS = {
    "instance_independent": (
        "Assumes each instance row is a disjoint rate stream; cross-container "
        "semantics are undocumented."
    ),
    "service_sum": (
        "Sums observed instance values per service/timestamp; assumes disjoint "
        "instance rates and may double-count if rows repeat a service-level rate."
    ),
    "service_mean": (
        "Averages observed instance values per service/timestamp; represents a "
        "mean of observed rows, not a documented service total."
    ),
}
TASK_CONFIG = {
    "source": "simulator.task_generator.TASK_TYPES and DEFAULT_TYPE_DIST",
    "base_cpu_demand_billion_cycles": 0.5,
    "cpu_jitter_uniform": [0.8, 1.2],
    "task_type_probabilities": dict(DEFAULT_TYPE_DIST),
    "task_types": TASK_TYPES,
    "attributes_are_simulated_not_observed": [
        "cpu_demand_cycles", "size_kb", "deadline_ms", "priority", "task_type"
    ],
}


@dataclass(frozen=True, order=True)
class TraceObservation:
    timestamp_ms: int
    service_id: str
    instance_id: str
    metric: str
    value: float


@dataclass(frozen=True)
class ScheduledTask:
    task_id: int
    size_kb: float
    cpu_demand_cycles: float
    deadline_ms: float
    task_type: str
    priority: int
    arrival_time: float
    service_id: str
    instance_ids: tuple[str, ...]
    observation_timestamp_ms: int
    arrival_rate_calls_per_second: float
    observed_mcr_calls_per_second: Optional[float]
    source_observations: tuple[tuple[str, float], ...]
    metric: str = METRIC

    def as_task(self) -> Task:
        return Task(
            task_id=self.task_id,
            size_kb=self.size_kb,
            cpu_demand_cycles=self.cpu_demand_cycles,
            deadline_ms=self.deadline_ms,
            task_type=self.task_type,
            priority=self.priority,
            arrival_time=self.arrival_time,
            service_id=self.service_id,
            instance_ids=self.instance_ids,
            observation_timestamp_ms=self.observation_timestamp_ms,
            observed_metric=self.metric,
            arrival_rate_calls_per_second=self.arrival_rate_calls_per_second,
            observed_mcr_calls_per_second=self.observed_mcr_calls_per_second,
            source_observations=self.source_observations,
        )


@dataclass(frozen=True)
class WorkloadSchedule:
    events: tuple[ScheduledTask, ...]
    observations: tuple[TraceObservation, ...]
    start_ms: int
    end_ms: int
    interval_ms: float
    metadata_json: str


class ScheduleReplay:
    """Independent cursor over a shared immutable schedule."""

    def __init__(self, schedule: WorkloadSchedule):
        self.schedule = schedule
        self._index = 0

    def reset(self):
        self._index = 0

    def generate_batch(self, current_time_ms: float, dt_ms: float) -> list[Task]:
        end_ms = current_time_ms + dt_ms
        if current_time_ms < self.schedule.start_ms or end_ms > self.schedule.end_ms + 1e-9:
            raise ValueError(
                f"Requested interval [{current_time_ms}, {end_ms}] exceeds trace "
                f"[{self.schedule.start_ms}, {self.schedule.end_ms}]"
            )
        events = self.schedule.events
        if self._index < len(events) and events[self._index].arrival_time < current_time_ms:
            raise ValueError("Replay skipped scheduled arrivals before the requested interval")
        batch = []
        while self._index < len(events) and events[self._index].arrival_time < end_ms:
            batch.append(events[self._index].as_task())
            self._index += 1
        return batch


class TracePlayer:
    """Validate instance-preserving observations and pre-generate synthetic tasks."""

    def __init__(
        self,
        csv_path: str,
        interval_ms: float = 10.0,
        workload_seed: int = 42,
        simulation_seed: int = 42,
        arrival_model: str = "poisson",
        interpretation_mode: str = "instance_independent",
        task_attribute_seed: Optional[int] = None,
    ):
        if interval_ms <= 0:
            raise ValueError("interval_ms must be positive")
        if arrival_model != "poisson":
            raise ValueError("Only the explicitly assumed Poisson arrival model is supported")
        if interpretation_mode not in INTERPRETATIONS:
            raise ValueError(
                f"interpretation_mode must be one of {sorted(INTERPRETATIONS)}"
            )
        self.csv_path = Path(csv_path)
        self.interval_ms = float(interval_ms)
        self.workload_seed = int(workload_seed)
        self.simulation_seed = int(simulation_seed)
        self.arrival_model = arrival_model
        self.interpretation_mode = interpretation_mode
        self.task_attribute_seed = int(
            task_attribute_seed if task_attribute_seed is not None else workload_seed + 1
        )
        self.observations: tuple[TraceObservation, ...] = ()
        self.schedule: Optional[WorkloadSchedule] = None

    def load(self, verbose: bool = True) -> "TracePlayer":
        if not self.csv_path.is_file():
            raise FileNotFoundError(self.csv_path)
        raw = pd.read_csv(
            self.csv_path,
            dtype={"msname": "string", "msinstanceid": "string", "metric": "string"},
        )
        if raw.columns.tolist() != EXPECTED_COLUMNS:
            raise ValueError(f"Expected columns {EXPECTED_COLUMNS}, got {raw.columns.tolist()}")
        provider = raw.loc[raw["metric"] == METRIC, EXPECTED_COLUMNS].copy()
        if provider.empty:
            raise ValueError(f"No {METRIC} observations in {self.csv_path.name}")

        provider["timestamp"] = pd.to_numeric(provider["timestamp"], errors="raise")
        timestamp_values = provider["timestamp"].to_numpy(dtype="float64")
        if not np.isfinite(timestamp_values).all() or provider["timestamp"].isna().any() or (
            provider["timestamp"] % 1 != 0
        ).any():
            raise ValueError("Selected timestamps must be finite integer milliseconds")
        provider["timestamp"] = provider["timestamp"].astype("int64")
        provider["value"] = pd.to_numeric(provider["value"], errors="raise").astype("float64")
        if provider[["timestamp", "msname", "msinstanceid", "metric", "value"]].isna().any().any():
            raise ValueError("Selected trace observations contain missing fields")
        if (provider["msname"].str.strip() == "").any() or (
            provider["msinstanceid"].str.strip() == ""
        ).any():
            raise ValueError("Selected service and instance IDs must be non-empty")
        if not np.isfinite(provider["value"].to_numpy()).all() or (provider["value"] < 0).any():
            raise ValueError("MCR observations must be finite and non-negative")
        duplicate_key = ["timestamp", "msname", "msinstanceid", "metric"]
        if provider.duplicated(duplicate_key).any():
            raise ValueError("Duplicate service/instance/timestamp/metric observations found")

        # Canonical ordering ensures CSV row order cannot change RNG consumption.
        provider.sort_values(duplicate_key, kind="mergesort", inplace=True)
        observations = tuple(
            TraceObservation(
                timestamp_ms=int(row.timestamp),
                service_id=str(row.msname),
                instance_id=str(row.msinstanceid),
                metric=str(row.metric),
                value=float(row.value),
            )
            for row in provider.itertuples(index=False)
        )
        timestamps = sorted({item.timestamp_ms for item in observations})
        gaps = [(left, right) for left, right in zip(timestamps, timestamps[1:])
                if right - left != BUCKET_MS]
        if gaps:
            raise ValueError(f"Missing or irregular global trace buckets: {gaps[:10]}")
        expected_timestamps = set(timestamps)
        by_service: dict[str, set[int]] = {}
        for item in observations:
            by_service.setdefault(item.service_id, set()).add(item.timestamp_ms)
        incomplete = {
            service: sorted(expected_timestamps - service_times)
            for service, service_times in by_service.items()
            if service_times != expected_timestamps
        }
        if incomplete:
            raise ValueError(
                "Missing service/timestamp observations; values are not treated as zero: "
                f"{list(incomplete.items())[:5]}"
            )

        self.observations = observations
        self.schedule = self._generate_schedule(observations, timestamps)
        if verbose:
            print(f"TracePlayer: {len(observations):,} {METRIC} observations, "
                  f"{len(self.schedule.events):,} simulated tasks "
                  f"({self.interpretation_mode})")
        return self

    def replay(self) -> ScheduleReplay:
        if self.schedule is None:
            raise RuntimeError("Call load() before replay()")
        return ScheduleReplay(self.schedule)

    def _rate_streams(self, observations):
        """Return sorted rates while retaining their source instance observations."""
        grouped: dict[tuple[int, str], list[TraceObservation]] = {}
        for observation in observations:
            grouped.setdefault((observation.timestamp_ms, observation.service_id), []).append(observation)
        streams = []
        for (timestamp, service), rows in sorted(grouped.items()):
            rows.sort(key=lambda row: row.instance_id)
            if self.interpretation_mode == "instance_independent":
                for row in rows:
                    streams.append((timestamp, service, (row.instance_id,), row.value,
                                    ((row.instance_id, row.value),)))
            else:
                values = [row.value for row in rows]
                rate = sum(values) if self.interpretation_mode == "service_sum" else sum(values) / len(values)
                streams.append((timestamp, service, tuple(row.instance_id for row in rows), rate,
                                tuple((row.instance_id, row.value) for row in rows)))
        return streams

    def _generate_schedule(self, observations, timestamps) -> WorkloadSchedule:
        source_start_ms = int(timestamps[0])
        start_ms = 0
        end_ms = int(timestamps[-1] - source_start_ms + BUCKET_MS)
        rates_by_timestamp: dict[int, list[tuple]] = {}
        for stream in self._rate_streams(observations):
            rates_by_timestamp.setdefault(stream[0], []).append(stream)
        for rows in rates_by_timestamp.values():
            rows.sort(key=lambda row: (row[1], row[2]))

        arrival_rng = np.random.default_rng(self.workload_seed)
        attribute_rng = np.random.default_rng(self.task_attribute_seed)
        task_types = list(DEFAULT_TYPE_DIST)
        type_weights = [DEFAULT_TYPE_DIST[name] for name in task_types]
        events = []
        task_id = 0
        for source_timestamp in timestamps:
            rows = rates_by_timestamp.get(int(source_timestamp))
            if not rows:
                raise ValueError(f"Missing providerRPC_MCR bucket at {source_timestamp} ms")
            bucket_start_ms = int(source_timestamp) - source_start_ms
            for _, service_id, instance_ids, observed_rate, source_observations in rows:
                expected = self.expected_arrivals(observed_rate, BUCKET_MS)
                count = int(arrival_rng.poisson(expected))
                for _ in range(count):
                    arrival_time = bucket_start_ms + arrival_rng.uniform(0.0, BUCKET_MS)
                    task_type = str(attribute_rng.choice(task_types, p=type_weights))
                    spec = TASK_TYPES[task_type]
                    size_kb = attribute_rng.uniform(*spec["size_range_kb"])
                    deadline_ms = attribute_rng.uniform(*spec["deadline_range_ms"])
                    cpu_demand = 0.5 * spec["cpu_demand_factor"] * attribute_rng.uniform(0.8, 1.2)
                    task_id += 1
                    events.append(ScheduledTask(
                        task_id=task_id,
                        size_kb=round(size_kb, 2),
                        cpu_demand_cycles=round(cpu_demand, 4),
                        deadline_ms=round(deadline_ms, 2),
                        task_type=task_type,
                        priority=spec["priority"],
                        arrival_time=round(arrival_time, 6),
                        service_id=service_id,
                        instance_ids=instance_ids,
                        observation_timestamp_ms=source_timestamp,
                        arrival_rate_calls_per_second=observed_rate,
                        observed_mcr_calls_per_second=(
                            source_observations[0][1] if len(source_observations) == 1 else None
                        ),
                        source_observations=source_observations,
                    ))
        events.sort(key=lambda event: (event.arrival_time, event.task_id))
        metadata = {
            "input_filename": self.csv_path.name,
            "input_path": str(self.csv_path),
            "input_sha256": self._sha256(self.csv_path),
            "selected_metric": METRIC,
            "selected_services": sorted({item.service_id for item in observations}),
            "selected_service_instance_count": len(
                {(item.service_id, item.instance_id) for item in observations}
            ),
            "source_timestamp_range_ms": [int(timestamps[0]), int(timestamps[-1])],
            "simulation_time_range_ms": [start_ms, end_ms],
            "arrival_model": (
                "Poisson per 60-second source bucket; expected arrivals = "
                "rate_per_second * bucket_ms / 1000; event times uniform within bucket, "
                "equivalent to sampling the homogeneous Poisson process at the simulation interval"
            ),
            "interpretation_mode": self.interpretation_mode,
            "interpretation_assumption": INTERPRETATIONS[self.interpretation_mode],
            "simulation_interval_ms": self.interval_ms,
            "task_generation_configuration": TASK_CONFIG,
            "one_sampled_rpc_arrival_is_one_synthetic_mec_task": True,
            "service_and_instance_ids_are_provenance_only": True,
            "Alibaba_containers_mapped_to_simulator_entities": False,
            "workload_seed": self.workload_seed,
            "task_attribute_seed": self.task_attribute_seed,
            "simulation_seed": self.simulation_seed,
            "missing_bucket_policy": "fail on missing global or service/timestamp bucket; no zero fill or interpolation",
            "instance_observation_policy": (
                "Use only instance rows present in each source bucket; absent instance rows are "
                "not interpolated or explicitly zero-filled"
            ),
            "trace_end_policy": "stop at end; no wrap",
            "raw_observation_count": len(observations),
            "generated_task_count": len(events),
        }
        return WorkloadSchedule(
            events=tuple(events), observations=tuple(observations),
            start_ms=start_ms, end_ms=end_ms, interval_ms=self.interval_ms,
            metadata_json=json.dumps(metadata, sort_keys=True),
        )

    @staticmethod
    def expected_arrivals(observed_mcr: float, interval_ms: float) -> float:
        return observed_mcr * interval_ms / 1000.0

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
