"""
simulator/trace_player.py
==========================
TracePlayer — replaces TaskGenerator's fake Poisson arrivals with
real Alibaba v2021 microservice traffic patterns.

Accepts TWO input modes:
  Mode A — filtered CSV (recommended, fast):
      TracePlayer(csv_path=r"E:/futurellm-mec/data/alibaba_v2021/filtered/msrtqps_filtered.csv")

  Mode B — raw CSV folder (slow, needs raw files):
      TracePlayer(data_dir=r"E:/futurellm-mec/data/alibaba_v2021/data/MSRTQps")

Column reference (from inspection of actual data):
  timestamp  → ms from trace start (0 to 1,740,000 per file)
  msname     → hashed microservice ID
  metric     → HTTP_MCR, HTTP_RT, consumerRPC_MCR, consumerRPC_RT, etc.
  value      → numeric measurement

MCR metrics → task arrival rate (calls/sec)
RT  metrics → task deadline/latency target (ms)

Drop-in replacement for TaskGenerator:
  Same API: generate_batch(current_time_ms, dt_ms) → List[Task]
"""

from __future__ import annotations
import os
import random
import math
import pandas as pd
import numpy as np
from typing import List, Optional
from simulator.edge_server import Task

MCR_METRICS = {"HTTP_MCR", "consumerRPC_MCR", "providerRPC_MCR", "consumerMQ_MCR"}
RT_METRICS  = {"HTTP_RT",  "consumerRPC_RT",  "providerRPC_RT",  "consumerMQ_RT"}

NUM_SERVICES_TO_SAMPLE = 50
BUCKET_MS = 60_000   # 1 minute buckets — smooths per-row noise


class TracePlayer:
    """
    Replays Alibaba v2021 MSRTQps trace as a task arrival stream.

    Quickstart:
        player = TracePlayer(csv_path=r"E:/futurellm-mec/data/alibaba_v2021/filtered/msrtqps_filtered.csv")
        player.load()
        tasks = player.generate_batch(current_time_ms=0.0, dt_ms=10.0)
    """

    def __init__(
        self,
        csv_path: Optional[str] = None,      # Mode A: pre-filtered CSV
        data_dir: Optional[str] = None,      # Mode B: raw folder
        num_services: int = NUM_SERVICES_TO_SAMPLE,
        max_files: int = 3,                  # only used in Mode B
        seed: int = 42,
        fallback_arrival_rate: float = 5.0,
    ):
        self.csv_path  = csv_path
        self.data_dir  = data_dir
        self.num_services = num_services
        self.max_files = max_files
        self.seed      = seed
        self.fallback_arrival_rate = fallback_arrival_rate

        if csv_path is None and data_dir is None:
            raise ValueError("Provide either csv_path (filtered CSV) or data_dir (raw folder)")

        self._rng     = random.Random(seed)
        self._trace: Optional[pd.DataFrame] = None
        self._services: List[str] = []
        self._max_trace_ms: float = 0.0
        self._task_counter: int   = 0
        self._sim_time_ms: float  = 0.0

    # ──────────────────────────────────────────────────────────────
    # Loading
    # ──────────────────────────────────────────────────────────────

    def load(self, verbose: bool = True) -> "TracePlayer":
        """Load and preprocess trace. Call once before simulation."""
        if self.csv_path is not None:
            self._load_from_filtered_csv(verbose)
        else:
            self._load_from_raw_dir(verbose)
        return self

    def _load_from_filtered_csv(self, verbose: bool):
        """
        Mode A: load from pre-filtered CSV.
        Fast (~2-5 seconds). This is the recommended path.
        The filtered CSV already has columns: timestamp, msname, metric, value
        """
        if verbose:
            print(f"TracePlayer: loading filtered CSV...")
            print(f"  Path: {self.csv_path}")

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Filtered CSV not found: {self.csv_path}")

        raw = pd.read_csv(
            self.csv_path,
            dtype={"timestamp": "int32", "value": "float32"},
        )

        if verbose:
            print(f"  Loaded {len(raw):,} rows")
            print(f"  Columns: {raw.columns.tolist()}")
            print(f"  Metrics: {raw['metric'].unique().tolist()}")

        self._build_trace(raw, verbose)

    def _load_from_raw_dir(self, verbose: bool):
        """Mode B: load from raw MSRTQps CSV folder. Slower (~30-60s)."""
        if verbose:
            print(f"TracePlayer: loading from raw directory...")

        all_files = sorted([
            f for f in os.listdir(self.data_dir)
            if f.startswith("MSRTQps_") and f.endswith(".csv")
        ])
        files_to_load = all_files[:self.max_files]

        if not files_to_load:
            raise FileNotFoundError(f"No MSRTQps_*.csv files in {self.data_dir}")

        chunks = []
        for fname in files_to_load:
            fpath = os.path.join(self.data_dir, fname)
            df = pd.read_csv(
                fpath,
                usecols=[1, 2, 4, 5],
                names=["timestamp", "msname", "metric", "value"],
                header=0,
                dtype={"timestamp": "int32", "value": "float32"},
            )
            df = df[df["metric"].isin(MCR_METRICS | RT_METRICS)]
            chunks.append(df)
            if verbose:
                print(f"  Loaded {fname}: {len(df):,} rows")

        raw = pd.concat(chunks, ignore_index=True)
        self._build_trace(raw, verbose)

    def _build_trace(self, raw: pd.DataFrame, verbose: bool):
        """
        Shared preprocessing for both modes.

        What this does and why:
          1. Select 50 services with BOTH MCR and RT data
             (need both to know arrival rate AND deadline for each task)
          2. Bucket timestamps into 1-minute windows
             (smooths out per-second noise, gives stable arrival rates)
          3. Merge MCR and RT into one row per (bucket, service)
             (easier to look up at simulation time)
          4. Normalise MCR to 0.1-20 tasks/sec
             (Alibaba values are relative; we map to realistic MEC rates)
          5. Normalise RT to 20-300ms deadlines
             (same reason — map to realistic MEC latency targets)
        """
        # Step 1: select services with complete data
        has_mcr = set(raw[raw["metric"].isin(MCR_METRICS)]["msname"].unique())
        has_rt  = set(raw[raw["metric"].isin(RT_METRICS)]["msname"].unique())
        complete = list(has_mcr & has_rt)

        if verbose:
            print(f"  Services with complete MCR+RT data: {len(complete)}")

        if len(complete) < self.num_services:
            self._services = complete
        else:
            self._rng.shuffle(complete)
            self._services = complete[:self.num_services]

        raw = raw[raw["msname"].isin(self._services)].copy()

        # Step 2: bucket timestamps
        raw["bucket_ms"] = (raw["timestamp"] // BUCKET_MS) * BUCKET_MS

        # Step 3: separate and merge MCR + RT
        mcr_df = (
            raw[raw["metric"].isin(MCR_METRICS)]
            .groupby(["bucket_ms", "msname"])["value"]
            .mean().reset_index().rename(columns={"value": "mcr"})
        )
        rt_df = (
            raw[raw["metric"].isin(RT_METRICS)]
            .groupby(["bucket_ms", "msname"])["value"]
            .mean().reset_index().rename(columns={"value": "rt"})
        )

        self._trace = pd.merge(mcr_df, rt_df, on=["bucket_ms", "msname"], how="inner")

        # Steps 4 & 5: normalise to realistic MEC ranges
        #
        # WHY: Alibaba MCR values are raw calls/sec (e.g. 17.7, 200, 0.3)
        # not normalised 0-1. We use min-max scaling to map the full
        # observed range to [0.1, 1.5] tasks/sec per service.
        # 50 services x max 1.5 tasks/sec = 75 tasks/sec peak
        # 4 servers x ~10 tasks/sec capacity = 40 tasks/sec steady
        # This creates realistic load: manageable normally, hard during bursts.
        #
        # Similarly RT values are raw ms — map to [30, 200] ms deadlines.

        mcr_min = self._trace["mcr"].quantile(0.05)   # ignore outliers
        mcr_max = self._trace["mcr"].quantile(0.95)
        if mcr_max > mcr_min:
            self._trace["mcr"] = (
                (self._trace["mcr"].clip(mcr_min, mcr_max) - mcr_min)
                / (mcr_max - mcr_min)
            ) * 1.4 + 0.1   # map to 0.1–1.5 tasks/sec per service

        rt_min = self._trace["rt"].quantile(0.05)
        rt_max = self._trace["rt"].quantile(0.95)
        if rt_max > rt_min:
            self._trace["rt"] = (
                (self._trace["rt"].clip(rt_min, rt_max) - rt_min)
                / (rt_max - rt_min)
            ) * 170.0 + 30.0  # map to 30–200 ms deadlines

        self._max_trace_ms = float(self._trace["bucket_ms"].max())

        if verbose:
            print(f"  Selected {len(self._services)} services")
            print(f"  Trace buckets: {len(self._trace):,} (bucket, service) pairs")
            print(f"  Time range: 0 to {self._max_trace_ms/1000:.0f}s")
            print(f"  MCR range: {self._trace['mcr'].min():.2f} - {self._trace['mcr'].max():.2f} tasks/sec")
            print(f"  RT range:  {self._trace['rt'].min():.1f} - {self._trace['rt'].max():.1f} ms")
            print("TracePlayer ready.")

    # ──────────────────────────────────────────────────────────────
    # Runtime API — same interface as TaskGenerator
    # ──────────────────────────────────────────────────────────────

    def generate_batch(self, current_time_ms: float, dt_ms: float) -> List[Task]:
        """
        Generate tasks arriving in [current_time_ms, current_time_ms + dt_ms].
        Drop-in replacement for TaskGenerator.generate_batch().

        What happens:
          1. Map simulation time to trace time (loops when trace ends)
          2. Look up the 1-minute bucket for this moment
          3. For each active service, sample number of arrivals from Poisson
          4. Build Task objects with deadline from real RT data
        """
        self._sim_time_ms = current_time_ms

        # Loop trace when simulation runs longer than trace duration
        trace_time_ms = current_time_ms % (self._max_trace_ms + BUCKET_MS)
        bucket = int(trace_time_ms // BUCKET_MS) * BUCKET_MS

        bucket_data = self._trace[self._trace["bucket_ms"] == bucket]

        if bucket_data.empty:
            return self._fallback_batch(current_time_ms, dt_ms)

        tasks = []
        for _, row in bucket_data.iterrows():
            expected = row["mcr"] * dt_ms / 1000.0
            n = self._poisson_sample(expected)
            for _ in range(n):
                arrival = current_time_ms + self._rng.uniform(0, dt_ms)
                tasks.append(self._make_task(
                    arrival_time_ms=arrival,
                    deadline_ms=float(row["rt"]),
                    service_name=str(row["msname"]),
                ))

        return sorted(tasks, key=lambda t: t.arrival_time)

    def reset(self):
        """Reset simulation clock — call at episode start."""
        self._sim_time_ms  = 0.0
        self._task_counter = 0

    # ──────────────────────────────────────────────────────────────
    # Task construction
    # ──────────────────────────────────────────────────────────────

    def _make_task(self, arrival_time_ms: float, deadline_ms: float,
                   service_name: str) -> Task:
        self._task_counter += 1

        # CPU demand derived from deadline:
        # tight deadline (20ms) → light task (0.2B cycles)
        # loose deadline (300ms) → heavy task (2.0B cycles)
        cpu_demand = 0.2 + (deadline_ms - 20.0) / 280.0 * 1.8
        cpu_demand *= self._rng.uniform(0.8, 1.2)

        size_kb = max(50.0, 100.0 + cpu_demand * 400.0 + self._rng.gauss(0, 50))

        # Task type from deadline urgency
        if deadline_ms < 50:
            task_type, priority = "safety_critical", 5
        elif deadline_ms < 100:
            task_type, priority = "ar_rendering", 3
        elif deadline_ms < 180:
            task_type, priority = "video_processing", 2
        else:
            task_type, priority = "background_sync", 1

        return Task(
            task_id=self._task_counter,
            size_kb=round(size_kb, 2),
            cpu_demand_cycles=round(cpu_demand, 4),
            deadline_ms=round(deadline_ms, 2),
            task_type=task_type,
            priority=priority,
            arrival_time=round(arrival_time_ms, 2),
        )

    def _fallback_batch(self, current_time_ms: float, dt_ms: float) -> List[Task]:
        """Synthetic fallback when trace has no data for this bucket."""
        n = self._poisson_sample(self.fallback_arrival_rate * dt_ms / 1000.0)
        tasks = []
        for _ in range(n):
            arrival = current_time_ms + self._rng.uniform(0, dt_ms)
            tasks.append(self._make_task(
                arrival_time_ms=arrival,
                deadline_ms=self._rng.uniform(50, 200),
                service_name="fallback",
            ))
        return sorted(tasks, key=lambda t: t.arrival_time)

    def _poisson_sample(self, lam: float) -> int:
        if lam <= 0:
            return 0
        if lam > 20:
            return max(0, round(self._rng.gauss(lam, math.sqrt(lam))))
        L = math.exp(-lam)
        k, p = 0, 1.0
        while p > L:
            k += 1
            p *= self._rng.random()
        return k - 1

    # ──────────────────────────────────────────────────────────────
    # Stats (for your report)
    # ──────────────────────────────────────────────────────────────

    def get_burst_stats(self) -> dict:
        """
        Burstiness index = std/mean of arrival rate across time buckets.
        A Poisson process has burstiness ~ 0. Real traffic is >> 0.
        Use this number in your report to justify using real trace data.
        """
        if self._trace is None:
            return {}
        per_bucket = self._trace.groupby("bucket_ms")["mcr"].sum()
        return {
            "mean_arrival_rate":  float(per_bucket.mean()),
            "std_arrival_rate":   float(per_bucket.std()),
            "burstiness_index":   float(per_bucket.std() / per_bucket.mean()),
            "peak_arrival_rate":  float(per_bucket.max()),
            "min_arrival_rate":   float(per_bucket.min()),
            "num_time_buckets":   len(per_bucket),
        }

    def summary(self) -> str:
        s = self.get_burst_stats()
        return (
            f"TracePlayer Summary\n"
            f"  Services sampled:    {len(self._services)}\n"
            f"  Trace duration:      {self._max_trace_ms/1000:.0f}s\n"
            f"  Mean arrival rate:   {s.get('mean_arrival_rate',0):.2f} tasks/sec\n"
            f"  Burstiness index:    {s.get('burstiness_index',0):.3f}  "
            f"(0=Poisson, >1=very bursty)\n"
            f"  Peak arrival rate:   {s.get('peak_arrival_rate',0):.2f} tasks/sec\n"
            f"  Tasks generated:     {self._task_counter}"
        )

    def __repr__(self) -> str:
        return (
            f"TracePlayer(loaded={self._trace is not None}, "
            f"services={len(self._services)}, "
            f"tasks_generated={self._task_counter})"
        )