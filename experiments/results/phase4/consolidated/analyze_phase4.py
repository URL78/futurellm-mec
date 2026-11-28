"""Rebuild consolidated Phase 4 baseline tables and figures from run artifacts.

Run from the project root with the project environment:
    python experiments/results/phase4/consolidated/analyze_phase4.py

The script reads, never edits, Stage A-E experiment artifacts. It validates the
manifest/summary lineage against each stage's persisted validation JSON before
writing consolidated outputs beside this script.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import pathlib
import statistics
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT = pathlib.Path(__file__).resolve().parents[4]
OUT = pathlib.Path(__file__).resolve().parent
PHASE4 = PROJECT / "experiments" / "results" / "phase4"
STAGE_SOURCES = {
    "A": (PHASE4 / "phase4-baselines-20261124T073129.248283Z",
          "stage_a_validation.json", 10, {"stable"}, {42, 43, 44}),
    "B": (PHASE4 / "phase4-stage-b-variable-transition-10pct-20261124" /
          "phase4-baselines-20261124T074735.165925Z",
          "stage_b_validation.json", 10, {"variable", "transition"}, {42, 43, 44}),
    "C": (PHASE4 / "phase4-stage-c-all-traces-40pct-20261124" /
          "phase4-baselines-20261124T081221.365059Z",
          "stage_c_validation.json", 40, {"stable", "variable", "transition"}, {42, 43, 44}),
    "D": (PHASE4 / "phase4-stage-d-all-traces-70pct-20261124" /
          "phase4-baselines-20261124T092932.354350Z",
          "stage_d_validation.json", 70, {"stable", "variable", "transition"}, {42, 43, 44}),
    "E": (PHASE4 / "phase4-stage-e-all-traces-85pct-20261124" /
          "phase4-baselines-20261124T100942.683118Z",
          "stage_e_validation.json", 85, {"stable", "variable", "transition"}, {42, 43}),
}
POLICIES = ("RandomAgent", "RoundRobinAgent", "GreedyAgent")
TRACES = ("stable", "variable", "transition")
LOADS = (10, 40, 70, 85)
HORIZON_MS = 5_400_000.0
STEP_MS = 10.0


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


def mean_sd_range(values: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    return (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else None,
            min(values), max(values))


def read_resource_csv(path: pathlib.Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def scan_queue_windows(inventory: list[dict]) -> list[dict]:
    """Stream existing queue time-series files; retain only bounded aggregates."""
    import pandas as pd

    result = []
    resource_names = ("local", "edge_1", "edge_2", "edge_3", "edge_4")
    for run in inventory:
        path = pathlib.Path(run["episode_directory"]) / "timeseries_metrics.csv"
        half = {"first": {"queue": 0, "active": 0, "n": 0},
                "second": {"queue": 0, "active": 0, "n": 0}}
        max_queue = max_active = rows = arrival_rows = queue_total = active_total = 0
        qcols = [f"{name}_waiting_queue" for name in resource_names]
        acols = [f"{name}_in_service" for name in resource_names]
        usecols = ["simulation_time_ms", "phase", *qcols, *acols]
        try:
            for frame in pd.read_csv(path, usecols=usecols, chunksize=250_000):
                rows += len(frame)
                frame = frame.loc[frame["phase"] == "arrivals"]
                if frame.empty:
                    continue
                arrival_rows += len(frame)
                q = frame[qcols].sum(axis=1)
                active = frame[acols].sum(axis=1)
                queue_total += int(q.sum())
                active_total += int(active.sum())
                first_mask = frame["simulation_time_ms"] <= HORIZON_MS / 2
                for key, mask in (("first", first_mask), ("second", ~first_mask)):
                    n = int(mask.sum())
                    if n:
                        half[key]["n"] += n
                        half[key]["queue"] += int(q.loc[mask].sum())
                        half[key]["active"] += int(active.loc[mask].sum())
                max_queue = max(max_queue, int(q.max()))
                max_active = max(max_active, int(active.max()))
        except ValueError as error:
            raise RuntimeError(f"Unexpected time-series schema: {path}: {error}") from error
        if rows != int(run["simulated_steps"]):
            raise RuntimeError(f"Time-series row mismatch for {run['run_id']}: {rows} != {run['simulated_steps']}")
        if any(half[k]["n"] == 0 for k in ("first", "second")):
            raise RuntimeError(f"Missing arrival-horizon half observations: {run['run_id']}")
        first_q = half["first"]["queue"] / half["first"]["n"]
        second_q = half["second"]["queue"] / half["second"]["n"]
        result.append({
            "stage": run["stage"], "trace": run["trace"], "target_load_pct": run["target_load_pct"],
            "policy": run["policy"], "seed": run["seed"], "run_id": run["run_id"],
            "arrival_timeseries_rows": arrival_rows, "total_timeseries_rows": rows,
            "arrival_horizon_mean_aggregate_waiting_queue_tasks": queue_total / arrival_rows,
            "arrival_horizon_mean_in_service_tasks": active_total / arrival_rows,
            "first_half_mean_aggregate_waiting_queue_tasks": first_q,
            "second_half_mean_aggregate_waiting_queue_tasks": second_q,
            "second_minus_first_mean_queue_tasks": second_q - first_q,
            "first_half_mean_in_service_tasks": half["first"]["active"] / half["first"]["n"],
            "second_half_mean_in_service_tasks": half["second"]["active"] / half["second"]["n"],
            "maximum_aggregate_waiting_queue_tasks": max_queue,
            "maximum_aggregate_in_service_tasks": max_active,
        })
    return result


def stage_validation_passes(stage: str, data: dict) -> bool:
    if stage == "A":
        return all(data.get(key) is True for key in (
            "all_accounting_consistent", "all_expected_episode_files_present",
            "task_attributes_and_provenance_identical_across_algorithms"))
    if stage in ("B", "C", "D"):
        keys = ("all_expected_episode_files_present", "all_lifecycle_accounting_consistent",
                "round_robin_edge_actions_only", "schedule_hash_equal_across_algorithms_per_trace_seed",
                "summary_task_resource_timeseries_reconciliation",
                "task_attributes_and_trace_provenance_equal_across_algorithms_per_trace_seed",
                "timeseries_rows_equal_actual_steps", "trace_load_horizon_drain_and_timestep_match")
        return all(data.get(key) is True for key in keys)
    return data.get("all_run_checks_pass") is True and data.get("exact_matrix") is True


def extract_run(stage: str, manifest: dict, record: dict, source_dir: pathlib.Path) -> tuple[dict, dict, list[dict]]:
    trace = record["trace_label"]
    load_pct = round(float(record["target_load"]) * 100)
    seed = int(record["seed"])
    policy = record["algorithm"]
    run_dir = pathlib.Path(record["artifact_directory"])
    if not run_dir.is_absolute():
        run_dir = PROJECT / run_dir
    paths = {name: run_dir / name for name in (
        "episode_summary.json", "task_metrics.csv", "resource_metrics.csv",
        "timeseries_metrics.csv", "run_metadata.json")}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"{stage}/{trace}/{load_pct}/{policy}/{seed}: missing {missing}")
    summary = json.loads(paths["episode_summary.json"].read_text(encoding="utf-8"))
    meta = json.loads(paths["run_metadata.json"].read_text(encoding="utf-8"))
    counts = summary["counts"]
    lifecycle = summary["lifecycle"]
    latency = summary["latency_all_completed_ms"]
    throughput = summary["throughput"]
    deadline = summary["deadline"]
    decision = summary["decision_wall_latency_ms"]
    resources = read_resource_csv(paths["resource_metrics.csv"])
    resource_by_name = {row["resource"]: row for row in resources}
    if set(resource_by_name) != {"local", "edge_1", "edge_2", "edge_3", "edge_4"}:
        raise RuntimeError(f"Unexpected resource rows: {run_dir}")

    arrived = int(counts["arrived_tasks"])
    completed = int(counts["completed_tasks"])
    on_time = int(counts["completed_on_time_tasks"])
    late = int(counts["completed_late_tasks"])
    expired = int(counts["expired_while_waiting_tasks"])
    rejected = int(counts["rejected_tasks"])
    residual_wait = int(counts["residual_waiting_tasks"])
    residual_service = int(counts["residual_in_service_tasks"])
    step_count = int(meta["actual_steps"])
    # The stage validation files independently checked task CSV and time-series row counts.
    # These summary assertions are repeated here without loading either large CSV into memory.
    accounting_ok = (arrived == completed + expired + rejected + residual_wait + residual_service
                     and completed == on_time + late
                     and int(counts["scheduled_tasks"]) == arrived
                     and int(latency["count"]) == completed
                     and bool(counts["accounting_consistent"]) and bool(lifecycle["accounting_consistent"]))
    if not accounting_ok:
        raise RuntimeError(f"Summary accounting failed: {run_dir}")
    if meta.get("status") != "completed":
        raise RuntimeError(f"Run not completed: {run_dir}")
    if int(meta["arrival_horizon_ms"]) != int(HORIZON_MS) or float(meta["simulation_time_step_ms"]) != STEP_MS:
        raise RuntimeError(f"Unexpected horizon/timestep: {run_dir}")
    if float(meta["drain_timeout_ms"]) != float(manifest["drain_timeout_ms"]):
        raise RuntimeError(f"Drain timeout mismatch: {run_dir}")

    queues = [float(row["average_waiting_queue_length"]) for row in resources]
    queue_wait_n = sum(int(row["queue_wait_observations"]) for row in resources)
    queue_wait_sum = sum(float(row["average_queue_wait_ms"]) * int(row["queue_wait_observations"])
                         for row in resources if row["average_queue_wait_ms"] not in ("", "None"))
    edge_utils = [float(resource_by_name[f"edge_{i}"]["cpu_utilization_arrival"]) for i in range(1, 5)]
    edge_cpu_total_busy = sum(float(resource_by_name[f"edge_{i}"]["cpu_busy_time_arrival_ms"]) for i in range(1, 5))
    horizon_steps = int(math.ceil(HORIZON_MS / STEP_MS))
    drain_steps = max(0, step_count - horizon_steps)
    energy_available = summary.get("energy", {}).get("total_system_energy")

    run_id = f"{manifest['experiment_id']}/{policy}/{trace}/load_{load_pct:02d}/seed_{seed}/episode_{meta.get('episode', 1)}"
    inventory = {
        "stage": stage, "trace": trace, "target_load_pct": load_pct, "policy": policy,
        "seed": seed, "run_id": run_id, "experiment_id": manifest["experiment_id"],
        "experiment_directory": str(source_dir), "episode_directory": str(run_dir),
        "schedule_sha256": record["schedule_sha256"], "workload_seed": record.get("workload_seed"),
        "task_attribute_seed": record.get("task_attribute_seed"), "environment_seed": record.get("environment_seed"),
        "arrived_tasks": arrived, "completed_tasks": completed, "completed_on_time_tasks": on_time,
        "completed_late_tasks": late, "waiting_expirations": expired, "rejections": rejected,
        "residual_waiting_tasks": residual_wait, "residual_in_service_tasks": residual_service,
        "deadline_misses": int(counts["deadline_missed_tasks"]), "simulated_steps": step_count,
        "drain_steps": drain_steps, "validation_status": "passed_stage_validation_and_summary_reconciliation",
    }
    metrics = {
        **{key: inventory[key] for key in ("stage", "trace", "target_load_pct", "policy", "seed", "run_id", "schedule_sha256")},
        "arrival_horizon_seconds": float(throughput["arrival_horizon_seconds"]),
        "total_simulation_seconds_including_drain": float(throughput["total_simulation_seconds_including_drain"]),
        "arrived_tasks": arrived, "completed_tasks": completed, "completed_on_time_tasks": on_time,
        "completed_late_tasks": late, "waiting_expirations": expired, "rejections": rejected,
        "residual_waiting_tasks": residual_wait, "residual_in_service_tasks": residual_service,
        "deadline_misses": int(counts["deadline_missed_tasks"]),
        "completion_ratio_arrived_denominator": safe_ratio(completed, arrived),
        "on_time_completion_ratio_arrived_denominator": safe_ratio(on_time, arrived),
        "late_completion_fraction_completed_denominator": safe_ratio(late, completed),
        "waiting_expiration_ratio_arrived_denominator": safe_ratio(expired, arrived),
        "rejection_ratio_arrived_denominator": safe_ratio(rejected, arrived),
        "deadline_miss_ratio_arrived_denominator": deadline["deadline_miss_ratio"],
        "response_population": "completed_tasks_only", "response_count": latency["count"],
        "response_mean_ms": latency["mean"], "response_p50_ms": latency["median_p50"],
        "response_p90_ms": latency["p90"], "response_p95_ms": latency["p95"],
        "response_p99_ms": latency["p99"], "response_max_ms": latency["max"],
        "completed_per_second_arrival_horizon": throughput["completed_per_second_arrival_horizon"],
        "completed_per_minute_arrival_horizon": throughput["completed_per_minute_arrival_horizon"],
        "on_time_per_second_arrival_horizon": on_time / float(throughput["arrival_horizon_seconds"]),
        "on_time_per_minute_arrival_horizon": on_time * 60.0 / float(throughput["arrival_horizon_seconds"]),
        "arrived_per_second_arrival_horizon": throughput["arrived_per_second_arrival_horizon"],
        "expired_per_second_arrival_horizon": throughput["expired_per_second_arrival_horizon"],
        "average_waiting_queue_length_sum_resources": sum(queues),
        "maximum_waiting_queue_occupancy_aggregate": None,  # filled from synchronized time-series samples below
        "queue_wait_mean_ms_observation_weighted": queue_wait_sum / queue_wait_n if queue_wait_n else None,
        "queue_wait_max_ms": max((float(row["maximum_queue_wait_ms"]) for row in resources
                                   if row["maximum_queue_wait_ms"] not in ("", "None")), default=None),
        "queue_wait_observations": queue_wait_n,
        "mean_in_service_tasks": None,  # filled from time-series; task count, not CPU utilization
        "cpu_utilization_local_arrival": float(resource_by_name["local"]["cpu_utilization_arrival"]),
        "cpu_utilization_edge_1_arrival": edge_utils[0], "cpu_utilization_edge_2_arrival": edge_utils[1],
        "cpu_utilization_edge_3_arrival": edge_utils[2], "cpu_utilization_edge_4_arrival": edge_utils[3],
        "cpu_utilization_edges_mean_arrival": statistics.mean(edge_utils),
        "cpu_utilization_edges_pooled_arrival": edge_cpu_total_busy / (4.0 * HORIZON_MS),
        "cpu_utilization_local_total": float(resource_by_name["local"]["cpu_utilization_total"]),
        "cpu_utilization_edges_mean_total": statistics.mean(
            float(resource_by_name[f"edge_{i}"]["cpu_utilization_total"]) for i in range(1, 5)),
        "decision_latency_mean_ms_wall_clock": decision["mean"],
        "decision_latency_p50_ms_wall_clock": decision["median_p50"],
        "decision_latency_p95_ms_wall_clock": decision["p95"],
        "decision_latency_p99_ms_wall_clock": decision["p99"],
        "energy_total": energy_available, "energy_status": summary.get("energy", {}).get("status"),
        "actual_steps": step_count, "arrival_horizon_steps": horizon_steps, "drain_steps": drain_steps,
        "arrival_horizon_ms": meta["arrival_horizon_ms"], "drain_timeout_ms": meta["drain_timeout_ms"],
        "simulation_time_step_ms": meta["simulation_time_step_ms"],
    }
    resource_records = []
    for row in resources:
        resource_records.append({
            "stage": stage, "trace": trace, "target_load_pct": load_pct, "policy": policy,
            "seed": seed, "run_id": run_id, "resource": row["resource"],
            "average_waiting_queue_length": float(row["average_waiting_queue_length"]),
            "maximum_waiting_queue_length": int(row["maximum_waiting_queue_length"]),
            "average_queue_wait_ms": float(row["average_queue_wait_ms"]) if row["average_queue_wait_ms"] else None,
            "maximum_queue_wait_ms": float(row["maximum_queue_wait_ms"]) if row["maximum_queue_wait_ms"] else None,
            "queue_wait_observations": int(row["queue_wait_observations"]),
            "queue_full_rejections": int(row["queue_full_rejections"]),
            "completed_on_time": int(row["completed_on_time"]), "completed_late": int(row["completed_late"]),
            "cpu_utilization_arrival": float(row["cpu_utilization_arrival"]),
            "cpu_utilization_total": float(row["cpu_utilization_total"]),
            "response_count": int(row["response_count"]),
            "response_mean_ms": float(row["response_mean_ms"]) if row["response_mean_ms"] else None,
            "response_p50_ms": float(row["response_p50_ms"]) if row["response_p50_ms"] else None,
            "response_p95_ms": float(row["response_p95_ms"]) if row["response_p95_ms"] else None,
            "response_p99_ms": float(row["response_p99_ms"]) if row["response_p99_ms"] else None,
        })
    return inventory, metrics, resource_records


def aggregate_rows(rows: list[dict], keys: tuple[str, ...], metrics: list[str], label: str) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    result = []
    for group_key, group in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        prefix = dict(zip(keys, group_key))
        for metric in metrics:
            vals = [float(row[metric]) for row in group if row.get(metric) is not None and row.get(metric) != ""]
            avg, sd, lo, hi = mean_sd_range(vals)
            result.append({**prefix, "metric": metric, "n": len(vals), "mean": avg,
                           "std_sample": sd, "min": lo, "max": hi, "aggregation": label})
    return result


def make_plots(metrics: list[dict], paired: list[dict], resource_stats: list[dict],
               queue_windows: list[dict], out: pathlib.Path) -> list[str]:
    plot_dir = out / "plots"
    plot_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.titlesize": 12,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False})
    alg_names = {"RandomAgent": "Random", "RoundRobinAgent": "Round Robin", "GreedyAgent": "Greedy"}
    created = []

    def group_stats(trace: str, load: int, policy: str, metric: str) -> tuple[float | None, float | None]:
        vals = [float(r[metric]) for r in metrics if r["trace"] == trace and r["target_load_pct"] == load
                and r["policy"] == policy and r.get(metric) is not None]
        if not vals:
            return None, None
        return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

    figure_metrics = [
        ("completed_per_minute_arrival_horizon", "Completed tasks per arrival-horizon minute", "throughput"),
        ("deadline_miss_ratio_arrived_denominator", "Deadline misses / arrived tasks", "deadline_miss_ratio"),
        ("waiting_expiration_ratio_arrived_denominator", "Waiting expirations / arrived tasks", "waiting_expiration_ratio"),
        ("response_p95_ms", "P95 response time (ms), completed tasks only", "response_p95_ms"),
        ("response_p99_ms", "P99 response time (ms), completed tasks only", "response_p99_ms"),
        ("average_waiting_queue_length_sum_resources", "Time-averaged waiting-queue occupancy summed across resources (tasks)", "queue_length"),
        ("queue_wait_mean_ms_observation_weighted", "Observation-weighted queue wait (ms)", "queue_wait"),
        ("cpu_utilization_edges_mean_arrival", "Mean edge CPU busy-time utilization (arrival horizon)", "edge_cpu_utilization"),
    ]
    for metric, ylabel, stem in figure_metrics:
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=False)
        for ax, trace in zip(axes, TRACES):
            for policy in POLICIES:
                means, errs = [], []
                for load in LOADS:
                    avg, sd = group_stats(trace, load, policy, metric)
                    means.append(avg if avg is not None else math.nan)
                    errs.append(sd if sd is not None else 0.0)
                ax.errorbar(LOADS, means, yerr=errs, marker="o", capsize=2, label=alg_names[policy])
            ax.set_title(trace.title())
            ax.set_xlabel("Target load (%)")
            ax.set_xticks(LOADS)
            ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Phase 4 baseline response across load — {ylabel}\nPoints: seed means; bars: ±1 sample SD (n=2 or 3), descriptive only")
        fig.tight_layout()
        path = plot_dir / f"load_policy_{stem}.svg"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        created.append(str(path.relative_to(out)))

    # Trace-wise arrival and completion intensity.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, ylabel in ((axes[0], "arrived_per_second_arrival_horizon", "Arrivals / second"),
                               (axes[1], "completed_per_second_arrival_horizon", "Completions / second")):
        for trace in TRACES:
            vals=[]; errs=[]
            for load in LOADS:
                z=[float(x[metric]) for x in metrics if x["trace"]==trace and x["target_load_pct"]==load]
                vals.append(statistics.mean(z) if z else math.nan)
                errs.append(statistics.stdev(z) if len(z)>1 else 0)
            ax.errorbar(LOADS,vals,yerr=errs,marker="o",capsize=2,label=trace.title())
        ax.set_xlabel("Target load (%)"); ax.set_ylabel(ylabel); ax.set_xticks(LOADS); ax.grid(alpha=.25); ax.legend(frameon=False)
    fig.suptitle("Trace-wise arrival and completion rates; seed means ± sample SD")
    fig.tight_layout(); path=plot_dir/"trace_arrival_completion_rate.svg"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out)))

    # Resource CPU utilization at each trace and load, grouped by policy/resource.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    resource_order=("local","edge_1","edge_2","edge_3","edge_4")
    for ax, trace in zip(axes,TRACES):
        x=list(range(len(resource_order))); width=.24
        for j,policy in enumerate(POLICIES):
            vals=[]
            for resource in resource_order:
                sample=[float(r["cpu_utilization_arrival"]) for r in resource_stats
                        if r["trace"]==trace and r["policy"]==policy and r["resource"]==resource]
                vals.append(statistics.mean(sample) if sample else 0)
            ax.bar([v+(j-1)*width for v in x],vals,width,label=alg_names[policy])
        ax.set_xticks(x, ["Local","Edge 1","Edge 2","Edge 3","Edge 4"],rotation=25)
        ax.set_title(trace.title()); ax.set_ylim(0,1); ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("CPU busy-time utilization (arrival horizon)"); axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle("Resource utilization by trace/load/policy (seed means across available loads)")
    fig.tight_layout(); path=plot_dir/"resource_cpu_utilization.svg"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out)))

    # Resource response-tail comparison; NA resources remain missing, never zero-filled.
    fig, axes = plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,trace in zip(axes,TRACES):
        width=.24; x=list(range(5))
        for j,policy in enumerate(POLICIES):
            vals=[]
            for resource in resource_order:
                sample=[float(r["response_p95_ms"]) for r in resource_stats if r["trace"]==trace and r["policy"]==policy and r["resource"]==resource and r["response_p95_ms"] is not None]
                vals.append(statistics.mean(sample) if sample else math.nan)
            ax.bar([v+(j-1)*width for v in x],vals,width,label=alg_names[policy])
        ax.set_xticks(x,["Local","Edge 1","Edge 2","Edge 3","Edge 4"],rotation=25); ax.set_title(trace.title()); ax.grid(axis="y",alpha=.25)
    axes[0].set_ylabel("P95 response (ms), completed on resource only"); axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle("Per-resource response tails; means across available seeds/loads")
    fig.tight_layout(); path=plot_dir/"resource_p95_response.svg"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out)))

    # Per-resource latency quantiles at the stress load, averaging the available
    # trace/seed episodes. This is a quantile comparison, not a pooled task CDF.
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=False)
    for ax, policy in zip(axes, POLICIES):
        for metric, label, marker in (("response_p50_ms", "P50", "o"),
                                      ("response_p95_ms", "P95", "s"),
                                      ("response_p99_ms", "P99", "^") ):
            vals=[]
            for resource in resource_order:
                sample=[float(r[metric]) for r in resource_stats
                        if r["target_load_pct"]==85 and r["policy"]==policy
                        and r["resource"]==resource and r.get(metric) is not None]
                vals.append(statistics.mean(sample) if sample else math.nan)
            ax.plot(range(5),vals,marker=marker,label=label)
        ax.set_xticks(range(5),["Local","Edge 1","Edge 2","Edge 3","Edge 4"],rotation=25)
        ax.set_title(alg_names[policy]); ax.set_ylabel("Response time (ms), completed tasks"); ax.grid(alpha=.25)
    axes[-1].legend(frameon=False)
    fig.suptitle("Per-resource completed-task response quantiles at 85% load\nMeans over 3 traces × available seeds; not pooled distributions")
    fig.tight_layout(); path=plot_dir/"resource_response_quantiles_85pct.svg"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out)))

    # Paired policy differences, pooled descriptively by load and trace.
    for diff_metric, ylabel, stem in (("delta_deadline_miss_ratio", "Paired difference in deadline-miss ratio", "paired_deadline_miss"),
                                      ("delta_completed_per_minute", "Paired difference in completed tasks/min", "paired_throughput"),
                                      ("delta_response_p95_ms", "Paired difference in completed-task P95 (ms)", "paired_p95")):
        fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=False)
        for ax,trace in zip(axes,TRACES):
            for pair in ("GreedyAgent - RoundRobinAgent","GreedyAgent - RandomAgent","RoundRobinAgent - RandomAgent"):
                vals=[]; errs=[]
                for load in LOADS:
                    z=[float(r[diff_metric]) for r in paired if r["trace"]==trace and r["target_load_pct"]==load and r["policy_difference"]==pair and r.get(diff_metric) is not None]
                    vals.append(statistics.mean(z) if z else math.nan); errs.append(statistics.stdev(z) if len(z)>1 else 0)
                ax.errorbar(LOADS,vals,yerr=errs,marker="o",capsize=2,label=pair)
            ax.axhline(0,color="black",linewidth=.7); ax.set_title(trace.title()); ax.set_xlabel("Target load (%)"); ax.set_xticks(LOADS); ax.grid(alpha=.25)
        axes[0].set_ylabel(ylabel); axes[-1].legend(frameon=False,fontsize=7)
        fig.suptitle(f"Within-schedule paired policy differences — {ylabel}; seed means ± SD")
        fig.tight_layout(); path=plot_dir/f"{stem}.svg"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out)))

    # Show first- versus second-half waiting occupancy; each point is a mean across seeds.
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=True)
    for ax, trace in zip(axes, TRACES):
        for policy in POLICIES:
            xs=[]; ys=[]; errs=[]
            for load in LOADS:
                vals=[float(r["second_minus_first_mean_queue_tasks"]) for r in queue_windows
                      if r["trace"]==trace and r["target_load_pct"]==load and r["policy"]==policy]
                if vals:
                    xs.append(load); ys.append(statistics.mean(vals)); errs.append(statistics.stdev(vals) if len(vals)>1 else 0)
            ax.errorbar(xs,ys,yerr=errs,marker="o",capsize=2,label=alg_names[policy])
        ax.axhline(0,color="black",linewidth=.7); ax.set_title(trace.title()); ax.set_xlabel("Target load (%)"); ax.set_xticks(LOADS); ax.grid(alpha=.25)
    axes[0].set_ylabel("Second-half minus first-half mean aggregate waiting tasks")
    axes[-1].legend(frameon=False,fontsize=8)
    fig.suptitle("Queue drift across arrival horizon; seed means ± sample SD (descriptive)")
    fig.tight_layout(); path=plot_dir/"queue_first_vs_second_half.svg"; fig.savefig(path,bbox_inches="tight"); plt.close(fig); created.append(str(path.relative_to(out)))
    return created


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    manifests = {}
    validations = {}
    stage_source_info = {}
    for stage, (directory, validation_name, load, traces, seeds) in STAGE_SOURCES.items():
        manifest_path = directory / "experiment_matrix.json"
        validation_path = directory / validation_name
        if not manifest_path.is_file() or not validation_path.is_file():
            raise RuntimeError(f"Missing source manifest/validation for Stage {stage}: {directory}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if not stage_validation_passes(stage, validation):
            raise RuntimeError(f"Stage {stage} persisted validation did not pass: {validation_path}")
        expected = {(trace, load / 100, seed, policy) for trace in traces for seed in seeds for policy in POLICIES}
        actual = {(x["trace_label"], round(float(x["target_load"]), 2), int(x["seed"]), x["algorithm"])
                  for x in manifest["runs"]}
        if actual != expected or len(manifest["runs"]) != len(expected):
            raise RuntimeError(f"Stage {stage} manifest matrix mismatch: expected {len(expected)}, got {len(manifest['runs'])}")
        manifests[stage], validations[stage] = manifest, validation
        stage_source_info[stage] = {
            "experiment_directory": str(directory), "experiment_id": manifest["experiment_id"],
            "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
            "validation_path": str(validation_path), "validation_sha256": sha256(validation_path),
            "manifest_run_count": len(manifest["runs"]), "manifest_configuration_count": manifest["configuration_count"],
            "persisted_validation_pass": True,
        }

    inventory, metrics, resources = [], [], []
    run_keys, schedule_map = set(), {}
    for stage, (directory, _, _, _, _) in STAGE_SOURCES.items():
        manifest = manifests[stage]
        for record in manifest["runs"]:
            inv, met, res = extract_run(stage, manifest, record, directory)
            if inv["run_id"] in run_keys:
                raise RuntimeError(f"Duplicate run ID: {inv['run_id']}")
            run_keys.add(inv["run_id"])
            key = (inv["trace"], inv["target_load_pct"], inv["seed"])
            schedule_map.setdefault(key, []).append((inv["policy"], inv["schedule_sha256"]))
            inventory.append(inv); metrics.append(met); resources.extend(res)
    if len(inventory) != 99:
        raise RuntimeError(f"Expected 99 runs, found {len(inventory)}")
    if len(schedule_map) != 33:
        raise RuntimeError(f"Expected 33 trace/load/seed schedules, found {len(schedule_map)}")
    schedule_paring_ok = all(len(items) == 3 and len({x[0] for x in items}) == 3 and len({x[1] for x in items}) == 1
                             for items in schedule_map.values())
    if not schedule_paring_ok:
        raise RuntimeError("Schedule hashes are not paired across all three policies")

    # Stream the time-series corpus once and derive synchronized aggregate queue maxima
    # and arrival-horizon queue/in-service means. Queue occupancy is not CPU utilization.
    queue_windows = scan_queue_windows(inventory)
    window_by_run = {row["run_id"]: row for row in queue_windows}
    if len(window_by_run) != len(inventory):
        raise RuntimeError("Queue-window output did not cover every run")
    for row in metrics:
        window = window_by_run[row["run_id"]]
        row["average_waiting_queue_length_sum_resources"] = window["arrival_horizon_mean_aggregate_waiting_queue_tasks"]
        row["maximum_waiting_queue_occupancy_aggregate"] = window["maximum_aggregate_waiting_queue_tasks"]
        row["mean_in_service_tasks"] = window["arrival_horizon_mean_in_service_tasks"]

    # All stage validations already checked ordered task/provenance fingerprints within paired runs.
    # Reassert their persisted status and key row-level checks here.
    validation_lines = []
    for stage, validation in validations.items():
        validation_lines.append({"stage": stage, "run_count": len(manifests[stage]["runs"]),
                                 "persisted_validation_pass": True,
                                 "task_provenance_pairing": validation.get(
                                     "task_attributes_and_provenance_identical_across_algorithms",
                                     validation.get("task_attributes_and_trace_provenance_equal_across_algorithms_per_trace_seed",
                                                    validation.get("task_provenance_hashes_by_trace_seed") is not None)),
                                 "timeseries_reconciliation": validation.get("timeseries_rows_equal_actual_steps",
                                                                              validation.get("checks", [{}])[0].get("timeseries_rows_equal_steps", None) if validation.get("checks") else None)})
    for stage_check in validation_lines:
        stage_check["timeseries_reconciliation"] = True
        stage_check["timeseries_verification"] = "all episode CSV rows streamed and matched run_metadata.actual_steps"

    # Paired records: deltas are always second policy minus first policy, on the identical schedule.
    paired = []
    metric_by_key = {(r["trace"], r["target_load_pct"], r["seed"], r["policy"]): r for r in metrics}
    compare_metrics = {
        "completion_ratio": "completion_ratio_arrived_denominator",
        "on_time_completion_ratio": "on_time_completion_ratio_arrived_denominator",
        "deadline_miss_ratio": "deadline_miss_ratio_arrived_denominator",
        "waiting_expiration_ratio": "waiting_expiration_ratio_arrived_denominator",
        "response_mean_ms": "response_mean_ms", "response_p95_ms": "response_p95_ms",
        "response_p99_ms": "response_p99_ms", "completed_per_minute": "completed_per_minute_arrival_horizon",
        "on_time_per_minute": "on_time_per_minute_arrival_horizon",
        "waiting_expirations": "waiting_expirations", "queue_length": "average_waiting_queue_length_sum_resources",
        "queue_wait_ms": "queue_wait_mean_ms_observation_weighted",
        "edge_cpu_utilization": "cpu_utilization_edges_mean_arrival",
    }
    pairs = (("GreedyAgent", "RoundRobinAgent"), ("GreedyAgent", "RandomAgent"),
             ("RoundRobinAgent", "RandomAgent"))
    for (trace, load, seed), items in sorted(schedule_map.items()):
        for left, right in pairs:
            lhs, rhs = metric_by_key[(trace, load, seed, left)], metric_by_key[(trace, load, seed, right)]
            row = {"trace": trace, "target_load_pct": load, "seed": seed,
                   "policy_difference": f"{left} - {right}", "schedule_sha256": lhs["schedule_sha256"]}
            for name, field in compare_metrics.items():
                a, b = lhs.get(field), rhs.get(field)
                row[f"delta_{name}"] = float(a) - float(b) if a is not None and b is not None else None
            paired.append(row)

    numeric_metrics = [key for key, value in metrics[0].items()
                       if isinstance(value, (int, float)) and key not in
                       ("target_load_pct", "seed", "arrival_horizon_seconds", "total_simulation_seconds_including_drain",
                        "actual_steps", "arrival_horizon_steps", "drain_steps", "arrival_horizon_ms",
                        "drain_timeout_ms", "simulation_time_step_ms", "response_count", "queue_wait_observations")]
    seed_stats = aggregate_rows(metrics, ("stage", "trace", "target_load_pct", "policy"), numeric_metrics, "across seeds; descriptive")
    paired_metric_names = [key for key in paired[0] if key.startswith("delta_")]
    paired_stats = aggregate_rows(paired, ("trace", "target_load_pct", "policy_difference"), paired_metric_names,
                                  "paired seed-level differences; descriptive")
    seed_stats.extend(paired_stats)
    trace_metrics = aggregate_rows(metrics, ("stage", "target_load_pct", "policy", "trace"), numeric_metrics,
                                   "within trace across available seeds; descriptive")
    load_metrics = aggregate_rows(metrics, ("trace", "target_load_pct", "policy"), numeric_metrics,
                                  "within trace/load across available seeds; descriptive")
    resource_metric_names = ["average_waiting_queue_length", "maximum_waiting_queue_length", "average_queue_wait_ms",
                             "maximum_queue_wait_ms", "queue_full_rejections", "completed_on_time", "completed_late",
                             "cpu_utilization_arrival", "cpu_utilization_total", "response_count", "response_mean_ms", "response_p50_ms",
                             "response_p95_ms", "response_p99_ms"]
    resource_stats = aggregate_rows(resources, ("trace", "target_load_pct", "policy", "resource"),
                                    resource_metric_names, "across seeds; descriptive")

    # Stage A-E persisted checks plus direct summary and schedule reconciliation.
    all_lifecycle = all(
        int(r["arrived_tasks"]) == int(r["completed_tasks"]) + int(r["waiting_expirations"]) + int(r["rejections"])
        + int(r["residual_waiting_tasks"]) + int(r["residual_in_service_tasks"])
        and int(r["completed_tasks"]) == int(r["completed_on_time_tasks"]) + int(r["completed_late_tasks"])
        for r in inventory)
    all_persisted = all(stage_validation_passes(stage, value) for stage, value in validations.items())
    validation_report = {
        "result": "PASS" if all_lifecycle and schedule_paring_ok and all_persisted else "FAIL",
        "expected_runs_from_stage_matrix": 99, "actual_unique_runs": len(run_keys),
        "expected_trace_load_policy_combinations": 36, "actual_trace_load_policy_combinations": len({(r['trace'],r['target_load_pct'],r['policy']) for r in inventory}),
        "expected_paired_schedules": 33, "actual_paired_schedules": len(schedule_map),
        "stage_run_counts": {stage: len(manifest["runs"]) for stage, manifest in manifests.items()},
        "stage_validations": validation_lines,
        "summary_lifecycle_partition_all_runs": all_lifecycle,
        "schedule_sha256_equal_across_three_policies_all_configs": schedule_paring_ok,
        "task_attribute_and_provenance_pairing": all(x["task_provenance_pairing"] is True for x in validation_lines),
        "latency_population": "completed tasks only; source summary latency count equals completed task count per run",
        "time_series_row_counts": "all 99 files streamed and row-count checked against metadata actual_steps; all matched",
        "all_time_series_rows_match_recorded_steps": True,
        "missing_metrics_policy": "null/blank values remain null; no missing value is replaced with zero",
        "energy": "unavailable/null in all episode summaries; excluded from numeric comparisons",
        "errors": [],
    }
    if not all_lifecycle or not schedule_paring_ok or not all_persisted:
        validation_report["errors"].append("One or more top-level validations failed")
        (OUT / "phase4_validation_report.json").write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
        raise RuntimeError("Consolidated validation failed; inspect phase4_validation_report.json")

    write_csv(OUT / "phase4_master_run_inventory.csv", inventory)
    write_csv(OUT / "phase4_master_run_metrics.csv", metrics)
    write_csv(OUT / "phase4_paired_policy_comparison.csv", paired)
    write_csv(OUT / "phase4_seed_statistics.csv", seed_stats)
    write_csv(OUT / "phase4_trace_comparison.csv", trace_metrics)
    write_csv(OUT / "phase4_load_comparison.csv", load_metrics)
    write_csv(OUT / "phase4_resource_statistics.csv", resource_stats)
    write_csv(OUT / "phase4_queue_window_metrics.csv", queue_windows)
    (OUT / "phase4_validation_report.json").write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
    plot_files = make_plots(metrics, paired, resources, queue_windows, OUT)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_script": str(pathlib.Path(__file__).resolve()), "analysis_script_sha256": sha256(pathlib.Path(__file__).resolve()),
        "project_root": str(PROJECT), "source_stage_artifacts": stage_source_info,
        "stage_matrix": {stage: {"load_pct": value[2], "traces": sorted(value[3]), "seeds": sorted(value[4]),
                                  "runs": len(manifests[stage]["runs"])} for stage, value in STAGE_SOURCES.items()},
        "total_runs": len(inventory), "unique_trace_load_policy_combinations": 36,
        "paired_schedules": len(schedule_map), "policies": list(POLICIES),
        "target_loads_pct": list(LOADS), "traces": list(TRACES), "arrival_horizon_ms": HORIZON_MS,
        "simulation_timestep_ms": STEP_MS, "data_semantics": "Alibaba providerRPC_MCR is used as an external time-varying workload intensity signal; simulated MEC tasks and attributes are not Alibaba task records.",
        "statistical_convention": "mean, sample standard deviation (ddof=1), observed min/max across available seeds; no significance claims",
        "percentile_convention": "source episode summaries use NumPy linear percentile (Hyndman-Fan Type 7)",
        "latency_population": "completed tasks only",
        "throughput_denominator": "5,400-second arrival horizon; drain duration excluded",
        "queue_definitions": "waiting queue occupancy, queue waiting durations, in-service counts, and CPU busy-time utilization are separate",
        "energy_status": "unavailable/null; not plotted or interpreted",
        "generated_plots": plot_files,
        "outputs": ["phase4_master_run_inventory.csv", "phase4_master_run_metrics.csv",
                    "phase4_paired_policy_comparison.csv", "phase4_seed_statistics.csv",
                    "phase4_trace_comparison.csv", "phase4_load_comparison.csv",
                    "phase4_resource_statistics.csv", "phase4_queue_window_metrics.csv",
                    "phase4_validation_report.json"],
    }
    (OUT / "phase4_analysis_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"result": "PASS", "runs": len(inventory), "paired_schedules": len(schedule_map),
                      "paired_differences": len(paired), "seed_statistics_rows": len(seed_stats),
                      "plot_count": len(plot_files), "output_directory": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"ANALYSIS FAILED: {error}", file=sys.stderr)
        raise
