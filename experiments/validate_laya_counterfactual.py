"""Counterfactual sensitivity probes for pretrained LAYA edge selection.

This is an inference-only diagnostic, not a policy benchmark. Scenarios alter
copies of one MECEnvironment-returned state and are never executed as simulator
actions. CPU speed, queue and wait changes are probe conditions, not ground
truth labels for the best destination.

Example on Lightning AI Tesla T4:
    python experiments/validate_laya_counterfactual.py --model convaiinnovations/laya \
      --device cuda --backend eager --repeats 30 --seed 42
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.metadata
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.laya_agent import (
    ACTION_TO_CHOICE,
    CHOICE_TO_ACTION,
    DESTINATION_CRITERIA,
    LAYAAgent,
    QUESTION,
    check_laya_dependency,
    structured_state,
)
from experiments.validate_laya_inference import (
    DEFAULT_OUTPUT_ROOT as _DEFAULT_VALIDATION_ROOT,
    _hardware_details,
    _json_dump,
    _seed_runtime,
    _unique_output_dir,
    build_simulator_state,
    summarize_latencies,
)


DEFAULT_OUTPUT_ROOT = _DEFAULT_VALIDATION_ROOT.parent / "laya_counterfactual"
DESTINATIONS = tuple(CHOICE_TO_ACTION)


def _numeric_state(raw_state: dict[str, Any]) -> np.ndarray:
    value = raw_state["numeric"]
    if isinstance(value, np.ndarray):
        return value
    return np.asarray(value, dtype=np.float32)


def _sync_server_numeric(raw_state: dict[str, Any], server: dict[str, Any]) -> None:
    """Keep the simulator's four encoded slot features aligned with server fields."""
    server_id = int(server["server_id"])
    slot = server_id - 1
    cap = int(server["max_queue_length"])
    queue = int(server["queue_length"])
    wait_ms = float(server["estimated_wait_ms"])
    occupancy = float(server["utilisation"])
    numeric = _numeric_state(raw_state)
    start = 4 * slot
    numeric[start] = queue / cap if cap else 0.0
    numeric[start + 1] = occupancy
    numeric[start + 2] = min(1.0, wait_ms / 200.0)
    numeric[start + 3] = float(server["cpu_speed_ghz"]) / 4.0
    raw_state["numeric"] = numeric


def _set_cpu_speeds(raw_state: dict[str, Any], speeds: list[float]) -> None:
    if len(speeds) != 4:
        raise ValueError("Exactly four edge CPU speeds are required")
    for server, speed in zip(sorted(raw_state["servers"], key=lambda s: s["server_id"]), speeds):
        server["cpu_speed_ghz"] = float(speed)
        _sync_server_numeric(raw_state, server)


def _set_server_congestion(raw_state: dict[str, Any], server_id: int,
                           queue_length: int, estimated_wait_ms: float) -> None:
    server = next(item for item in raw_state["servers"] if int(item["server_id"]) == server_id)
    capacity = int(server["max_queue_length"])
    if not 0 <= queue_length <= capacity:
        raise ValueError(f"Queue length {queue_length} exceeds server {server_id} capacity {capacity}")
    server["queue_length"] = int(queue_length)
    # These fresh-environment probes contain no active server tasks.
    server["utilisation"] = round(queue_length / capacity, 3) if capacity else 1.0
    server["estimated_wait_ms"] = float(estimated_wait_ms)
    _sync_server_numeric(raw_state, server)


def validate_scenario_state(state: dict[str, Any], baseline: dict[str, Any],
                            scenario: dict[str, Any]) -> None:
    """Validate fixed inputs, queue bounds, and consistency of state encodings."""
    if state["task"] != baseline["task"]:
        raise AssertionError(f"Scenario {scenario['scenario_id']} changed task attributes")
    if state["channel"] != baseline["channel"]:
        raise AssertionError(f"Scenario {scenario['scenario_id']} changed network/channel state")
    for server in state["servers"]:
        cap = int(server["max_queue_length"])
        queue = int(server["queue_length"])
        if queue < 0 or queue > cap:
            raise AssertionError(f"Scenario {scenario['scenario_id']} has an invalid server queue")
        if not np.isclose(float(server["utilisation"]), min(1.0, queue / cap)):
            raise AssertionError(f"Scenario {scenario['scenario_id']} occupancy does not match queue snapshot")
        slot = int(server["server_id"]) - 1
        numeric = _numeric_state(state)
        start = 4 * slot
        expected = [queue / cap, server["utilisation"],
                    min(1.0, float(server["estimated_wait_ms"]) / 200.0),
                    float(server["cpu_speed_ghz"]) / 4.0]
        if not np.allclose(numeric[start:start + 4], expected):
            raise AssertionError(f"Scenario {scenario['scenario_id']} numeric server slot is inconsistent")


def build_counterfactual_scenarios(base_state: dict[str, Any]) -> list[dict[str, Any]]:
    """Build eight required operating scenarios plus four identity rotations."""
    scenarios: list[dict[str, Any]] = []

    def add(name: str, kind: str, modifications: dict[str, Any],
            state: dict[str, Any], fastest_cpu_edge: int | None = None):
        scenario = {
            "scenario_id": name,
            "scenario_type": kind,
            "modifications": modifications,
            "state": state,
            "designated_fastest_cpu_edge": fastest_cpu_edge,
        }
        validate_scenario_state(state, base_state, scenario)
        scenarios.append(scenario)

    baseline = copy.deepcopy(base_state)
    base_speeds = [float(server["cpu_speed_ghz"]) for server in
                   sorted(base_state["servers"], key=lambda s: s["server_id"])]
    fastest_base = int(np.argmax(base_speeds)) + 1
    add("baseline_current_cpu_ranking", "baseline",
        {"cpu_speed_ranking_ghz_by_edge": base_speeds}, baseline, fastest_base)

    for fastest_edge in range(1, 5):
        state = copy.deepcopy(base_state)
        # Assign a fixed descending set to the non-designated edges in ID order.
        slower = [2.4, 2.1, 1.8]
        speeds = [3.0 if edge_id == fastest_edge else slower.pop(0) for edge_id in range(1, 5)]
        _set_cpu_speeds(state, speeds)
        add(f"edge{fastest_edge}_fastest", "cpu_speed_counterfactual",
            {"cpu_speed_ghz_by_edge": speeds, "designated_fastest_edge": fastest_edge},
            state, fastest_edge)

    # The fresh base state has empty resource queues. Edge1 is kept idle while
    # Edge3 receives a near-capacity queue and a deliberately high wait estimate.
    state = copy.deepcopy(base_state)
    edge1_capacity = int(state["servers"][0]["max_queue_length"])
    edge3_capacity = int(state["servers"][2]["max_queue_length"])
    _set_server_congestion(state, 1, 0, 0.0)
    _set_server_congestion(state, 3, max(0, edge3_capacity - 1), 500.0)
    add("edge3_congested_edge1_idle", "congestion_counterfactual",
        {"edge3_queue": [edge3_capacity - 1, edge3_capacity],
         "edge3_estimated_wait_ms": 500.0, "edge1_queue": [0, edge1_capacity],
         "edge1_estimated_wait_ms": 0.0}, state)

    state = copy.deepcopy(base_state)
    capacities = {int(s["server_id"]): int(s["max_queue_length"]) for s in state["servers"]}
    for edge_id in range(1, 5):
        _set_server_congestion(state, edge_id, max(0, capacities[edge_id] - 1), 500.0)
    add("all_edges_congested", "congestion_counterfactual",
        {"queue_by_edge": {str(k): [max(0, v - 1), v] for k, v in capacities.items()},
         "estimated_wait_ms_by_edge": {str(k): 500.0 for k in capacities}}, state)

    state = copy.deepcopy(base_state)
    # Explicit synthetic condition: local CPU exceeds the four edge speeds;
    # preserve battery, task, network, and other device properties.
    state["device"]["cpu_speed_ghz"] = 4.0
    state["device"]["local_queue_length"] = 0
    state["device"]["local_wait_ms"] = 0.0
    state["device"]["local_cpu_available"] = 1.0
    numeric = _numeric_state(state)
    numeric[41] = 1.0
    state["numeric"] = numeric
    add("local_device_comparatively_favourable", "device_counterfactual",
        {"device_cpu_speed_ghz": 4.0, "local_queue_length": 0,
         "local_estimated_wait_ms": 0.0, "local_queue_slot_availability_fraction": 1.0}, state)

    # Rotate the baseline CPU-speed profile across fixed Edge IDs. The speed
    # multiset is unchanged; only which ID carries each characteristic changes.
    for shift in range(4):
        state = copy.deepcopy(base_state)
        speeds = base_speeds[shift:] + base_speeds[:shift]
        _set_cpu_speeds(state, speeds)
        fastest_edge = int(np.argmax(speeds)) + 1
        add(f"server_identity_rotation_{shift}", "server_identity_permutation",
            {"rotation": shift, "cpu_speed_ghz_by_edge": speeds,
             "same_cpu_speed_multiset_as_baseline": True,
             "designated_fastest_cpu_edge": fastest_edge}, state, fastest_edge)
    return scenarios


def _snapshot_record(scenario: dict[str, Any], agent: LAYAAgent) -> dict[str, Any]:
    snapshot = agent.last_input_snapshot
    return {
        "scenario_id": scenario["scenario_id"],
        "scenario_type": scenario["scenario_type"],
        "modifications": scenario["modifications"],
        "snapshot": copy.deepcopy(snapshot),
    }


def _scenario_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row["valid_laya_decision"]]
    counts = {label: sum(row["selected_destination"] == label for row in valid)
              for label in DESTINATIONS}
    n_valid = len(valid)
    modal = max(counts.values(), default=0)
    means = {}
    for label in DESTINATIONS:
        probabilities = [row[f"prob_{label}"] for row in rows if row[f"prob_{label}"] is not None]
        means[label] = float(np.mean(probabilities)) if probabilities else None
    reference_edges = {row["designated_fastest_cpu_edge"] for row in rows
                       if row["designated_fastest_cpu_edge"] is not None}
    reference_edge = next(iter(reference_edges)) if len(reference_edges) == 1 else None
    return {
        "predictions": len(rows),
        "valid_predictions": n_valid,
        "fallback_predictions": len(rows) - n_valid,
        "valid_decision_agreement_rate": modal / n_valid if n_valid else None,
        "valid_selection_counts": counts,
        "mean_probability_by_destination": means,
        "inference_latency_ms": summarize_latencies([row["inference_latency_ms"] for row in rows]),
        "fraction_selecting_designated_fastest_cpu_edge": (
            sum(row["selected_destination"] == f"Edge{reference_edge}"
                for row in valid) / n_valid if n_valid and reference_edge is not None else None
        ),
        "designated_fastest_cpu_edge_is_probe_descriptor_not_ground_truth": reference_edge,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_counterfactual(args) -> Path:
    if args.repeats < 30:
        raise ValueError("--repeats must be at least 30 per scenario")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    seed_info = _seed_runtime(args.seed)
    check_laya_dependency()
    raw_base, state_origin = build_simulator_state(args.seed)
    scenarios = build_counterfactual_scenarios(raw_base)
    output_dir = _unique_output_dir(
        Path(args.output_dir or DEFAULT_OUTPUT_ROOT), args.output_dir is None
    )
    agent = LAYAAgent(
        num_servers=4, model_id=args.model, device=args.device, backend=args.backend,
        fallback_action=args.fallback_action, capture_input_snapshot=True,
    )

    warmup_rows = []
    import time
    for index in range(args.warmup):
        started = time.perf_counter_ns()
        agent.decide(raw_base)
        warmup_rows.append({
            "warmup_index": index + 1,
            "decision": copy.deepcopy(agent.last_decision),
            "wall_latency_ms_including_first_load_if_applicable":
                (time.perf_counter_ns() - started) / 1_000_000.0,
        })

    result_rows: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for scenario in scenarios:
        scenario_rows = []
        for repeat in range(args.repeats):
            agent.decide(scenario["state"])
            decision = agent.last_decision
            row = {
                "scenario_id": scenario["scenario_id"],
                "scenario_type": scenario["scenario_type"],
                "repeat_index": repeat + 1,
                "modifications_json": json.dumps(scenario["modifications"], sort_keys=True),
                "designated_fastest_cpu_edge": scenario["designated_fastest_cpu_edge"],
                "action": decision["action"],
                "selected_destination": decision["selected_destination"],
                "model_choice_raw": decision["model_choice_raw"],
                "valid_laya_decision": decision["valid_laya_decision"],
                "fallback_used": decision["fallback_used"],
                "fallback_reason": decision["fallback_reason"],
                "confidence": decision["confidence"],
                "answer_confidence": decision["answer_confidence"],
                "inference_latency_ms": decision["inference_latency_ms"],
            }
            for label in DESTINATIONS:
                row[f"prob_{label}"] = decision["probabilities"].get(label)
            scenario_rows.append(row)
            result_rows.append(row)
            if repeat == 0:
                snapshots.append(_snapshot_record(scenario, agent))
        summaries[scenario["scenario_id"]] = {
            "scenario_type": scenario["scenario_type"],
            "modifications": scenario["modifications"],
            **_scenario_summary(scenario_rows),
        }

    package_version = None
    try:
        package_version = importlib.metadata.version("laya")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        import torch
        torch_version = str(torch.__version__)
    except ImportError:
        torch_version = None

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "package_version": package_version,
        "pytorch_version": torch_version,
        "checkpoint_revision": None,
        "checkpoint_sha256": None,
        "checkpoint_identity_note": "Not exposed by the configured loader; no revision or hash inferred.",
        "device": args.device,
        "backend": args.backend,
        "hardware": _hardware_details(args.device),
        "seed": args.seed,
        "runtime_seed_status": seed_info,
        "repeats_per_scenario": args.repeats,
        "warmup_predictions": args.warmup,
        "question": QUESTION,
        "action_mapping": dict(CHOICE_TO_ACTION),
        "state_origin": state_origin,
        "scenario_ids": [scenario["scenario_id"] for scenario in scenarios],
        "total_measured_predictions": len(scenarios) * args.repeats,
        "method_note": (
            "Diagnostic counterfactual state copies; no scenario is simulator-executed. "
            "No action is labeled optimal, and CPU speed alone is not ground truth."
        ),
        "model_load_latency_ms": agent.model_load_latency_ms,
        "warmup_wall_latency_ms": [row["wall_latency_ms_including_first_load_if_applicable"]
                                   for row in warmup_rows],
    }
    _json_dump(output_dir / "validation_metadata.json", metadata)
    _json_dump(output_dir / "counterfactual_summary.json", {
        "metadata": metadata,
        "scenario_results": summaries,
        "cross_scenario_interpretation_guidance": (
            "Selection of the designated fastest CPU edge is descriptive only. "
            "It is not a correctness or optimality label. Inspect queue, wait, "
            "device and network fields jointly and consider fallbacks."
        ),
    })
    _json_dump(output_dir / "input_snapshots.json", {
        "schema_version": "laya-counterfactual-input-snapshots-v1",
        "capture_note": "Copied by LAYAAgent immediately before each scenario's first system_one call.",
        "scenario_snapshots": snapshots,
    })
    fields = [
        "scenario_id", "scenario_type", "repeat_index", "modifications_json",
        "designated_fastest_cpu_edge", "action", "selected_destination", "model_choice_raw",
        "valid_laya_decision", "fallback_used", "fallback_reason", "confidence",
        "answer_confidence", "inference_latency_ms",
        *[f"prob_{label}" for label in DESTINATIONS],
    ]
    _write_csv(output_dir / "scenario_predictions.csv", result_rows, fields)
    (output_dir / "counterfactual_report.md").write_text(
        _make_report(args, output_dir, metadata, summaries), encoding="utf-8"
    )
    return output_dir


def _make_report(args, output_dir: Path, metadata: dict[str, Any],
                 summaries: dict[str, Any]) -> str:
    rows = []
    for scenario_id, result in summaries.items():
        rows.append(
            f"| {scenario_id} | {result['valid_predictions']}/{result['predictions']} | "
            f"{result['valid_selection_counts']} | {result['mean_probability_by_destination']} | "
            f"{result['fraction_selecting_designated_fastest_cpu_edge']} | "
            f"{result['inference_latency_ms']['median_ms']} |"
        )
    return f"""# LAYA Counterfactual Operating-Condition Diagnostic

## Setup

- Model: `{args.model}`; package `{metadata['package_version'] or 'not reported'}`.
- Checkpoint revision/hash: unavailable through the configured loader; not inferred.
- Device/backend: `{args.device}` / `{args.backend}`.
- Hardware: `{json.dumps(metadata['hardware'], sort_keys=True)}`.
- Seed: {args.seed}; repeats: {args.repeats} per scenario; warm-ups: {args.warmup}.
- State source: {metadata['state_origin']['source']}; task attributes are simulator-generated. No Alibaba task records are created or used by this diagnostic.
- The canonical typed-choice question and action mapping are unchanged from `LAYAAgent`.
- Total measured calls: {metadata['total_measured_predictions']} using one loaded model instance.
- Model loading time: `{metadata['model_load_latency_ms']}` ms; warm-up wall times (first may include loading): `{metadata['warmup_wall_latency_ms']}` ms.

## Scenario method

The baseline is a state returned by `MECEnvironment`. Each counterfactual is a
copy of that state; no action is executed. CPU-speed changes are reflected in
both each raw server snapshot and its matching four-feature numeric server slot,
and are then checked against the serialized structured LAYA state. Congestion
probes change queue length, estimated wait, derived occupancy, and corresponding
numeric fields together. Queue lengths are constrained to `0..capacity`.
Task attributes and network/channel fields remain fixed in every scenario.

The local-favourable state is a synthetic probe that changes local CPU speed,
local queue/wait, and its queue-slot availability proxy. The four identity
rotations keep the original CPU-speed multiset and rotate its assignment across
the fixed Edge IDs.

## Results

| Scenario | Valid predictions | Valid destination counts | Mean probabilities by destination | Fraction selecting designated fastest CPU edge (descriptive) | Median inference ms |
|---|---:|---|---|---:|---:|
{chr(10).join(rows)}

This is a descriptive comparison to the scenario's designated fastest-CPU
server, not a label of the correct or optimal action. CPU speed alone does not
establish the best offloading destination. Probability outputs and fallback
counts are also in `scenario_predictions.csv` and `counterfactual_summary.json`.

## Interpretation limits

- These are model-sensitivity diagnostics, not system-performance experiments.
- A changed choice or probability does not establish that the action is better.
- Queue, wait, CPU speed, local availability, and shared network conditions all
  affect a real decision; probes isolate selected changes and are not intended
  to encode an optimal policy.
- LAYA confidence outputs are not calibrated MEC correctness probabilities.
- The report should be interpreted with the exact inputs in `input_snapshots.json`.
- No fine-tuning, weight update, training, or external API call is part of this experiment.

## Artifacts

Directory: `{output_dir}`

- `validation_metadata.json`
- `scenario_predictions.csv`
- `counterfactual_summary.json`
- `input_snapshots.json`
- `counterfactual_report.md`
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe LAYA sensitivity to edge-server counterfactual states.")
    parser.add_argument("--model", default=os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya"))
    parser.add_argument("--device", default=os.getenv("LAYA_DEVICE", "cuda"))
    parser.add_argument("--backend", default=os.getenv("LAYA_BACKEND", "eager"))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fallback-action", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    output = run_counterfactual(args)
    print(f"LAYA counterfactual artifacts: {output}")


if __name__ == "__main__":
    main()
