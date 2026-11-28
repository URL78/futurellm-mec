"""Dedicated inference-only validation of pretrained LAYA on MEC states.

Example for the Lightning AI Tesla T4 (30 repeat calls per condition; five
choice orders, no 120-permutation sweep):

    python experiments/validate_laya_inference.py --model convaiinnovations/laya \
      --device cuda --backend eager --repeats 30 --warmup 3 --seed 42

The script uses LAYAAgent for all model calls. Its starting state is returned
by MECEnvironment; sensitivity cases are clearly marked controlled copies.
Existing result files are never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.metadata
import json
import os
import platform
import random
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
    action_to_choice,
    check_laya_dependency,
    choice_to_action,
)
from simulator.environment import MECEnvironment


DESTINATIONS = tuple(CHOICE_TO_ACTION)
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "results" / "laya_validation"


def validate_action_mapping() -> dict[str, int]:
    """Check both explicit mappings and reject invalid labels/indexes."""
    if len(CHOICE_TO_ACTION) != 5 or len(ACTION_TO_CHOICE) != 5:
        raise AssertionError("Expected exactly five named destinations and actions")
    for label, action in CHOICE_TO_ACTION.items():
        if choice_to_action(label) != action or action_to_choice(action) != label:
            raise AssertionError(f"Inconsistent bidirectional mapping for {label}")
    if set(CHOICE_TO_ACTION.values()) != set(range(5)):
        raise AssertionError("Action mapping must cover indices 0..4 exactly")
    if not _raises_value_error(choice_to_action, "NotADestination"):
        raise AssertionError("Invalid choice labels must be rejected")
    if not _raises_value_error(action_to_choice, 5):
        raise AssertionError("Invalid action indices must be rejected")
    return dict(CHOICE_TO_ACTION)


def summarize_latencies(values: list[float | None]) -> dict[str, Any]:
    """Summarize observed call latencies in ms; SD is sample SD (ddof=1)."""
    array = np.asarray([float(v) for v in values if v is not None], dtype=np.float64)
    if not array.size:
        return {"count": 0, "mean_ms": None, "median_ms": None, "std_sample_ms": None,
                "p95_ms": None, "p99_ms": None, "min_ms": None, "max_ms": None}
    return {
        "count": int(array.size),
        "mean_ms": float(np.mean(array)),
        "median_ms": float(np.percentile(array, 50, method="linear")),
        "std_sample_ms": float(np.std(array, ddof=1)) if array.size > 1 else None,
        "p95_ms": float(np.percentile(array, 95, method="linear")),
        "p99_ms": float(np.percentile(array, 99, method="linear")),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
        "percentile_convention": "NumPy linear percentile (Hyndman-Fan Type 7)",
    }


def repeatability_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in records if row.get("valid_laya_decision")]
    counts = {label: sum(row.get("selected_destination") == label for row in valid)
              for label in DESTINATIONS}
    n = len(valid)
    probability_stats = {}
    for label in DESTINATIONS:
        vals = [row.get(f"prob_{label}") for row in valid]
        vals = [float(value) for value in vals if value is not None]
        probability_stats[label] = {
            "n": len(vals),
            "mean": float(np.mean(vals)) if vals else None,
            "std_sample": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "min": float(np.min(vals)) if vals else None,
            "max": float(np.max(vals)) if vals else None,
            "range_percentage_points": (100.0 * (max(vals) - min(vals))) if vals else None,
        }
    modal_count = max(counts.values(), default=0)
    return {
        "predictions": len(records),
        "valid_predictions": n,
        "fallback_predictions": len(records) - n,
        "valid_decision_agreement_rate": modal_count / n if n else None,
        "agreement_definition": "fraction of valid decisions matching the modal selected destination",
        "selection_frequency_valid_only": {
            label: {"count": count, "fraction": count / n if n else None}
            for label, count in counts.items()
        },
        "probability_variation_identical_input": probability_stats,
    }


def summarize_option_orders(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for order_name in sorted({row["order_name"] for row in rows}):
        subset = [row for row in rows if row["order_name"] == order_name]
        valid = [row for row in subset if row.get("valid_laya_decision")]
        semantic_counts = {label: sum(row.get("selected_destination") == label for row in valid)
                           for label in DESTINATIONS}
        position_counts = {
            str(position): sum(row.get("selected_position_one_based") == position for row in valid)
            for position in range(1, 6)
        }
        summary[order_name] = {
            "predictions": len(subset),
            "valid_predictions": len(valid),
            "semantic_destination_counts": semantic_counts,
            "selected_position_counts_one_based": position_counts,
            "modal_semantic_agreement_rate": (
                max(semantic_counts.values()) / len(valid) if valid else None
            ),
        }
    return summary


def build_option_orders(seed: int) -> list[tuple[str, tuple[str, ...]]]:
    """Original, reverse, and three deterministic distinct shuffled orders."""
    original = tuple(DESTINATIONS)
    orders: list[tuple[str, tuple[str, ...]]] = [
        ("original", original),
        ("reverse", tuple(reversed(original))),
    ]
    rng = random.Random(seed)
    seen = {original, tuple(reversed(original))}
    while len(orders) < 5:
        candidate = list(original)
        rng.shuffle(candidate)
        candidate_tuple = tuple(candidate)
        if candidate_tuple not in seen:
            seen.add(candidate_tuple)
            orders.append((f"seeded_permutation_{len(orders) - 1}", candidate_tuple))
    return orders


def build_sensitivity_probes(base: dict[str, Any]) -> list[dict[str, Any]]:
    """Create paired one-factor copies; values are synthetic diagnostic probes."""
    server1 = base["servers"][0]
    base_cpu = float(base["task"]["cpu_demand_billions_cycles"])
    cases = [
        ("edge1_queue_length", "low", 0, lambda s, v: s["servers"][0].__setitem__("waiting_queue_tasks", v)),
        ("edge1_queue_length", "high", int(server1["queue_capacity_tasks"]),
         lambda s, v: s["servers"][0].__setitem__("waiting_queue_tasks", v)),
        ("edge1_estimated_wait_ms", "low", 0.0,
         lambda s, v: s["servers"][0].__setitem__("estimated_wait_ms", v)),
        ("edge1_estimated_wait_ms", "high", max(100.0, float(server1["estimated_wait_ms"]) + 100.0),
         lambda s, v: s["servers"][0].__setitem__("estimated_wait_ms", v)),
        ("channel_quality", "poor", 0.2, lambda s, v: s["network"].__setitem__("channel_quality", v)),
        ("channel_quality", "good", 1.0, lambda s, v: s["network"].__setitem__("channel_quality", v)),
        ("input_size_kb", "small", 50.0,
         lambda s, v: s["task"].__setitem__("input_size_kb", v)),
        ("input_size_kb", "large", 1500.0,
         lambda s, v: s["task"].__setitem__("input_size_kb", v)),
        ("cpu_demand_billions_cycles", "low", 0.2,
         lambda s, v: s["task"].__setitem__("cpu_demand_billions_cycles", v)),
        ("cpu_demand_billions_cycles", "high", 1.2,
         lambda s, v: s["task"].__setitem__("cpu_demand_billions_cycles", v)),
        ("deadline_ms", "tight", 20.0,
         lambda s, v: s["task"].__setitem__("deadline_ms", v)),
        ("deadline_ms", "relaxed", 200.0,
         lambda s, v: s["task"].__setitem__("deadline_ms", v)),
    ]
    probes = []
    for factor, condition, value, setter in cases:
        state = copy.deepcopy(base)
        setter(state, value)
        probes.append({
            "factor": factor,
            "condition": condition,
            "probe_value": value,
            "probe_state": state,
            "changed_field_only": True,
            "synthetic_probe": True,
        })
    return probes


def _seed_runtime(seed: int) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    result = {"python_seeded": True, "numpy_seeded": True, "torch_seeded": False,
              "cuda_seeded": False}
    try:
        import torch
    except ImportError:
        return result
    torch.manual_seed(seed)
    result["torch_seeded"] = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        result["cuda_seeded"] = True
    return result


def _hardware_details(device: str) -> dict[str, Any]:
    details: dict[str, Any] = {"requested_device": device, "gpu_name": None,
                               "cuda_available": None}
    try:
        import torch
        details["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            details["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        details["torch_available"] = False
    return details


def build_simulator_state(seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Obtain an actionable state through MECEnvironment's normal state path."""
    env = MECEnvironment(
        num_servers=4, arrival_rate=30.0, arrival_pattern="poisson",
        time_step_ms=10.0, episode_length=600, seed=seed,
    )
    state = env.reset()
    for _ in range(600):
        if state.get("task"):
            return state, {
                "source": "MECEnvironment returned state",
                "workload_mode": "synthetic TaskGenerator; no Alibaba trace attached",
                "task_attributes": "simulator-generated, not Alibaba task records",
                "environment_seed": seed,
                "steps_until_actionable_state": int(state["step"]),
            }
        state, _, done, _ = env.step(0)
        if done:
            break
    raise RuntimeError("Could not produce an actionable simulator state within 600 steps")


def _answer_row(prefix: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    row = {**prefix}
    row.update({
        "selected_destination": decision.get("selected_destination"),
        "model_choice_raw": decision.get("model_choice_raw"),
        "valid_laya_decision": decision.get("valid_laya_decision"),
        "fallback_used": decision.get("fallback_used"),
        "fallback_reason": decision.get("fallback_reason"),
        "inference_latency_ms": decision.get("inference_latency_ms"),
        "confidence": decision.get("confidence"),
        "answer_confidence": decision.get("answer_confidence"),
    })
    probabilities = decision.get("probabilities") or {}
    for label in DESTINATIONS:
        row[f"prob_{label}"] = probabilities.get(label)
    return row


def _paired_probability_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        grouped.setdefault(row["factor"], {}).setdefault(row["condition"], []).append(row)
    deltas = []
    for factor, conditions in grouped.items():
        if "low" in conditions and "high" in conditions:
            low_name, high_name = "low", "high"
        elif "poor" in conditions and "good" in conditions:
            low_name, high_name = "poor", "good"
        elif "small" in conditions and "large" in conditions:
            low_name, high_name = "small", "large"
        elif "tight" in conditions and "relaxed" in conditions:
            low_name, high_name = "tight", "relaxed"
        else:
            continue
        low_means, high_means = {}, {}
        for label in DESTINATIONS:
            low_values = [r[f"prob_{label}"] for r in conditions[low_name]
                          if r.get(f"prob_{label}") is not None]
            high_values = [r[f"prob_{label}"] for r in conditions[high_name]
                           if r.get(f"prob_{label}") is not None]
            low_means[label] = float(np.mean(low_values)) if low_values else None
            high_means[label] = float(np.mean(high_values)) if high_values else None
        deltas.append({
            "factor": factor,
            "reference_condition": low_name,
            "comparison_condition": high_name,
            "mean_probability_change_percentage_points": {
                label: (100.0 * (high_means[label] - low_means[label])
                        if high_means[label] is not None and low_means[label] is not None else None)
                for label in DESTINATIONS
            },
            "mean_probabilities_reference": low_means,
            "mean_probabilities_comparison": high_means,
        })
    return deltas


def _unique_output_dir(requested: Path, use_default: bool) -> Path:
    requested = requested.resolve()
    if use_default:
        requested.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = requested / f"run-{stamp}"
        path.mkdir(exist_ok=False)
        return path
    requested.mkdir(parents=True, exist_ok=False)
    return requested


def _json_dump(path: Path, value: Any) -> None:
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(v) for v in obj]
        if isinstance(obj, np.generic):
            return clean(obj.item())
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj
    with path.open("w", encoding="utf-8") as handle:
        json.dump(clean(value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_validation(args) -> Path:
    if args.repeats < 30:
        raise ValueError("--repeats must be at least 30 for the repeatability experiment")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    validate_action_mapping()
    seed_info = _seed_runtime(args.seed)
    check_laya_dependency()
    actual_state, state_origin = build_simulator_state(args.seed)
    output_dir = _unique_output_dir(
        Path(args.output_dir or DEFAULT_OUTPUT_ROOT), args.output_dir is None
    )
    agent = LAYAAgent(
        model_id=args.model,
        device=args.device,
        backend=args.backend,
        fallback_action=args.fallback_action,
        capture_input_snapshot=True,
    )
    from agents.laya_agent import structured_state
    base_structured = structured_state(actual_state)

    warmup_rows = []
    import time
    for index in range(args.warmup):
        wall_start = time.perf_counter_ns()
        agent.decide(actual_state)
        wall_ms = (time.perf_counter_ns() - wall_start) / 1_000_000.0
        warmup_rows.append({
            "warmup_index": index + 1,
            "decision": agent.last_decision,
            "wall_latency_ms_including_first_load_if_applicable": wall_ms,
        })

    repeat_rows = []
    base_input_snapshot = None
    for index in range(args.repeats):
        agent.decide(actual_state)
        repeat_rows.append(_answer_row({"repeat_index": index + 1}, agent.last_decision))
        if index == 0:
            base_input_snapshot = copy.deepcopy(agent.last_input_snapshot)
    repeat_stats = repeatability_summary(repeat_rows)

    sensitivity_rows = []
    sensitivity_input_snapshots = []
    probe_specs = build_sensitivity_probes(base_structured)
    # Each call reuses the same production state conversion/inference adapter.
    for probe in probe_specs:
        for repeat_index in range(args.repeats):
            # Adapter expects the raw environment state. Modify one source field,
            # leaving numeric/unused/private state content untouched.
            probe_raw = copy.deepcopy(actual_state)
            factor, condition, value = probe["factor"], probe["condition"], probe["probe_value"]
            if factor == "edge1_queue_length":
                probe_raw["servers"][0]["queue_length"] = int(value)
            elif factor == "edge1_estimated_wait_ms":
                probe_raw["servers"][0]["estimated_wait_ms"] = float(value)
            elif factor == "channel_quality":
                probe_raw["channel"]["channel_quality"] = float(value)
            elif factor == "input_size_kb":
                probe_raw["task"]["size_kb"] = float(value)
            elif factor == "cpu_demand_billions_cycles":
                probe_raw["task"]["cpu_demand_cycles"] = float(value)
            elif factor == "deadline_ms":
                probe_raw["task"]["deadline_ms"] = float(value)
            agent.decide(probe_raw)
            sensitivity_rows.append(_answer_row({
                "factor": factor, "condition": condition, "probe_value": value,
                "repeat_index": repeat_index + 1, "synthetic_probe": True,
            }, agent.last_decision))
            if repeat_index == 0:
                sensitivity_input_snapshots.append({
                    "factor": factor,
                    "condition": condition,
                    "probe_value": value,
                    "synthetic_probe": True,
                    "input_snapshot": copy.deepcopy(agent.last_input_snapshot),
                })
    sensitivity_deltas = _paired_probability_deltas(sensitivity_rows)

    order_rows = []
    option_order_input_snapshots = []
    order_definitions = build_option_orders(args.seed)
    for order_name, labels in order_definitions:
        ordered_criteria = {label: DESTINATION_CRITERIA[label] for label in labels}
        for repeat_index in range(args.repeats):
            agent.decide_with_criteria(actual_state, ordered_criteria)
            decision = agent.last_decision
            selected = decision.get("model_choice_raw") if decision.get("valid_laya_decision") else None
            order_rows.append(_answer_row({
                "order_name": order_name,
                "option_order": "|".join(labels),
                "selected_position_zero_based": labels.index(selected) if selected in labels else None,
                "selected_position_one_based": labels.index(selected) + 1 if selected in labels else None,
                "repeat_index": repeat_index + 1,
            }, decision))
            if repeat_index == 0:
                option_order_input_snapshots.append({
                    "order_name": order_name,
                    "labels_in_order": list(labels),
                    "input_snapshot": copy.deepcopy(agent.last_input_snapshot),
                })
    option_order_summary = summarize_option_orders(order_rows)

    package_version = None
    try:
        package_version = importlib.metadata.version("laya")
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    hardware = _hardware_details(args.device)

    def observed_latencies(rows):
        return [row["inference_latency_ms"] for row in rows
                if row.get("inference_latency_ms") is not None]

    latency_summary = {
        "model_load_latency_ms": agent.model_load_latency_ms,
        "warmup_inference_latency": summarize_latencies([
            row["decision"].get("inference_latency_ms") for row in warmup_rows
        ]),
        "repeatability_inference_latency": summarize_latencies(observed_latencies(repeat_rows)),
        "state_sensitivity_inference_latency": summarize_latencies(observed_latencies(sensitivity_rows)),
        "option_order_inference_latency": summarize_latencies(observed_latencies(order_rows)),
        "warmup_wall_times_including_load_if_first_call": summarize_latencies([
            row["wall_latency_ms_including_first_load_if_applicable"] for row in warmup_rows
        ]),
        "latency_semantics": "system_one call duration only; loading measured separately; wall warm-up may include first load",
    }
    action_audit = {
        "mapping": validate_action_mapping(),
        "labels_tested": len(CHOICE_TO_ACTION),
        "mapping_passed": True,
        "invalid_label_rejected": _raises_value_error(choice_to_action, "Edge9"),
        "missing_label_rejected": _raises_value_error(choice_to_action, None),
        "invalid_action_rejected": _raises_value_error(action_to_choice, 5),
    }
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model,
        "package_version": package_version,
        "pytorch_version": torch_version,
        "platform": platform.platform(),
        "checkpoint_revision": None,
        "checkpoint_sha256": None,
        "checkpoint_identity_note": "Not exposed by the configured public loader in this script; not inferred or fabricated.",
        "device": args.device,
        "backend": args.backend,
        "hardware": hardware,
        "seed": args.seed,
        "runtime_seed_status": seed_info,
        "repeats_per_condition": args.repeats,
        "warmup_predictions": args.warmup,
        "question_id": "destination",
        "question": QUESTION,
        "option_orders": [{"name": name, "labels": list(labels)} for name, labels in order_definitions],
        "state_origin": state_origin,
        "base_structured_state": base_structured,
        "sensitivity_probe_design": [
            {key: probe[key] for key in ("factor", "condition", "probe_value", "synthetic_probe")}
            for probe in probe_specs
        ],
        "sensitivity_mean_probability_deltas_percentage_points": sensitivity_deltas,
        "repeatability_summary": repeat_stats,
        "option_order_summary": option_order_summary,
        "configuration": {
            "warmup_not_in_repeat_latency_statistics": True,
            "native_typed_choice": True,
            "uses_existing_laya_agent": True,
            "uses_alibaba_trace": False,
            "all_120_permutations": False,
            "option_orders_tested": len(order_definitions),
            "total_measured_predictions_excluding_warmup": (
                args.repeats * (1 + len(probe_specs) + len(order_definitions))
            ),
        },
        "agent_episode_summary": agent.episode_summary(),
    }
    _json_dump(output_dir / "validation_metadata.json", metadata)
    _json_dump(output_dir / "input_snapshot.json", {
        "schema_version": "laya-input-snapshot-v1",
        "capture_note": (
            "Arguments copied by LAYAAgent immediately before system_one. "
            "The original numeric ndarray is represented with its dtype, shape, and exact values."
        ),
        "base_repeatability_input": base_input_snapshot,
        "state_sensitivity_representative_inputs": sensitivity_input_snapshots,
        "option_order_representative_inputs": option_order_input_snapshots,
    })

    repeat_fields = ["repeat_index", "selected_destination", "model_choice_raw",
                     "valid_laya_decision", "fallback_used", "fallback_reason",
                     "inference_latency_ms", "confidence", "answer_confidence",
                     *[f"prob_{label}" for label in DESTINATIONS]]
    _write_csv(output_dir / "repeatability_results.csv", repeat_rows, repeat_fields)
    sensitivity_fields = ["factor", "condition", "probe_value", "repeat_index",
                          "synthetic_probe", "selected_destination", "model_choice_raw",
                          "valid_laya_decision", "fallback_used", "fallback_reason",
                          "inference_latency_ms", "confidence", "answer_confidence",
                          *[f"prob_{label}" for label in DESTINATIONS]]
    _write_csv(output_dir / "state_sensitivity_results.csv", sensitivity_rows, sensitivity_fields)
    order_fields = ["order_name", "option_order", "selected_position_zero_based",
                    "selected_position_one_based", "repeat_index", "selected_destination",
                    "model_choice_raw", "valid_laya_decision", "fallback_used",
                    "fallback_reason", "inference_latency_ms", "confidence",
                    "answer_confidence", *[f"prob_{label}" for label in DESTINATIONS]]
    _write_csv(output_dir / "option_order_results.csv", order_rows, order_fields)
    _json_dump(output_dir / "latency_summary.json", latency_summary)

    report = _make_report(
        args, output_dir, metadata, repeat_stats, sensitivity_rows, sensitivity_deltas,
        order_rows, latency_summary, action_audit,
    )
    (output_dir / "validation_report.md").write_text(report, encoding="utf-8")
    return output_dir


def _raises_value_error(func, value) -> bool:
    try:
        func(value)
    except ValueError:
        return True
    return False


def _make_report(args, output_dir, metadata, repeat_stats, sensitivity_rows, sensitivity_deltas,
                 order_rows, latency, action_audit) -> str:
    order_summary = []
    order_metrics = metadata["option_order_summary"]
    for order in metadata["option_orders"]:
        rows = [r for r in order_rows if r["order_name"] == order["name"]]
        record = order_metrics[order["name"]]
        order_summary.append(
            f"- `{order['name']}` (`{' → '.join(order['labels'])}`): "
            f"{record['valid_predictions']}/{len(rows)} valid; "
            f"semantic counts {record['semantic_destination_counts']}; "
            f"selected positions (1-based) {record['selected_position_counts_one_based']}."
        )
    sensitivity_lines = [
        f"- `{entry['factor']}` ({entry['reference_condition']} → {entry['comparison_condition']}): "
        + ", ".join(
            f"{label} {value:+.3f} pp" if value is not None else f"{label} unavailable"
            for label, value in entry["mean_probability_change_percentage_points"].items()
        )
        for entry in sensitivity_deltas
    ]
    sensitivity_selection_lines = []
    for factor in sorted({probe["factor"] for probe in metadata["sensitivity_probe_design"]}):
        for condition in sorted({probe["condition"] for probe in metadata["sensitivity_probe_design"]
                                 if probe["factor"] == factor}):
            rows = [row for row in sensitivity_rows
                    if row.get("factor") == factor and row.get("condition") == condition]
            counts = {label: sum(row.get("valid_laya_decision") and
                                 row.get("selected_destination") == label for row in rows)
                      for label in DESTINATIONS}
            if rows:
                sensitivity_selection_lines.append(
                    f"- `{factor}` / `{condition}`: {sum(row.get('valid_laya_decision') for row in rows)} "
                    f"valid of {len(rows)}; semantic destination counts {counts}."
                )
    probe_values = "; ".join(
        f"{probe['factor']} {probe['condition']}={probe['probe_value']}"
        for probe in metadata["sensitivity_probe_design"]
    )
    return f"""# LAYA Inference Validation

## Model and hardware

- Model/checkpoint ID: `{args.model}`
- Installed package version: `{metadata['package_version'] or 'unavailable'}`
- Checkpoint revision/hash: unavailable from the configured loader; no value inferred.
- Requested runtime: device `{args.device}`, backend `{args.backend}`.
- Hardware probe: `{json.dumps(metadata['hardware'], sort_keys=True)}`
- Seed: `{args.seed}`. Python/NumPy and available PyTorch RNGs were seeded; this does not guarantee deterministic model behavior.
- State origin: `{metadata['state_origin']['source']}`. The task and task attributes are simulator-generated; no Alibaba trace or actual Alibaba task record is used in this inference validation.

The experiment uses `LAYAAgent` and its native typed `choice` question. It does
not fine-tune or update model weights. LAYA's `confidence` values are model
outputs and are not calibrated MEC correctness probabilities.

## Method

- Warm-up predictions: {args.warmup}; excluded from the measured repeatability latency distribution.
- Repeats per condition: {args.repeats} (minimum enforced: 30).
- Repeatability uses the exact same returned simulator state and canonical question.
- State sensitivity uses paired controlled copies with one source field changed at a time. These are synthetic diagnostic probes, not observed workload states; unchanged derived fields are intentionally held fixed to isolate the named input field.
- Option order uses the original order, reverse order, and three deterministic seed-generated permutations. Each tested order is repeated {args.repeats} times; the full 120 permutations are not run.
- Inference latency is the `system_one` call duration. Model loading is measured separately. The first warm-up wall time can include loading.
- Percentiles use NumPy's linear Type 7 convention; standard deviation is sample SD (`ddof=1`). Probability changes are high/comparison mean minus low/reference mean, in percentage points.

## Repeatability

- Valid repeated predictions: {repeat_stats['valid_predictions']} / {repeat_stats['predictions']}; fallbacks: {repeat_stats['fallback_predictions']}.
- Modal-decision agreement among valid predictions: {repeat_stats['valid_decision_agreement_rate']}.
- Per-destination counts/fractions: `{json.dumps(repeat_stats['selection_frequency_valid_only'], sort_keys=True)}`.
- Probability variation for each destination (range in percentage points and sample SD) is in `validation_metadata.json` under `repeatability_summary.probability_variation_identical_input`.

Agreement is descriptive for this fixed state and runtime. It does not establish general deterministic inference or correctness.

## Action mapping

Mapping validation passed: `{json.dumps(action_audit, sort_keys=True)}`. Invalid labels and action indices are rejected by the mapping utilities; the model is not manipulated to force particular destination selections.

## State sensitivity

Controlled probe values: {probe_values}.

Mean probability changes, comparison minus reference:

{chr(10).join(sensitivity_lines) if sensitivity_lines else '- No probability deltas were available (for example, if the runtime returned no valid probability maps).'}

Review `state_sensitivity_results.csv` for each individual output, probability,
confidence, latency, and fallback. A probability change or selected-action change
does not prove that the decision became better. This probe isolates supplied
fields; some changed values may not be mutually consistent with fields held fixed.

Selected semantic destinations by condition:

{chr(10).join(sensitivity_selection_lines) if sensitivity_selection_lines else '- No valid LAYA choices were recorded for the sensitivity probes.'}

## Option-order sensitivity

{chr(10).join(order_summary)}

Compare semantic destination frequencies and probabilities across orders with
selected positions. A position effect should be concluded only from the recorded
repeated observations, not from one changed answer.

## Inference overhead

- Model loading: `{latency['model_load_latency_ms']}` ms.
- Warm-up inference: `{json.dumps(latency['warmup_inference_latency'], sort_keys=True)}`.
- Warm-up wall duration (the first call can include load): `{json.dumps(latency['warmup_wall_times_including_load_if_first_call'], sort_keys=True)}`.
- Measured repeated inference: `{json.dumps(latency['repeatability_inference_latency'], sort_keys=True)}`.
- State sensitivity inference: `{json.dumps(latency['state_sensitivity_inference_latency'], sort_keys=True)}`.
- Option-order inference: `{json.dumps(latency['option_order_inference_latency'], sort_keys=True)}`.

These wall-clock figures are runtime-specific and separate from simulated task
response time. No real-time or deployment-feasibility claim follows without
comparing the target hardware measurements with the intended decision deadlines.

## Limitations

1. The simulator state is generated without Alibaba trace replay; the task and its attributes are synthetic simulator inputs. The probe tests model response to represented fields, not trace generalization.
2. State-field probes deliberately hold other fields fixed, so they are feature-isolation diagnostics rather than fully self-consistent MEC operating points.
3. Checkpoint revision/hash is unavailable through the configured public loading path and is recorded as null.
4. This experiment does not measure task completion outcomes or establish decision quality, optimality, or policy superiority.
5. Results apply to the recorded model/runtime/device/backend and seed. RNG seeding does not by itself prove deterministic inference.

## Artifacts

Output directory: `{output_dir}`

- `validation_metadata.json`
- `input_snapshot.json` — captured simulator state, structured input, exact question/options/order, and serialized `system_one` payload for the base call, one representative of each sensitivity condition, and each option order.
- `repeatability_results.csv`
- `state_sensitivity_results.csv`
- `option_order_results.csv`
- `latency_summary.json`
- `validation_report.md`
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate pretrained LAYA inference repeatability and input sensitivity.")
    parser.add_argument("--model", default=os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya"))
    parser.add_argument("--device", default=os.getenv("LAYA_DEVICE", "cuda"))
    parser.add_argument("--backend", default=os.getenv("LAYA_BACKEND", "eager"))
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="New, non-existing run directory; default creates a timestamped child under experiments/results/laya_validation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fallback-action", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    out = run_validation(args)
    print(f"LAYA inference validation artifacts: {out}")


if __name__ == "__main__":
    main()
