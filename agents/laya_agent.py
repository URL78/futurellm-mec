"""Pretrained LAYA policy using its native typed-choice interface.

LAYA is imported and initialized only when this agent is asked to decide. The
simulator and other agents therefore remain usable without the optional package.
"""

from __future__ import annotations

import importlib
from importlib.util import find_spec
import copy
import json
import os
import time
from typing import Any

from agents.base_agent import BaseAgent


CHOICE_TO_ACTION = {
    "Local": 0,
    "Edge1": 1,
    "Edge2": 2,
    "Edge3": 3,
    "Edge4": 4,
}
ACTION_TO_CHOICE = {action: choice for choice, action in CHOICE_TO_ACTION.items()}
QUESTION_ID = "destination"


class LAYADependencyError(RuntimeError):
    """Raised only when the optional LAYA package itself is unavailable."""

DESTINATION_CRITERIA = {
    "Local": "Execute on the mobile device using its current local queue and estimated wait.",
    "Edge1": "Execute on Edge 1 using its current queue, occupancy and estimated wait.",
    "Edge2": "Execute on Edge 2 using its current queue, occupancy and estimated wait.",
    "Edge3": "Execute on Edge 3 using its current queue, occupancy and estimated wait.",
    "Edge4": "Execute on Edge 4 using its current queue, occupancy and estimated wait.",
}

QUESTION = {
    "type": "choice",
    "instructions": (
        "Choose exactly one execution destination for the current task. Use only the "
        "supplied task, device, shared network, and server information. Consider task "
        "CPU demand, input size, deadline duration, priority, estimated waits, queue "
        "availability, and shared network conditions. Occupancy is queue-plus-active "
        "task occupancy, not CPU utilization. Waits are simulator estimates, not "
        "measured completion times. No future arrivals are provided."
    ),
    "criteria": DESTINATION_CRITERIA,
}


def choice_to_action(choice: str) -> int:
    """Return the explicit simulator action for a named LAYA choice."""
    try:
        return CHOICE_TO_ACTION[choice]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid LAYA destination choice: {choice!r}") from exc


def action_to_choice(action: int) -> str:
    """Return the named destination for a valid simulator action index."""
    if isinstance(action, bool) or not isinstance(action, int) or action not in ACTION_TO_CHOICE:
        raise ValueError(f"Invalid simulator action index: {action!r}")
    return ACTION_TO_CHOICE[action]


def structured_state(state: dict[str, Any]) -> dict[str, Any]:
    """Copy only the current returned state fields supported by Stage F3.

    Missing required observations raise ValueError; no resource value is
    fabricated or silently filled with zero.
    """
    try:
        task = state["task"]
        device = state["device"]
        channel = state["channel"]
        raw_servers = state["servers"]
        if not task:
            raise ValueError("LAYA requires a current actionable task")
        if len(raw_servers) != 4:
            raise ValueError(f"LAYA adapter requires four server snapshots; got {len(raw_servers)}")

        servers = []
        seen_ids: set[int] = set()
        for server in raw_servers:
            sid = int(server["server_id"])
            if sid not in range(1, 5) or sid in seen_ids:
                raise ValueError(f"Expected unique server IDs 1..4; got {sid}")
            seen_ids.add(sid)
            servers.append({
                "id": f"Edge{sid}",
                "cpu_speed_ghz": float(server["cpu_speed_ghz"]),
                "waiting_queue_tasks": int(server["queue_length"]),
                "queue_capacity_tasks": int(server["max_queue_length"]),
                # Stage F3 defines utilisation as waiting+active occupancy / capacity.
                "occupancy_fraction": float(server["utilisation"]),
                "estimated_wait_ms": float(server["estimated_wait_ms"]),
            })
        servers.sort(key=lambda item: int(item["id"][4:]))

        return {
            "task": {
                "type": str(task["task_type"]),
                # Simulator convention: cpu_demand_cycles is billions of cycles.
                "cpu_demand_billions_cycles": float(task["cpu_demand_cycles"]),
                "input_size_kb": float(task["size_kb"]),
                "deadline_ms": float(task["deadline_ms"]),
                "priority": int(task["priority"]),
            },
            "device": {
                "cpu_speed_ghz": float(device["cpu_speed_ghz"]),
                "waiting_queue_tasks": int(device["local_queue_length"]),
                "estimated_wait_ms": float(device["local_wait_ms"]),
                # This is a queue-slot availability proxy, not CPU availability.
                "queue_slot_availability_fraction": float(device["local_cpu_available"]),
                "battery_fraction": float(device["battery_level"]),
            },
            "network": {
                "bandwidth_mbps": float(channel["bandwidth_mbps"]),
                "effective_bandwidth_mbps": float(channel["effective_bandwidth_mbps"]),
                "channel_quality": float(channel["channel_quality"]),
                "propagation_delay_ms": float(channel["propagation_delay_ms"]),
            },
            "servers": servers,
        }
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(("LAYA requires", "Expected unique", "LAYA adapter")):
            raise
        raise ValueError(f"Simulator state is missing or has invalid LAYA fields: {exc}") from exc


def _snapshot_value(value: Any) -> Any:
    """Convert the returned state to JSON while retaining ndarray type/shape."""
    if isinstance(value, dict):
        return {str(key): _snapshot_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_snapshot_value(item) for item in value]
    if hasattr(value, "tolist") and hasattr(value, "dtype") and hasattr(value, "shape"):
        return {
            "__type__": "numpy.ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "values": _snapshot_value(value.tolist()),
        }
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass
    return value


def check_laya_dependency() -> None:
    """Fail early with an actionable message, without importing/loading weights."""
    try:
        available = find_spec("laya") is not None
    except (ImportError, ValueError):
        available = False
    if not available:
        raise LAYADependencyError(
            "LAYA was selected, but package 'laya==0.5.6' is unavailable. "
            "Install the project's verified LAYA runtime in this environment "
            "and run on the configured model device; no substitute policy was selected."
        )


class LAYAAgent(BaseAgent):
    """Inference-only agent backed by ``laya.load(...).system_one(...)``."""

    def __init__(
        self,
        num_servers: int = 4,
        model_id: str | None = None,
        device: str | None = None,
        backend: str | None = None,
        fallback_action: int | None = None,
        model_loader=None,
        capture_input_snapshot: bool = False,
    ):
        if num_servers != 4:
            raise ValueError("This LAYA destination schema is defined for exactly four edge servers")
        super().__init__(num_servers, name="LAYAAgent")
        self.model_id = model_id or os.getenv("LAYA_MODEL_ID", "convaiinnovations/laya")
        self.device = device or os.getenv("LAYA_DEVICE", "cuda")
        self.backend = backend or os.getenv("LAYA_BACKEND", "eager")
        fallback = fallback_action
        if fallback is None:
            fallback = int(os.getenv("LAYA_FALLBACK_ACTION", "0"))
        if fallback not in range(5):
            raise ValueError("fallback_action must be an integer from 0 to 4")
        self.fallback_action = fallback
        self._model_loader = model_loader
        self.capture_input_snapshot = bool(capture_input_snapshot)
        self._model = None
        self._load_attempted = False
        self.model_load_latency_ms: float | None = None
        self.model_load_error: str | None = None
        self._reset_episode_stats()

    def _reset_episode_stats(self) -> None:
        self.total_decisions = 0
        self.valid_decisions = 0
        self.invalid_responses = 0
        self.fallback_decisions = 0
        self.model_failures = 0
        self.last_inference_latency_ms: float | None = None
        self.last_decision: dict[str, Any] | None = None
        self.last_input_snapshot: dict[str, Any] | None = None

    def reset(self) -> None:
        # Preserve the loaded model across episodes, reset only episode counters.
        self._reset_episode_stats()

    def _load_model_once(self):
        if self._model is not None:
            return self._model
        if self._load_attempted:
            return None
        self._load_attempted = True
        started = time.perf_counter_ns()
        try:
            if self._model_loader is not None:
                self._model = self._model_loader(self.model_id, device=self.device, backend=self.backend)
            else:
                try:
                    laya = importlib.import_module("laya")
                except ModuleNotFoundError as exc:
                    if exc.name == "laya":
                        self._load_attempted = False
                        raise LAYADependencyError(
                            "LAYA was selected, but package 'laya==0.5.6' is not installed. "
                            "Install the verified LAYA runtime before selecting this agent."
                        ) from exc
                    raise
                self._model = laya.load(self.model_id, device=self.device, backend=self.backend)
        except LAYADependencyError:
            raise
        except Exception as exc:
            self.model_failures += 1
            self.model_load_error = f"{type(exc).__name__}: {exc}"
            return None
        finally:
            self.model_load_latency_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return self._model

    def decide(self, state: dict[str, Any]) -> int:
        return self.decide_with_criteria(state, DESTINATION_CRITERIA)

    def decide_with_criteria(self, state: dict[str, Any], criteria: dict[str, str]) -> int:
        """Run the same typed-choice path with a supplied label order.

        This is exposed for controlled option-order validation; production
        ``decide`` always uses the canonical criteria order above.
        """
        if set(criteria) != set(CHOICE_TO_ACTION) or len(criteria) != 5:
            raise ValueError("Choice criteria must contain each of the five LAYA labels exactly once")
        self.total_decisions += 1
        self.last_inference_latency_ms = None
        selected = None
        valid = False
        error = None
        raw_choice = None
        probabilities = {label: None for label in CHOICE_TO_ACTION}
        confidence = None
        answer_confidence = None
        original_state_snapshot = (
            _snapshot_value(copy.deepcopy(state)) if self.capture_input_snapshot else None
        )
        structured = structured_state(state)
        model = self._load_model_once()
        question = dict(QUESTION)
        question["criteria"] = dict(criteria)
        if model is not None:
            # LAYA's public input contract is a state mapping with a text field;
            # the content is compact JSON of the structured, named simulator fields.
            model_state = {"text": json.dumps(structured, separators=(",", ":"), ensure_ascii=False)}
            questions = {QUESTION_ID: question}
            self.last_input_snapshot = {
                "passed_to_system_one": False,
                "original_simulator_state": original_state_snapshot,
                "task_attributes": copy.deepcopy(original_state_snapshot.get("task", {})),
                "device_state": copy.deepcopy(original_state_snapshot.get("device", {})),
                "edge_server_states": copy.deepcopy(original_state_snapshot.get("servers", [])),
                "network_channel_state": copy.deepcopy(original_state_snapshot.get("channel", {})),
                "structured_laya_state": copy.deepcopy(structured),
                "question_id": QUESTION_ID,
                "question": copy.deepcopy(question),
                "questions_argument": copy.deepcopy(questions),
                "system_one_state_argument": copy.deepcopy(model_state),
                "serialized_payload": model_state["text"],
            } if self.capture_input_snapshot else None
            if self.last_input_snapshot is not None:
                self.last_input_snapshot["passed_to_system_one"] = True
            started = time.perf_counter_ns()
            try:
                result = model.system_one(model_state, questions)
            except Exception as exc:
                self.last_inference_latency_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                self.model_failures += 1
                error = f"inference_error:{type(exc).__name__}: {exc}"
            else:
                self.last_inference_latency_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                try:
                    raw_choice = result["answers"][QUESTION_ID]["choice"]
                    selected = raw_choice
                    answer = result["answers"][QUESTION_ID]
                    raw_probabilities = answer.get("probabilities")
                    probabilities = {
                        label: (float(raw_probabilities[label])
                                if isinstance(raw_probabilities, dict)
                                and isinstance(raw_probabilities.get(label), (int, float))
                                else None)
                        for label in CHOICE_TO_ACTION
                    }
                    confidence = answer.get("confidence")
                    answer_confidence = answer.get("answer_confidence")
                    confidence = float(confidence) if isinstance(confidence, (int, float)) else None
                    answer_confidence = (float(answer_confidence)
                                         if isinstance(answer_confidence, (int, float)) else None)
                    valid = isinstance(selected, str) and selected in CHOICE_TO_ACTION
                    if not valid:
                        error = "invalid_choice_label"
                except (KeyError, TypeError, AttributeError):
                    error = "malformed_or_missing_choice_response"
                    selected = None
                    probabilities = {label: None for label in CHOICE_TO_ACTION}
                    confidence = None
                    answer_confidence = None
        else:
            self.last_input_snapshot = None
            probabilities = {label: None for label in CHOICE_TO_ACTION}
            confidence = None
            answer_confidence = None

        if valid:
            action = CHOICE_TO_ACTION[selected]
            self.valid_decisions += 1
        else:
            self.fallback_decisions += 1
            if model is not None and error and error != "invalid_choice_label":
                self.invalid_responses += 1
            elif model is not None and error == "invalid_choice_label":
                self.invalid_responses += 1
            action = self.fallback_action
            selected = ACTION_TO_CHOICE[action]

        self.last_decision = {
            "action": action,
            "selected_destination": selected,
            "model_choice_raw": raw_choice if isinstance(raw_choice, (str, int, float, bool)) else None,
            "probabilities": probabilities,
            "confidence": confidence,
            "answer_confidence": answer_confidence,
            "criteria_order": list(criteria),
            "valid_laya_decision": valid,
            "fallback_used": not valid,
            "fallback_reason": error or ("model_load_failed" if model is None else None),
            "inference_latency_ms": self.last_inference_latency_ms,
            "model_id": self.model_id,
            "device": self.device,
            "backend": self.backend,
        }
        return action

    def episode_summary(self) -> dict[str, Any]:
        total = self.total_decisions
        return {
            "model_id": self.model_id,
            "device": self.device,
            "backend": self.backend,
            "fallback_action": self.fallback_action,
            "model_load_latency_ms": self.model_load_latency_ms,
            "model_load_error": self.model_load_error,
            "total_decisions": total,
            "valid_decisions": self.valid_decisions,
            "invalid_responses": self.invalid_responses,
            "fallback_decisions": self.fallback_decisions,
            "model_failures": self.model_failures,
            "valid_decision_percentage": 100.0 * self.valid_decisions / total if total else None,
        }
