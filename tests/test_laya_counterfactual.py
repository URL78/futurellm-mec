from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from agents.laya_agent import LAYAAgent, structured_state
from experiments import validate_laya_counterfactual as counterfactual
from experiments.validate_laya_inference import build_simulator_state


class CounterfactualFakeModel:
    def __init__(self):
        self.calls = []

    def system_one(self, state, questions):
        self.calls.append((state, questions))
        choices = list(questions["destination"]["criteria"])
        chosen = choices[0]
        return {"answers": {"destination": {
            "choice": chosen,
            "probabilities": {label: (0.6 if label == chosen else 0.1) for label in choices},
            "confidence": 0.8,
            "answer_confidence": 0.6,
        }}}


@pytest.fixture
def base_state():
    state, _ = build_simulator_state(42)
    return state


def test_counterfactual_scenario_set_and_fixed_fields(base_state):
    scenarios = counterfactual.build_counterfactual_scenarios(base_state)
    assert len(scenarios) == 12
    by_id = {scenario["scenario_id"]: scenario for scenario in scenarios}
    assert set(by_id) == {
        "baseline_current_cpu_ranking", "edge1_fastest", "edge2_fastest",
        "edge3_fastest", "edge4_fastest", "edge3_congested_edge1_idle",
        "all_edges_congested", "local_device_comparatively_favourable",
        "server_identity_rotation_0", "server_identity_rotation_1",
        "server_identity_rotation_2", "server_identity_rotation_3",
    }
    for scenario in scenarios:
        state = scenario["state"]
        assert state["task"] == base_state["task"]
        assert state["channel"] == base_state["channel"]
        assert all(s["queue_length"] <= s["max_queue_length"] for s in state["servers"])
        if scenario["scenario_id"] != "local_device_comparatively_favourable":
            assert state["device"] == base_state["device"]
        if scenario["scenario_type"] == "cpu_speed_counterfactual":
            assert [s["queue_length"] for s in state["servers"]] == [
                s["queue_length"] for s in base_state["servers"]
            ]
            assert [s["estimated_wait_ms"] for s in state["servers"]] == [
                s["estimated_wait_ms"] for s in base_state["servers"]
            ]


@pytest.mark.parametrize("edge_id", [1, 2, 3, 4])
def test_fastest_cpu_scenario_matches_raw_structured_and_numeric_state(base_state, edge_id):
    scenarios = counterfactual.build_counterfactual_scenarios(base_state)
    scenario = next(s for s in scenarios if s["scenario_id"] == f"edge{edge_id}_fastest")
    speeds = [float(s["cpu_speed_ghz"]) for s in scenario["state"]["servers"]]
    assert int(np.argmax(speeds)) + 1 == edge_id
    structured = structured_state(scenario["state"])
    for server_id, (raw, encoded) in enumerate(zip(scenario["state"]["servers"], structured["servers"]), 1):
        assert encoded["cpu_speed_ghz"] == raw["cpu_speed_ghz"]
        assert scenario["state"]["numeric"][4 * (server_id - 1) + 3] == pytest.approx(raw["cpu_speed_ghz"] / 4)


def test_congestion_scenarios_keep_queue_wait_occupancy_and_numeric_consistent(base_state):
    scenarios = counterfactual.build_counterfactual_scenarios(base_state)
    edge3 = next(s for s in scenarios if s["scenario_id"] == "edge3_congested_edge1_idle")["state"]
    assert edge3["servers"][2]["queue_length"] == edge3["servers"][2]["max_queue_length"] - 1
    assert edge3["servers"][2]["estimated_wait_ms"] == 500.0
    assert edge3["servers"][0]["queue_length"] == 0
    assert edge3["servers"][0]["estimated_wait_ms"] == 0.0
    all_busy = next(s for s in scenarios if s["scenario_id"] == "all_edges_congested")["state"]
    for server in all_busy["servers"]:
        assert server["queue_length"] == server["max_queue_length"] - 1
        assert server["estimated_wait_ms"] == 500.0
        index = 4 * (server["server_id"] - 1)
        assert all_busy["numeric"][index] == pytest.approx(server["queue_length"] / server["max_queue_length"])
        assert all_busy["numeric"][index + 2] == 1.0


def test_identity_permutations_move_fastest_characteristic_across_ids(base_state):
    scenarios = counterfactual.build_counterfactual_scenarios(base_state)
    rotations = [s for s in scenarios if s["scenario_type"] == "server_identity_permutation"]
    original_speeds = sorted(s["cpu_speed_ghz"] for s in base_state["servers"])
    fastest_ids = set()
    for scenario in rotations:
        speeds = [s["cpu_speed_ghz"] for s in scenario["state"]["servers"]]
        assert sorted(speeds) == original_speeds
        fastest_ids.add(int(np.argmax(speeds)) + 1)
        assert scenario["modifications"]["same_cpu_speed_multiset_as_baseline"] is True
    assert fastest_ids == {1, 2, 3, 4}


def test_validation_artifacts_capture_actual_fake_model_inputs(tmp_path, monkeypatch):
    model = CounterfactualFakeModel()
    monkeypatch.setattr(counterfactual, "check_laya_dependency", lambda: None)
    monkeypatch.setattr(counterfactual, "_seed_runtime", lambda seed: {"seed": seed})
    monkeypatch.setattr(counterfactual, "_hardware_details", lambda device: {"requested_device": device})
    monkeypatch.setattr(
        counterfactual,
        "LAYAAgent",
        lambda **kwargs: LAYAAgent(**kwargs, model_loader=lambda *a, **kw: model),
    )
    args = type("Args", (), {
        "model": "mock-for-unit-test",
        "device": "cpu",
        "backend": "mock",
        "repeats": 30,
        "warmup": 1,
        "output_dir": tmp_path / "counterfactual-output",
        "seed": 42,
        "fallback_action": 0,
    })()
    output_dir = counterfactual.run_counterfactual(args)
    assert {p.name for p in output_dir.iterdir()} == {
        "validation_metadata.json", "counterfactual_summary.json",
        "input_snapshots.json", "scenario_predictions.csv", "counterfactual_report.md",
    }
    with (output_dir / "scenario_predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12 * 30
    with (output_dir / "input_snapshots.json").open(encoding="utf-8") as handle:
        snapshots = json.load(handle)["scenario_snapshots"]
    assert len(snapshots) == 12
    for index, item in enumerate(snapshots):
        call = model.calls[1 + index * 30]  # omit one warm-up prediction
        captured = item["snapshot"]
        assert captured["system_one_state_argument"] == call[0]
        assert captured["questions_argument"] == call[1]
        assert captured["serialized_payload"] == call[0]["text"]
        assert json.loads(captured["serialized_payload"]) == captured["structured_laya_state"]
        assert len(captured["edge_server_states"]) == 4
        if item["scenario_id"].startswith("edge") and item["scenario_id"].endswith("_fastest"):
            original_servers = captured["original_simulator_state"]["servers"]
            serialized = json.loads(captured["serialized_payload"])
            numeric = captured["original_simulator_state"]["numeric"]["values"]
            for edge_index, raw_server in enumerate(original_servers):
                assert serialized["servers"][edge_index]["cpu_speed_ghz"] == raw_server["cpu_speed_ghz"]
                assert numeric[4 * edge_index + 3] == pytest.approx(raw_server["cpu_speed_ghz"] / 4)
    assert "not a label" in (output_dir / "counterfactual_report.md").read_text(encoding="utf-8")
