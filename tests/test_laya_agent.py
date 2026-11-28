from __future__ import annotations

import pytest

from agents.laya_agent import (
    ACTION_TO_CHOICE,
    CHOICE_TO_ACTION,
    LAYAAgent,
    action_to_choice,
    check_laya_dependency,
    choice_to_action,
    structured_state,
)
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from agents.round_robin_agent import RoundRobinAgent
from simulator.edge_server import Task
from simulator.environment import MECEnvironment
from experiments.run_baselines import run_agent
from experiments.validate_laya_inference import (
    build_option_orders,
    build_sensitivity_probes,
    repeatability_summary,
    summarize_latencies,
    validate_action_mapping,
)
import experiments.validate_laya_inference as inference_validation


@pytest.fixture
def simulator_state():
    return {
        "numeric": [999],  # must not be used as LAYA's primary state
        "task": {"task_id": 7, "task_type": "video_processing",
                 "cpu_demand_cycles": 0.75, "size_kb": 500.0,
                 "deadline_ms": 90.0, "priority": 2},
        "device": {"cpu_speed_ghz": 1.2, "local_queue_length": 1,
                   "local_wait_ms": 12.5, "local_cpu_available": 0.6,
                   "battery_level": 0.9},
        "channel": {"bandwidth_mbps": 50.0, "effective_bandwidth_mbps": 37.0,
                    "channel_quality": 0.74, "propagation_delay_ms": 4.0},
        "servers": [
            {"server_id": i, "cpu_speed_ghz": 2.0 + i,
             "queue_length": i, "max_queue_length": 20,
             "utilisation": 0.1 * i, "estimated_wait_ms": 5.0 * i}
            for i in range(1, 5)
        ],
        "step": 33,
        "_pending_tasks": ["private future task"],
        "future_trace_bucket": {"mcr": 99999},
    }


class FakeModel:
    def __init__(self, choice="Edge2", error=None):
        self.choice = choice
        self.error = error
        self.calls = []

    def system_one(self, state, questions):
        self.calls.append((state, questions))
        if self.error:
            raise self.error
        return {"answers": {"destination": {
            "choice": self.choice,
            "probabilities": {label: (0.8 if label == self.choice else 0.05)
                              for label in CHOICE_TO_ACTION},
            "confidence": 0.9,
            "answer_confidence": 0.8,
        }}}


def test_state_adapter_uses_actual_supported_fields_and_semantics(simulator_state):
    result = structured_state(simulator_state)
    assert result["task"] == {
        "type": "video_processing", "cpu_demand_billions_cycles": 0.75,
        "input_size_kb": 500.0, "deadline_ms": 90.0, "priority": 2,
    }
    assert result["device"]["queue_slot_availability_fraction"] == 0.6
    assert result["network"]["effective_bandwidth_mbps"] == 37.0
    assert [server["id"] for server in result["servers"]] == ["Edge1", "Edge2", "Edge3", "Edge4"]
    assert result["servers"][1]["occupancy_fraction"] == 0.2
    assert "task_id" not in result["task"]
    assert "numeric" not in result
    assert "future_trace_bucket" not in result
    assert "_pending_tasks" not in result


@pytest.mark.parametrize("label,action", CHOICE_TO_ACTION.items())
def test_all_named_choices_map_explicitly(label, action, simulator_state):
    model = FakeModel(label)
    agent = LAYAAgent(model_loader=lambda *a, **kw: model, capture_input_snapshot=True)
    assert agent.decide(simulator_state) == action
    assert ACTION_TO_CHOICE[action] == label
    assert agent.last_decision["valid_laya_decision"] is True
    assert set(agent.last_decision["probabilities"]) == set(CHOICE_TO_ACTION)
    assert agent.last_decision["answer_confidence"] == 0.8
    assert agent.last_input_snapshot["system_one_state_argument"] == model.calls[0][0]
    assert agent.last_input_snapshot["questions_argument"] == model.calls[0][1]
    assert agent.last_input_snapshot["serialized_payload"] == model.calls[0][0]["text"]


@pytest.mark.parametrize("label,action", CHOICE_TO_ACTION.items())
def test_mapping_utilities_are_bidirectional(label, action):
    assert choice_to_action(label) == action
    assert action_to_choice(action) == label


@pytest.mark.parametrize("label", ["Edge0", "Edge5", "", None])
def test_mapping_rejects_invalid_or_missing_labels(label):
    with pytest.raises(ValueError):
        choice_to_action(label)


@pytest.mark.parametrize("action", [-1, 5, 1.0, True, None])
def test_mapping_rejects_invalid_action_indices(action):
    with pytest.raises(ValueError):
        action_to_choice(action)


@pytest.mark.parametrize("response", [None, {}, {"answers": {}},
                                       {"answers": {"destination": {}}}])
def test_malformed_response_uses_explicit_fallback(response, simulator_state):
    class ResponseModel:
        def system_one(self, state, questions):
            return response

    agent = LAYAAgent(fallback_action=3, model_loader=lambda *a, **kw: ResponseModel())
    assert agent.decide(simulator_state) == 3
    assert agent.last_decision["fallback_used"] is True
    assert agent.last_decision["valid_laya_decision"] is False


def test_invalid_choice_label_is_not_mapped_to_an_action(simulator_state):
    agent = LAYAAgent(fallback_action=4, model_loader=lambda *a, **kw: FakeModel("Edge9"))
    assert agent.decide(simulator_state) == 4
    assert agent.last_decision["model_choice_raw"] == "Edge9"
    assert agent.last_decision["fallback_reason"] == "invalid_choice_label"


def test_model_load_failure_is_counted_and_uses_fallback(simulator_state):
    def failing_loader(*args, **kwargs):
        raise RuntimeError("checkpoint load failed")
    agent = LAYAAgent(fallback_action=2, model_loader=failing_loader)
    assert agent.decide(simulator_state) == 2
    assert agent.model_failures == 1
    assert agent.episode_summary()["model_load_error"] == "RuntimeError: checkpoint load failed"


def test_inference_exception_is_counted_and_uses_fallback(simulator_state):
    agent = LAYAAgent(
        fallback_action=1,
        model_loader=lambda *a, **kw: FakeModel(error=RuntimeError("inference failed")),
    )
    assert agent.decide(simulator_state) == 1
    assert agent.last_decision["fallback_used"] is True
    assert agent.last_decision["inference_latency_ms"] is not None
    assert agent.model_failures == 1


def test_lazy_model_load_and_reuse_across_decisions_and_reset(simulator_state):
    created = []
    def loader(*args, **kwargs):
        model = FakeModel()
        created.append(model)
        return model
    agent = LAYAAgent(model_loader=loader)
    assert created == []
    agent.decide(simulator_state)
    agent.reset()
    agent.decide(simulator_state)
    assert len(created) == 1
    assert len(created[0].calls) == 2
    assert agent.model_load_latency_ms is not None


def test_inference_latency_is_recorded_separately(simulator_state):
    agent = LAYAAgent(model_loader=lambda *a, **kw: FakeModel())
    agent.decide(simulator_state)
    assert agent.last_decision["inference_latency_ms"] is not None
    assert agent.last_decision["inference_latency_ms"] >= 0
    assert agent.last_decision["model_id"] == "convaiinnovations/laya"


def test_ordered_criteria_uses_supplied_order_without_changing_choice_mapping(simulator_state):
    labels = ["Edge4", "Edge3", "Edge2", "Edge1", "Local"]
    model = FakeModel("Edge2")
    agent = LAYAAgent(model_loader=lambda *a, **kw: model, capture_input_snapshot=True)
    assert agent.decide_with_criteria(
        simulator_state, {label: label for label in labels}
    ) == 2
    assert list(model.calls[0][1]["destination"]["criteria"]) == labels
    assert agent.last_decision["criteria_order"] == labels
    assert agent.last_input_snapshot["questions_argument"] == model.calls[0][1]


def test_ordered_criteria_rejects_missing_label_before_loading(simulator_state):
    loads = []
    agent = LAYAAgent(model_loader=lambda *a, **kw: loads.append(True))
    with pytest.raises(ValueError, match="each of the five"):
        agent.decide_with_criteria(simulator_state, {"Local": "only one"})
    assert loads == []


def test_validation_utilities_report_repeatability_and_latency():
    summary = repeatability_summary([
        {"selected_destination": "Edge1", "valid_laya_decision": True,
         "prob_Local": 0.1, "prob_Edge1": 0.6, "prob_Edge2": 0.1,
         "prob_Edge3": 0.1, "prob_Edge4": 0.1},
        {"selected_destination": "Edge1", "valid_laya_decision": True,
         "prob_Local": 0.2, "prob_Edge1": 0.5, "prob_Edge2": 0.1,
         "prob_Edge3": 0.1, "prob_Edge4": 0.1},
        {"selected_destination": "Local", "valid_laya_decision": False},
    ])
    assert summary["valid_decision_agreement_rate"] == 1.0
    assert summary["fallback_predictions"] == 1
    assert summary["probability_variation_identical_input"]["Edge1"]["range_percentage_points"] == pytest.approx(10.0)
    latency = summarize_latencies([10.0, 20.0, 30.0])
    assert latency["mean_ms"] == 20.0
    assert latency["median_ms"] == 20.0
    assert latency["std_sample_ms"] == pytest.approx(10.0)
    assert summarize_latencies([])["count"] == 0


def test_option_orders_are_seeded_unique_and_include_original_reverse():
    first = build_option_orders(4201)
    assert first == build_option_orders(4201)
    assert len({order for _, order in first}) == 5
    assert first[0][1] == tuple(CHOICE_TO_ACTION)
    assert first[1][1] == tuple(reversed(tuple(CHOICE_TO_ACTION)))


def test_sensitivity_probes_change_only_the_named_structured_field(simulator_state):
    base = structured_state(simulator_state)
    probes = build_sensitivity_probes(base)
    assert len(probes) == 12
    for probe in probes:
        changed = []
        def walk(left, right, prefix=""):
            if isinstance(left, dict) and isinstance(right, dict):
                for key in left:
                    walk(left[key], right[key], f"{prefix}.{key}" if prefix else key)
            elif isinstance(left, list) and isinstance(right, list):
                for index, (left_item, right_item) in enumerate(zip(left, right)):
                    walk(left_item, right_item, f"{prefix}.{index}")
            elif left != right:
                changed.append(prefix)
        walk(base, probe["probe_state"])
        expected = {
            "edge1_queue_length": "servers.0.waiting_queue_tasks",
            "edge1_estimated_wait_ms": "servers.0.estimated_wait_ms",
            "channel_quality": "network.channel_quality",
            "input_size_kb": "task.input_size_kb",
            "cpu_demand_billions_cycles": "task.cpu_demand_billions_cycles",
            "deadline_ms": "task.deadline_ms",
        }[probe["factor"]]
        assert changed == [expected]


def test_standalone_action_mapping_validation():
    assert validate_action_mapping() == CHOICE_TO_ACTION


def test_validation_orchestrator_writes_all_artifacts_with_fake_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(inference_validation, "check_laya_dependency", lambda: None)
    models = []
    def fake_laya_factory(**kwargs):
        model = FakeModel("Edge2")
        models.append(model)
        return LAYAAgent(**kwargs, model_loader=lambda *a, **kw: model)
    monkeypatch.setattr(
        inference_validation,
        "LAYAAgent",
        fake_laya_factory,
    )
    args = type("Args", (), {
        "model": "test-fake-only",
        "device": "cpu",
        "backend": "fake",
        "repeats": 30,
        "warmup": 1,
        "output_dir": tmp_path / "validation-output",
        "seed": 17,
        "fallback_action": 0,
    })()
    output_dir = inference_validation.run_validation(args)
    assert {p.name for p in output_dir.iterdir()} == {
        "validation_metadata.json", "input_snapshot.json", "repeatability_results.csv",
        "state_sensitivity_results.csv", "option_order_results.csv",
        "latency_summary.json", "validation_report.md",
    }
    import csv
    with (output_dir / "repeatability_results.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 30
    with (output_dir / "state_sensitivity_results.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 12 * 30
    with (output_dir / "option_order_results.csv").open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 5 * 30
    assert "no Alibaba trace" in (output_dir / "validation_report.md").read_text(encoding="utf-8")
    import json
    with (output_dir / "input_snapshot.json").open(encoding="utf-8") as handle:
        snapshot = json.load(handle)
    calls = models[0].calls
    base_call = calls[1]  # warm-up is call 0; repeatability prediction 1 is call 1
    base_snapshot = snapshot["base_repeatability_input"]
    assert base_snapshot["passed_to_system_one"] is True
    assert base_snapshot["system_one_state_argument"] == base_call[0]
    assert base_snapshot["questions_argument"] == base_call[1]
    assert base_snapshot["question"] == base_call[1]["destination"]
    assert base_snapshot["serialized_payload"] == base_call[0]["text"]
    assert base_snapshot["task_attributes"] == base_snapshot["original_simulator_state"]["task"]
    assert len(base_snapshot["edge_server_states"]) == 4
    assert len(snapshot["state_sensitivity_representative_inputs"]) == 12
    assert len(snapshot["option_order_representative_inputs"]) == 5
    sensitivity_call = calls[1 + 30]
    first_probe = snapshot["state_sensitivity_representative_inputs"][0]["input_snapshot"]
    assert first_probe["system_one_state_argument"] == sensitivity_call[0]
    first_order_call = calls[1 + 30 + 12 * 30]
    first_order = snapshot["option_order_representative_inputs"][0]["input_snapshot"]
    assert first_order["questions_argument"] == first_order_call[1]


def test_missing_laya_dependency_has_actionable_error(monkeypatch):
    monkeypatch.setattr("agents.laya_agent.find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="laya==0.5.6"):
        check_laya_dependency()


def test_existing_agent_action_behaviour_is_unchanged(simulator_state):
    rr = RoundRobinAgent(num_servers=4)
    assert [rr.decide(simulator_state) for _ in range(5)] == [1, 2, 3, 4, 1]
    assert RandomAgent(num_servers=4, seed=1).decide(simulator_state) in range(5)
    greedy = GreedyAgent(num_servers=4)
    assert greedy.decide(simulator_state) in range(5)


def test_required_state_fields_are_not_silently_zero_filled(simulator_state):
    del simulator_state["channel"]["effective_bandwidth_mbps"]
    with pytest.raises(ValueError, match="missing or has invalid"):
        structured_state(simulator_state)


def test_runner_writes_laya_decision_and_episode_metadata(tmp_path):
    class OneTaskGenerator:
        def __init__(self):
            self.emitted = False
        def reset(self):
            self.emitted = False
        def generate_batch(self, current_time_ms, dt_ms):
            if self.emitted:
                return []
            self.emitted = True
            return [Task(1, 10.0, 0.001, 10_000.0, "fixture", 1, current_time_ms)]

    env = MECEnvironment(num_servers=4, arrival_rate=0.0, episode_length=3, seed=9)
    generator = OneTaskGenerator()
    env.task_generator = generator
    env.device.task_generator = generator
    model = FakeModel("Edge3")
    agent = LAYAAgent(model_loader=lambda *a, **kw: model)
    run_agent(agent, env, 1, phase3_output_root=tmp_path, phase3_experiment_id="laya-test")

    import csv
    import json
    decisions = list(tmp_path.rglob("laya_decisions.csv"))
    summaries = list(tmp_path.rglob("laya_agent_summary.json"))
    assert len(decisions) == len(summaries) == 1
    with decisions[0].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["selected_destination"] == "Edge3"
    assert rows[0]["valid_laya_decision"] == "True"
    with summaries[0].open(encoding="utf-8") as handle:
        summary = json.load(handle)
    assert summary["valid_decisions"] == 1
    assert summary["fallback_decisions"] == 0
