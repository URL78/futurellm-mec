from __future__ import annotations

import pytest

from agents.laya_agent import (
    ACTION_TO_CHOICE,
    CHOICE_TO_ACTION,
    LAYAAgent,
    check_laya_dependency,
    structured_state,
)
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from agents.round_robin_agent import RoundRobinAgent
from simulator.edge_server import Task
from simulator.environment import MECEnvironment
from experiments.run_baselines import run_agent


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
        return {"answers": {"destination": {"choice": self.choice}}}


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
    agent = LAYAAgent(model_loader=lambda *a, **kw: model)
    assert agent.decide(simulator_state) == action
    assert ACTION_TO_CHOICE[action] == label
    assert agent.last_decision["valid_laya_decision"] is True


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
