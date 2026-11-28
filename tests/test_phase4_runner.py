from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.round_robin_agent import RoundRobinAgent
from experiments.run_baselines import run_agent
from experiments.run_phase4_baselines import (
    matrix_configurations, run_configuration, seed_bundle,
)
from simulator.environment import MECEnvironment
from simulator.trace_player import ScheduleReplay, ScheduledTask, WorkloadSchedule


def test_matrix_configurations_cover_three_traces_four_loads_and_each_seed():
    configs = matrix_configurations(
        ["stable", "variable", "transition"], [0.10, 0.40, 0.70, 0.85], [42, 43]
    )
    assert len(configs) == 24
    assert len({(c["trace_label"], c["target_load"], c["seed"]) for c in configs}) == 24


def test_matrix_configuration_validation_rejects_unknown_or_duplicate_values():
    with pytest.raises(ValueError):
        matrix_configurations(["not-a-trace"], [0.1], [42])
    with pytest.raises(ValueError):
        matrix_configurations(["stable"], [0.1], [42, 42])


def test_seed_bundle_preserves_phase3_seed_42_and_varies_paired_streams():
    assert seed_bundle(42) == {
        "environment_seed": 42, "workload_seed": 4201, "task_attribute_seed": 4202,
    }
    assert seed_bundle(43) == {
        "environment_seed": 43, "workload_seed": 4202, "task_attribute_seed": 4203,
    }


def test_one_configuration_builds_one_schedule_and_shares_it_across_algorithms(tmp_path):
    schedule = SimpleNamespace(events=(), observations=(), start_ms=0, end_ms=100,
                               interval_ms=10, metadata_json="{}")
    schedule_builder = Mock(return_value=schedule)
    env_builder = Mock(side_effect=lambda **kwargs: SimpleNamespace(config=kwargs))
    episode_runner = Mock()
    agents = [SimpleNamespace(name=name) for name in
              ("RandomAgent", "RoundRobinAgent", "GreedyAgent")]
    config = {"trace_label": "stable", "target_load": 0.1, "seed": 42}

    records = run_configuration(
        config, "matrix-test", tmp_path, schedule_builder=schedule_builder,
        env_builder=env_builder, episode_runner=episode_runner, agents=agents,
    )

    schedule_builder.assert_called_once()
    assert len(records) == 3
    assert [call.kwargs["workload_schedule"] for call in env_builder.call_args_list] == [schedule] * 3
    assert len({record["schedule_sha256"] for record in records}) == 1
    assert [call.args[0].name for call in episode_runner.call_args_list] == [
        "RandomAgent", "RoundRobinAgent", "GreedyAgent",
    ]


def test_round_robin_starts_at_edge_one_and_cycles_only_edge_actions():
    agent = RoundRobinAgent(num_servers=4)
    actions = [agent.decide({}) for _ in range(6)]
    assert actions == [1, 2, 3, 4, 1, 2]
    agent.reset()
    assert agent.decide({}) == 1


def test_baseline_runner_does_not_consume_policy_decisions_on_empty_steps():
    schedule = WorkloadSchedule(
        events=(ScheduledTask(
            task_id=1, size_kb=10, cpu_demand_cycles=0.0001,
            deadline_ms=100_000, task_type="background_sync", priority=1,
            arrival_time=25.0, service_id="svc", instance_ids=("inst",),
            observation_timestamp_ms=0, arrival_rate_calls_per_second=1.0,
            observed_mcr_calls_per_second=1.0, source_observations=(("inst", 1.0),),
        ),),
        observations=(), start_ms=0, end_ms=50, interval_ms=10, metadata_json="{}",
    )
    env = MECEnvironment(num_servers=4, time_step_ms=10, episode_length=5,
                         drain_timeout_ms=100, seed=42)
    env.set_task_schedule(ScheduleReplay(schedule))

    class CountingPolicy:
        name = "CountingPolicy"

        def __init__(self):
            self.decisions = 0

        def reset(self):
            self.decisions = 0

        def decide(self, state):
            assert state["task"]
            self.decisions += 1
            return 1

    policy = CountingPolicy()
    run_agent(policy, env, num_episodes=1)
    assert policy.decisions == 1
    assert env.get_episode_stats()["lifecycle"]["accounting_consistent"]
