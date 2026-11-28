import unittest
from dataclasses import FrozenInstanceError

from simulator.edge_server import EdgeServer
from simulator.environment import MECEnvironment
from simulator.trace_player import ScheduleReplay, ScheduledTask, WorkloadSchedule


def scheduled_task(task_id, arrival_ms, cpu=0.0001, deadline=100_000.0):
    return ScheduledTask(
        task_id=task_id,
        size_kb=10.0,
        cpu_demand_cycles=cpu,
        deadline_ms=deadline,
        task_type="background_sync",
        priority=1,
        arrival_time=float(arrival_ms),
        service_id="service",
        instance_ids=("instance",),
        observation_timestamp_ms=0,
        arrival_rate_calls_per_second=1.0,
        observed_mcr_calls_per_second=1.0,
        source_observations=(("instance", 1.0),),
    )


def make_schedule(events, end_ms):
    return WorkloadSchedule(tuple(sorted(events, key=lambda e: (e.arrival_time, e.task_id))),
                           (), 0, end_ms, 10.0, "{}")


def make_env(events, end_ms, drain_timeout_ms=100.0, seed=42):
    env = MECEnvironment(num_servers=4, time_step_ms=10.0, episode_length=200,
                         drain_timeout_ms=drain_timeout_ms, seed=seed)
    env.set_task_schedule(ScheduleReplay(make_schedule(events, end_ms)))
    return env


class EnvironmentLifecycleTests(unittest.TestCase):
    def test_full_trace_duration_maps_to_540000_steps(self):
        env = make_env([], 5_400_000, drain_timeout_ms=60_000)
        self.assertEqual(env.arrival_horizon_steps, 540_000)
        self.assertEqual(env.max_episode_steps, 546_002)

    def test_thirty_minute_window_maps_to_180000_steps(self):
        env = make_env([], 1_800_000)
        self.assertEqual(env.arrival_horizon_steps, 180_000)

    def test_short_window_does_not_expose_arrival_before_its_time(self):
        env = make_env([scheduled_task(1, 15.0)], 20.0)
        state = env.reset()
        self.assertFalse(state["task"])
        state, _, done, _ = env.step(0)  # t=0..10: event at 15 is still future
        self.assertFalse(done)
        self.assertFalse(state["task"])
        state, _, done, info = env.step(0)  # t=10..20: event is admitted at t=20
        self.assertEqual(info["arrived_task_ids"], [1])
        self.assertEqual(state["task"]["task_id"], 1)
        self.assertTrue(done is False)  # pending decision must be drained

    def test_final_bucket_arrivals_are_included_but_horizon_is_exclusive(self):
        env = make_env([scheduled_task(1, 19.999)], 20.0)
        env.reset()
        _, _, _, first = env.step(0)
        self.assertEqual(first["arrived_task_ids"], [])
        state, _, _, second = env.step(0)
        self.assertEqual(second["arrived_task_ids"], [1])
        self.assertEqual(state["task"]["task_id"], 1)
        # No replay call is made during drain, so there can be no post-horizon arrivals.
        state, _, done, info = env.step(1)
        self.assertEqual(info["arrived_task_ids"], [])
        self.assertTrue(done)
        self.assertEqual(env.get_episode_stats()["lifecycle"]["arrived_tasks"], 1)

    def test_multiple_arrivals_processed_once_with_original_timestamps(self):
        events = [scheduled_task(1, 1), scheduled_task(2, 2), scheduled_task(3, 3)]
        env = make_env(events, 20.0)
        state = env.reset()
        seen_decisions = []
        first_ids = []
        for _ in range(8):
            action = 1 if state["task"] else 0
            state, _, done, info = env.step(action)
            first_ids.extend(info["arrived_task_ids"])
            if info["task_id"] is not None:
                seen_decisions.append(info["task_id"])
            if done:
                break
        self.assertEqual(first_ids, [1, 2, 3])
        self.assertEqual(seen_decisions, [1, 2, 3])
        life = env.get_episode_stats()["lifecycle"]
        self.assertEqual(life["arrived_tasks"], 3)
        self.assertEqual(life["completed_tasks"], 3)
        self.assertTrue(life["accounting_consistent"])

    def test_queue_full_rejection_advances_clock_and_other_arrivals(self):
        events = [scheduled_task(1, 1, cpu=1000.0),
                  scheduled_task(2, 12, cpu=1000.0),
                  scheduled_task(3, 13, cpu=1000.0),
                  scheduled_task(4, 32, cpu=1000.0)]
        env = make_env(events, 50.0)
        env.servers[0].max_queue_length = 1
        env.reset()
        state, _, _, _ = env.step(0)
        self.assertEqual(state["task"]["task_id"], 1)
        state, _, _, _ = env.step(1)
        self.assertEqual(state["task"]["task_id"], 2)
        state, _, _, _ = env.step(1)
        self.assertEqual(state["task"]["task_id"], 3)
        state, _, _, info = env.step(1)
        self.assertFalse(info["accepted"])
        self.assertEqual(info["rejected_task_id"], 3)
        self.assertEqual(info["simulation_time_ms"], 40.0)
        self.assertEqual(info["arrived_task_ids"], [4])
        self.assertEqual(state["task"]["task_id"], 4)
        life = env.get_episode_stats()["lifecycle"]
        self.assertEqual(life["rejected_tasks"], 1)

    def test_drain_finishes_all_accepted_work_without_new_arrivals(self):
        env = make_env([scheduled_task(1, 19.0)], 20.0, drain_timeout_ms=100.0)
        state = env.reset()
        state, _, _, _ = env.step(0)
        state, _, _, _ = env.step(0)
        self.assertEqual(state["task"]["task_id"], 1)
        state, _, done, info = env.step(1)
        self.assertTrue(done)
        self.assertEqual(info["arrived_task_ids"], [])
        life = env.get_episode_stats()["lifecycle"]
        self.assertEqual(life["phase"], "finished")
        self.assertEqual(life["completed_tasks"], 1)
        self.assertEqual(life["completed_before_deadline_tasks"], 1)
        self.assertEqual(life["completed_after_deadline_tasks"], 0)
        self.assertEqual(life["mean_response_time_ms"],
                         life["response_time_by_task_id_ms"][1])
        self.assertEqual(life["residual_tasks_after_drain_timeout"], 0)
        self.assertTrue(life["accounting_consistent"])

    def test_completed_after_deadline_is_counted_as_a_deadline_miss(self):
        env = make_env([scheduled_task(1, 5.0, cpu=0.0001, deadline=4.0)], 10.0)
        state = env.reset()
        state, _, _, _ = env.step(0)
        self.assertEqual(state["task"]["task_id"], 1)
        _, _, done, info = env.step(0)
        self.assertTrue(done)
        metric = info["completed_task_metrics"][0]
        self.assertEqual(metric["arrival_time_ms"], 5.0)
        self.assertGreater(metric["finish_time_ms"], 10.0)
        self.assertAlmostEqual(metric["response_time_ms"],
                               metric["finish_time_ms"] - 5.0)
        self.assertTrue(metric["deadline_missed"])
        life = env.get_episode_stats()["lifecycle"]
        self.assertEqual(life["completed_tasks"], 1)
        self.assertEqual(life["completed_after_deadline_tasks"], 1)
        self.assertEqual(life["deadline_missed_tasks"], 1)
        self.assertEqual(life["expired_while_waiting_tasks"], 0)
        self.assertEqual(life["completed_after_deadline_task_ids"], [1])
        self.assertNotIn(1, life["residual_task_ids"])
        self.assertTrue(life["accounting_consistent"])

    def test_delayed_decision_and_multiple_same_tick_tasks_keep_original_arrival_times(self):
        events = [scheduled_task(1, 1.0), scheduled_task(2, 8.0)]
        env = make_env(events, 20.0)
        state = env.reset()
        state, _, _, first = env.step(0)
        self.assertEqual(first["arrived_task_ids"], [1, 2])
        self.assertEqual(state["task"]["task_id"], 1)

        state, _, _, second = env.step(0)
        first_metric = second["completed_task_metrics"][0]
        self.assertEqual(first_metric["arrival_time_ms"], 1.0)
        self.assertAlmostEqual(first_metric["response_time_ms"],
                               first_metric["finish_time_ms"] - 1.0)
        self.assertEqual(state["task"]["task_id"], 2)

        _, _, done, third = env.step(0)  # task 2 receives its decision during drain
        self.assertTrue(done)
        second_metric = third["completed_task_metrics"][0]
        self.assertEqual(second_metric["arrival_time_ms"], 8.0)
        self.assertGreaterEqual(second_metric["start_time_ms"], 20.0)
        self.assertAlmostEqual(second_metric["response_time_ms"],
                               second_metric["finish_time_ms"] - 8.0)
        life = env.get_episode_stats()["lifecycle"]
        self.assertEqual(life["completed_before_deadline_tasks"], 2)
        self.assertEqual(life["completed_after_deadline_tasks"], 0)
        self.assertTrue(life["accounting_consistent"])

    def test_drain_timeout_reports_waiting_and_in_service_residuals(self):
        events = [scheduled_task(i, i, cpu=1000.0) for i in (1, 2, 3)]
        env = make_env(events, 10.0, drain_timeout_ms=20.0)
        state = env.reset()
        state, _, _, _ = env.step(0)
        for _ in range(4):
            state, _, done, _ = env.step(1 if state["task"] else 0)
            if done:
                break
        life = env.get_episode_stats()["lifecycle"]
        self.assertTrue(done)
        self.assertTrue(life["drain_timed_out"])
        self.assertGreater(life["residual_tasks_after_drain_timeout"], 0)
        self.assertGreater(life["residual_in_service_after_drain_timeout"], 0)
        self.assertGreater(life["residual_waiting_after_drain_timeout"], 0)
        self.assertEqual(life["arrived_tasks"], 3)
        self.assertTrue(life["accounting_consistent"])

    def test_expired_waiting_task_and_residual_active_task_are_exclusive(self):
        events = [scheduled_task(1, 1, cpu=1000.0),
                  scheduled_task(2, 2, cpu=0.1, deadline=5.0)]
        env = make_env(events, 30.0, drain_timeout_ms=0.0)
        state = env.reset()
        state, _, _, _ = env.step(0)
        state, _, _, _ = env.step(1)
        state, _, done, _ = env.step(1)
        self.assertTrue(done)
        life = env.get_episode_stats()["lifecycle"]
        self.assertEqual(life["expired_tasks"], 1)
        self.assertEqual(life["expired_while_waiting_tasks"], 1)
        self.assertEqual(life["expired_task_ids"], [2])
        self.assertEqual(life["completed_after_deadline_tasks"], 0)
        self.assertNotIn(2, life["residual_task_ids"])
        self.assertEqual(life["residual_tasks_after_drain_timeout"], 1)
        self.assertTrue(life["accounting_consistent"])

    def test_reset_reproduces_workload_and_environment_randomness(self):
        schedule = make_schedule([scheduled_task(1, 1, cpu=0.4)], 20.0)
        original_events = schedule.events
        env = MECEnvironment(num_servers=4, time_step_ms=10.0, episode_length=200,
                             drain_timeout_ms=100.0, seed=57)
        env.set_task_schedule(ScheduleReplay(schedule))
        def run_once():
            state = env.reset()
            state, _, _, _ = env.step(0)
            state, reward, _, info = env.step(1)
            return state["numeric"].tolist(), state["channel"], reward, info
        first = run_once()
        second = run_once()
        self.assertEqual(first, second)
        self.assertIs(schedule.events, original_events)
        self.assertEqual(schedule.events, original_events)
        with self.assertRaises(FrozenInstanceError):
            schedule.events[0].arrival_time = 99.0

    def test_executor_noise_for_a_task_is_not_shifted_by_other_decisions(self):
        task_a = scheduled_task(21, 0.0, cpu=0.5)
        task_b = scheduled_task(22, 0.0, cpu=0.8)
        first_executor = EdgeServer(1, 2.4, 10.0, seed=101)
        second_executor = EdgeServer(1, 2.4, 10.0, seed=101)
        expected = first_executor._compute_processing_time(task_a)
        second_executor._compute_processing_time(task_b)  # represents another policy's earlier decision
        observed = second_executor._compute_processing_time(task_a)
        self.assertEqual(expected, observed)

    def test_channel_random_stream_is_independent_of_different_actions(self):
        schedule = make_schedule([scheduled_task(1, 1.0), scheduled_task(2, 12.0)], 30.0)
        first = MECEnvironment(num_servers=4, time_step_ms=10.0, seed=303)
        second = MECEnvironment(num_servers=4, time_step_ms=10.0, seed=303)
        first.set_task_schedule(ScheduleReplay(schedule))
        second.set_task_schedule(ScheduleReplay(schedule))
        state_a, state_b = first.reset(), second.reset()
        state_a, _, _, _ = first.step(0)
        state_b, _, _, _ = second.step(0)
        self.assertEqual(state_a["task"]["task_id"], state_b["task"]["task_id"])
        # Different prior placement decisions still advance channel randomness
        # once per simulation tick on both independent environments.
        state_a, _, _, _ = first.step(0)
        state_b, _, _, _ = second.step(1)
        self.assertEqual(state_a["channel"], state_b["channel"])

    def test_independent_algorithm_cursors_replay_identical_schedule(self):
        schedule = make_schedule([scheduled_task(1, 1), scheduled_task(2, 2)], 20.0)
        one = MECEnvironment(num_servers=4, time_step_ms=10.0, seed=8)
        two = MECEnvironment(num_servers=4, time_step_ms=10.0, seed=8)
        one.set_task_schedule(ScheduleReplay(schedule))
        two.set_task_schedule(ScheduleReplay(schedule))
        s1, s2 = one.reset(), two.reset()
        self.assertEqual(s1["numeric"].tolist(), s2["numeric"].tolist())
        for _ in range(3):
            s1, _, _, i1 = one.step(1 if s1["task"] else 0)
            s2, _, _, i2 = two.step(1 if s2["task"] else 0)
            self.assertEqual(i1["arrived_task_ids"], i2["arrived_task_ids"])
            self.assertEqual(i1["task_id"], i2["task_id"])
            self.assertEqual(s1["numeric"].tolist(), s2["numeric"].tolist())

    def test_state_and_action_dimensions_remain_fixed(self):
        env = make_env([], 10.0)
        state = env.reset()
        self.assertEqual(env.state_dim, 45)
        self.assertEqual(len(state["numeric"]), 45)
        self.assertEqual(env.action_space_size, 5)


if __name__ == "__main__":
    unittest.main()
