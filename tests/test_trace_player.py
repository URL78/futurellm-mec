import json
import random
import unittest

import numpy as np
import pandas as pd

from simulator.edge_server import Task
from simulator.environment import MECEnvironment
from simulator.task_generator import TaskGenerator
from simulator.trace_player import (
    BUCKET_MS,
    METRIC,
    ScheduleReplay,
    TraceObservation,
    TracePlayer,
)


def write_trace(path, rows):
    pd.DataFrame(rows, columns=["timestamp", "msname", "msinstanceid", "metric", "value"]).to_csv(
        path, index=False
    )
    return path


def small_rows(timestamp=0):
    return [
        (timestamp, "svc-a", "container-1", METRIC, 0.2),
        (timestamp, "svc-a", "container-2", METRIC, 0.4),
        (timestamp, "svc-a", "container-1", "providerRPC_RT", 12.0),
        (timestamp, "svc-a", "container-2", "providerRPC_RT", 14.0),
    ]


def load_trace(tmp_path, rows=None, **kwargs):
    path = write_trace(tmp_path / "trace.csv", rows if rows is not None else small_rows())
    return TracePlayer(
        path, interval_ms=BUCKET_MS, workload_seed=17, task_attribute_seed=29, **kwargs
    ).load(verbose=False)


class TracePlayerTests(unittest.TestCase):
  def setUp(self):
    import tempfile
    self._temp_dir = tempfile.TemporaryDirectory()
    from pathlib import Path
    self.tmp_path = Path(self._temp_dir.name)

  def tearDown(self):
    self._temp_dir.cleanup()

  def test_input_schema_validation_and_metric_filtering(self):
    tmp_path = self.tmp_path
    player = load_trace(tmp_path)
    assert len(player.observations) == 2
    assert all(item.metric == METRIC for item in player.observations)
    assert [item.instance_id for item in player.observations] == ["container-1", "container-2"]
    assert player.schedule is not None

    bad = tmp_path / "bad.csv"
    pd.DataFrame({"timestamp": [0], "msname": ["svc"], "metric": [METRIC], "value": [1]}).to_csv(
        bad, index=False
    )
    with self.assertRaisesRegex(ValueError, "Expected columns"):
        TracePlayer(bad).load(verbose=False)


  def test_hand_calculated_interpretation_rates(self):
    cases = [
        ("instance_independent", [0.2, 0.4], [12.0, 24.0]),
        ("service_sum", [0.6], [36.0]),
        ("service_mean", [0.3], [18.0]),
    ]
    for mode, expected_rates, expected_arrivals in cases:
      with self.subTest(mode=mode):
        player = TracePlayer("unused.csv", interval_ms=BUCKET_MS, interpretation_mode=mode)
        observations = tuple(
            TraceObservation(t, s, i, m, v)
            for t, s, i, m, v in small_rows()
            if m == METRIC
        )
        streams = player._rate_streams(observations)
        self.assertEqual(len(streams), len(expected_rates))
        for actual, expected in zip([stream[3] for stream in streams], expected_rates):
          self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(
            [player.expected_arrivals(rate, BUCKET_MS) for rate in expected_rates],
            expected_arrivals,
        ):
          self.assertAlmostEqual(actual, expected)


  def test_raw_observations_and_task_provenance_are_preserved(self):
    tmp_path = self.tmp_path
    player = load_trace(tmp_path, interpretation_mode="service_sum")
    self.assertEqual(len(player.schedule.observations), 2)
    self.assertEqual([obs.value for obs in player.schedule.observations], [0.2, 0.4])
    event = player.schedule.events[0]
    task = event.as_task()
    self.assertEqual(task.service_id, "svc-a")
    self.assertEqual(task.instance_ids, ("container-1", "container-2"))
    self.assertEqual(task.observation_timestamp_ms, 0)
    self.assertEqual(task.observed_metric, METRIC)
    self.assertAlmostEqual(task.arrival_rate_calls_per_second, 0.6)
    self.assertIsNone(task.observed_mcr_calls_per_second)
    self.assertEqual(task.source_observations, (("container-1", 0.2), ("container-2", 0.4)))
    self.assertEqual(json.loads(player.schedule.metadata_json)["interpretation_mode"], "service_sum")


  def test_independent_stream_task_keeps_original_instance_mcr(self):
    player = load_trace(self.tmp_path, interpretation_mode="instance_independent")
    task = player.schedule.events[0].as_task()
    self.assertEqual(task.service_id, "svc-a")
    self.assertEqual(task.instance_ids, ("container-1",))
    self.assertEqual(task.observed_mcr_calls_per_second, 0.2)
    self.assertEqual(task.arrival_rate_calls_per_second, 0.2)
    self.assertEqual(task.source_observations, (("container-1", 0.2),))


  def test_seed_reproducibility_and_variation(self):
    tmp_path = self.tmp_path
    rows = [(0, "svc", "i-1", METRIC, 20.0)]
    path = write_trace(tmp_path / "trace.csv", rows)
    def events(seed):
        return TracePlayer(path, interval_ms=BUCKET_MS, workload_seed=seed,
                           task_attribute_seed=seed + 100).load(False).schedule.events
    self.assertEqual(events(7), events(7))
    self.assertNotEqual(events(7), events(8))


  def test_input_row_order_does_not_change_schedule(self):
    tmp_path = self.tmp_path
    first = write_trace(tmp_path / "first.csv", small_rows())
    second = write_trace(tmp_path / "second.csv", list(reversed(small_rows())))
    one = TracePlayer(first, interval_ms=BUCKET_MS, workload_seed=3,
                      task_attribute_seed=4).load(False).schedule
    two = TracePlayer(second, interval_ms=BUCKET_MS, workload_seed=3,
                      task_attribute_seed=4).load(False).schedule
    self.assertEqual(one.events, two.events)
    self.assertEqual(one.observations, two.observations)


  def test_global_rng_use_does_not_change_workload(self):
    tmp_path = self.tmp_path
    path = write_trace(tmp_path / "trace.csv", small_rows())
    def events():
        return TracePlayer(path, interval_ms=BUCKET_MS, workload_seed=81,
                           task_attribute_seed=82).load(False).schedule.events
    expected = events()
    random.seed(999)
    for _ in range(500):
        random.random()
    np.random.seed(1234)
    np.random.random(500)
    self.assertEqual(events(), expected)


  def test_attribute_rng_is_independent_from_arrival_rng(self):
    path = write_trace(self.tmp_path / "trace.csv", [(0, "svc", "i", METRIC, 20.0)])
    first = TracePlayer(path, interval_ms=BUCKET_MS, workload_seed=8,
                        task_attribute_seed=10).load(False).schedule.events
    second = TracePlayer(path, interval_ms=BUCKET_MS, workload_seed=8,
                         task_attribute_seed=11).load(False).schedule.events
    self.assertEqual([event.arrival_time for event in first],
                     [event.arrival_time for event in second])
    self.assertEqual(len(first), len(second))
    self.assertNotEqual([event.size_kb for event in first],
                        [event.size_kb for event in second])


  def test_independent_replays_produce_identical_tasks_and_stop_at_end(self):
    tmp_path = self.tmp_path
    player = load_trace(tmp_path)
    schedule = player.schedule
    left, right = ScheduleReplay(schedule), ScheduleReplay(schedule)
    self.assertEqual(left.generate_batch(0, BUCKET_MS), right.generate_batch(0, BUCKET_MS))
    with self.assertRaisesRegex(ValueError, "exceeds trace"):
        left.generate_batch(BUCKET_MS, 1)


  def test_missing_global_or_service_bucket_fails(self):
    tmp_path = self.tmp_path
    gapped = [(0, "svc", "i", METRIC, 1.0), (2 * BUCKET_MS, "svc", "i", METRIC, 1.0)]
    path = write_trace(tmp_path / "gap.csv", gapped)
    with self.assertRaisesRegex(ValueError, "global trace buckets"):
        TracePlayer(path).load(False)

    incomplete = [
        (0, "svc-a", "i-a", METRIC, 1.0), (BUCKET_MS, "svc-a", "i-a", METRIC, 1.0),
        (0, "svc-b", "i-b", METRIC, 1.0),
    ]
    path = write_trace(tmp_path / "service-gap.csv", incomplete)
    with self.assertRaisesRegex(ValueError, "service/timestamp"):
        TracePlayer(path).load(False)


  def test_agent_dimensions_and_synthetic_only_generator_unchanged(self):
    env = MECEnvironment(num_servers=4, seed=5)
    state = env.reset()
    self.assertEqual(env.state_dim, 45)
    self.assertEqual(len(state["numeric"]), 45)
    self.assertEqual(env.action_space_size, 5)
    same_config_env = MECEnvironment(num_servers=4, seed=5)
    self.assertEqual(state["numeric"].tolist(), same_config_env.reset()["numeric"].tolist())

    env._current_task = load_trace(self.tmp_path).schedule.events[0].as_task()
    trace_task_state = env._build_state()
    self.assertEqual(len(trace_task_state["numeric"]), 45)
    self.assertNotIn("service_id", trace_task_state["task"])
    self.assertNotIn("instance_ids", trace_task_state["task"])

    generator = TaskGenerator(seed=5)
    tasks = generator.generate_batch(0.0, 1000.0)
    self.assertTrue(tasks)
    self.assertTrue(all(isinstance(task, Task) and task.service_id is None for task in tasks))


if __name__ == "__main__":
    unittest.main()
