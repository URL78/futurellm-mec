import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from simulator.environment import MECEnvironment
from simulator.task_generator import TaskGenerator
from simulator.trace_player import (
    BUCKET_MS, METRIC, ScheduleReplay, TRACE_CONFIGS, TracePlayer,
)

SERVICE = TRACE_CONFIGS["stable"]["service_id"]
INSTANCE = TRACE_CONFIGS["stable"]["instance_id"]
OTHER_INSTANCE = "other-instance"
COLS = ["timestamp", "msname", "msinstanceid", "metric", "value"]


def write_trace(path, rows):
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return path


def rows_for_buckets(count=3, q=20.0):
    rows = []
    for index in range(count):
        ts = index * BUCKET_MS
        rows.extend([
            (ts, SERVICE, INSTANCE, METRIC, q),
            # Must not be included or aggregated into the selected instance.
            (ts, SERVICE, OTHER_INSTANCE, METRIC, 1000.0),
            (ts, SERVICE, INSTANCE, "providerRPC_RT", 13.0),
        ])
    return rows


class TracePlayerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def player(self, rows=None, **kwargs):
        path = write_trace(self.root / "trace.csv", rows or rows_for_buckets(),)
        defaults = dict(kappa=0.1, target_load_level=None, workload_seed=17,
                        task_attribute_seed=29, service_id=SERVICE,
                        instance_id=INSTANCE)
        defaults.update(kwargs)
        return TracePlayer(path, **defaults).load(verbose=False)

    def test_schema_metric_and_exact_service_instance_selection(self):
        player = self.player()
        self.assertEqual(len(player.observations), 3)
        self.assertTrue(all(o.service_id == SERVICE and o.instance_id == INSTANCE
                            and o.metric == METRIC for o in player.observations))
        self.assertEqual({o.value for o in player.observations}, {20.0})
        bad = write_trace(self.root / "bad.csv", [(0, "x", "y", METRIC, 1.0)])
        with self.assertRaisesRegex(ValueError, "No providerRPC_MCR observations"):
            TracePlayer(bad, kappa=0.1, target_load_level=None).load(False)

    def test_named_complete_trace_has_90_buckets(self):
        rows = rows_for_buckets(90)
        player = self.player(rows)
        self.assertEqual(len(player.observations), 90)
        self.assertEqual(len({o.timestamp_ms for o in player.observations}), 90)

    def test_missing_selected_bucket_fails(self):
        rows = rows_for_buckets()
        rows = [row for row in rows if not (row[0] == BUCKET_MS and row[2] == INSTANCE)]
        with self.assertRaisesRegex(ValueError, "Missing or irregular selected instance"):
            self.player(rows)

    def test_other_instance_is_not_aggregated(self):
        player = self.player(rows_for_buckets(1))
        self.assertEqual(player.observations[0].value, 20.0)
        self.assertAlmostEqual(player.schedule.events[0].arrival_rate_calls_per_second, 2.0)
        self.assertEqual(player.schedule.events[0].instance_ids, (INSTANCE,))

    def test_kappa_scaling_and_expected_arrival_calculation(self):
        player = self.player(rows_for_buckets(1), kappa=0.25)
        self.assertAlmostEqual(player.expected_arrivals(0.25 * 20.0, 1000), 5.0)
        metadata = json.loads(player.schedule.metadata_json)
        bucket = metadata["bucket_arrival_counts"][0]
        self.assertEqual(bucket["simulated_rate_tasks_per_second"], 5.0)
        self.assertEqual(bucket["expected_arrivals"], 300.0)
        self.assertEqual(metadata["kappa"], 0.25)

    def test_all_trace_labels_have_four_nonunit_calibrations(self):
        for config in TRACE_CONFIGS.values():
            self.assertEqual(set(config["kappa_by_target_load"]), {0.1, 0.4, 0.7, 0.85})
            self.assertTrue(all(v > 0 and v != 1 for v in config["kappa_by_target_load"].values()))
        player = self.player(rows_for_buckets(1), trace_label="stable", kappa=None,
                             target_load_level=0.1, service_id=None, instance_id=None)
        self.assertAlmostEqual(player.kappa, TRACE_CONFIGS["stable"]["kappa_by_target_load"][0.1])

    def test_same_seed_reproducible_different_workload_seed_varies_arrivals(self):
        rows = rows_for_buckets(3, 100.0)
        first = self.player(rows, kappa=0.1, workload_seed=8).schedule.events
        repeat = self.player(rows, kappa=0.1, workload_seed=8).schedule.events
        other = self.player(rows, kappa=0.1, workload_seed=9).schedule.events
        self.assertEqual(first, repeat)
        self.assertNotEqual([e.arrival_time for e in first], [e.arrival_time for e in other])

    def test_task_attributes_rng_is_independent_of_arrival_rng(self):
        rows = rows_for_buckets(3, 100.0)
        one = self.player(rows, workload_seed=8, task_attribute_seed=10).schedule.events
        two = self.player(rows, workload_seed=8, task_attribute_seed=11).schedule.events
        self.assertEqual([e.arrival_time for e in one], [e.arrival_time for e in two])
        self.assertNotEqual([e.size_kb for e in one], [e.size_kb for e in two])
        # Changing only arrival RNG leaves the task-attribute sequence prefix intact.
        three = self.player(rows, workload_seed=9, task_attribute_seed=10).schedule.events
        self.assertEqual([(e.size_kb, e.cpu_demand_cycles, e.task_type) for e in one[:20]],
                         [(e.size_kb, e.cpu_demand_cycles, e.task_type) for e in three[:20]])

    def test_provenance_and_events_stay_inside_their_source_buckets(self):
        player = self.player(rows_for_buckets(3, 100.0))
        schedule = player.schedule
        for event in schedule.events:
            bucket_index = int(event.arrival_time // BUCKET_MS)
            self.assertEqual(event.observation_timestamp_ms, bucket_index * BUCKET_MS)
            self.assertEqual(event.service_id, SERVICE)
            self.assertEqual(event.instance_ids, (INSTANCE,))
            self.assertEqual(event.observed_mcr_calls_per_second, 100.0)
            self.assertEqual(event.arrival_rate_calls_per_second, 10.0)
        self.assertTrue(all(0 <= e.arrival_time < schedule.end_ms for e in schedule.events))

    def test_window_clipping_and_explicit_trace_end(self):
        player = self.player(rows_for_buckets(3, 100.0), trace_start_offset_ms=30_000,
                             trace_end_offset_ms=90_000)
        self.assertEqual(player.schedule.start_ms, 0)
        self.assertEqual(player.schedule.end_ms, 60_000)
        self.assertTrue(all(0 <= e.arrival_time < 60_000 for e in player.schedule.events))
        metadata = json.loads(player.schedule.metadata_json)
        self.assertEqual(metadata["trace_start_offset_ms"], 30_000)
        self.assertEqual(metadata["trace_end_offset_ms"], 90_000)

    def test_last_sample_timestamp_policy_stops_before_final_bucket(self):
        player = self.player(rows_for_buckets(2, 100.0),
                             trace_end_policy="stop_at_last_sample_timestamp")
        self.assertEqual(player.schedule.end_ms, BUCKET_MS)
        self.assertTrue(all(e.arrival_time < BUCKET_MS for e in player.schedule.events))
        self.assertEqual(len(player.schedule.observations), 2)

    def test_replays_are_independent_and_identical(self):
        schedule = self.player(rows_for_buckets(2, 100.0)).schedule
        left, right = ScheduleReplay(schedule), ScheduleReplay(schedule)
        self.assertEqual(left.generate_batch(0, BUCKET_MS), right.generate_batch(0, BUCKET_MS))
        self.assertEqual(left.generate_batch(BUCKET_MS, BUCKET_MS),
                         right.generate_batch(BUCKET_MS, BUCKET_MS))
        with self.assertRaisesRegex(ValueError, "exceeds trace"):
            left.generate_batch(2 * BUCKET_MS, 1)

    def test_csv_order_invariance_and_no_agent_rng_dependency(self):
        rows = rows_for_buckets(3, 100.0)
        first_path = write_trace(self.root / "a.csv", rows)
        second_path = write_trace(self.root / "b.csv", list(reversed(rows)))
        def make(path):
            return TracePlayer(path, kappa=0.1, target_load_level=None,
                               service_id=SERVICE, instance_id=INSTANCE,
                               workload_seed=5, task_attribute_seed=6).load(False).schedule.events
        expected = make(first_path)
        random.seed(555)
        np.random.seed(777)
        random.random(); np.random.random()
        self.assertEqual(expected, make(first_path))
        self.assertEqual(expected, make(second_path))

    def test_synthetic_only_generation_and_agent_dimensions_unchanged(self):
        env = MECEnvironment(num_servers=4, seed=5)
        state = env.reset()
        self.assertEqual(env.state_dim, 45)
        self.assertEqual(len(state["numeric"]), 45)
        self.assertEqual(env.action_space_size, 5)
        generated = TaskGenerator(seed=5).generate_batch(0.0, 1000.0)
        self.assertTrue(generated)
        self.assertTrue(all(task.service_id is None for task in generated))


if __name__ == "__main__":
    unittest.main()
