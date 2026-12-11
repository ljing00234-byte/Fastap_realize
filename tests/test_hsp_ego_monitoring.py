"""CPU-only reporting/selection contracts; no game or policy execution."""
import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from hsp_gpu.ego_runner import (
    RollingPartnerMonitor, evaluation_by_seat, monitoring_options,
    rollout_observation_bytes, validation_selection_score,
    publish_checkpoint_selection,
)


def metrics(counts, task, shaping, successes):
    return dict(partner_episode_counts=counts, partner_task_return_sums=task,
                partner_shaping_return_sums=shaping, partner_success_counts=successes)


class EgoMonitoringTests(unittest.TestCase):
    def test_latest_pointer_does_not_publish_an_incomplete_selection_snapshot(self):
        root = Path(__file__).resolve().parents[1] / '.tmp/hsp'
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            run = Path(directory)
            checkpoint = run/'update_000002.msgpack'
            metadata = Path(str(checkpoint)+'.json')
            metadata.write_text('{}')
            latest = run/'latest_checkpoint.json'
            latest.write_text('{"update":1}')
            from hsp_gpu import ego_runner
            original = ego_runner.write_json
            def fail_before_metadata(path, value):
                if path == metadata:
                    raise OSError('simulated interruption')
                original(path, value)
            with patch.object(ego_runner, 'write_json', side_effect=fail_before_metadata):
                with self.assertRaises(OSError):
                    publish_checkpoint_selection(run, checkpoint, None, 2, 240000)
            self.assertEqual(json.loads(latest.read_text())['update'], 1)
            publish_checkpoint_selection(run, checkpoint, None, 2, 240000)
            self.assertEqual(json.loads(latest.read_text())['update'], 2)
            self.assertIn('selection_sha256', json.loads(metadata.read_text()))

    def test_validation_seed_is_separate_and_legacy_configuration_remains_supported(self):
        options, window = monitoring_options(dict(evaluation_seed=10001))
        self.assertEqual(options["interval_updates"], 0)
        self.assertEqual(window, 20)
        with self.assertRaisesRegex(ValueError, "different seeds"):
            monitoring_options(dict(evaluation_seed=10001, validation=dict(interval_updates=10, seed=10001)))
        with self.assertRaises(ValueError):
            monitoring_options(dict(evaluation_seed=10001, validation=dict(interval_updates=True)))

    def test_rolling_means_are_episode_weighted_and_drop_old_updates(self):
        monitor = RollingPartnerMonitor([7], 2)
        first = monitor.append(metrics([[1, 0]], [[80, 0]], [[2, 0]], [[1, 0]]))
        self.assertIsNone(first["partner_placements"][1]["task_return_mean"])
        second = monitor.append(metrics([[3, 2]], [[0, 40]], [[6, 4]], [[0, 1]]))
        self.assertEqual(second["partner_placements"][0]["task_return_mean"], 20)
        self.assertEqual(second["partner_placements"][0]["shaping_return_mean"], 2)
        self.assertEqual(second["partner_placements"][0]["delivery_success_rate"], .25)
        third = monitor.append(metrics([[1, 0]], [[20, 0]], [[0, 0]], [[1, 0]]))
        self.assertEqual(third["partner_placements"][0]["task_return_mean"], 5)
        self.assertEqual(third["partner_placements"][1]["episodes"], 2)

    def test_physical_seats_are_not_logical_role_numbers(self):
        report = dict(partners=[dict(placements={
            "role0_player0": dict(ego_physical_player=1, task_returns=[0, 0]),
            "role0_player1": dict(ego_physical_player=0, task_returns=[20, 40]),
        }), dict(placements={
            "role0_player0": dict(ego_physical_player=1, task_returns=[20]),
            "role0_player1": dict(ego_physical_player=0, task_returns=[0]),
        })])
        result = evaluation_by_seat(report)
        self.assertEqual(result["0"]["episodes"], 3)
        self.assertEqual(result["0"]["successful_episodes"], 2)
        self.assertEqual(result["0"]["task_return_mean"], 20)
        self.assertEqual(result["1"]["successful_episodes"], 1)

    def test_selection_prefers_native_return_not_shaping(self):
        high_task = dict(task_return_mean=40, delivery_success_rate=.5, shaping_return_mean=0)
        high_shaping = dict(task_return_mean=20, delivery_success_rate=1., shaping_return_mean=1000)
        self.assertGreater(validation_selection_score(high_task), validation_selection_score(high_shaping))

    def test_storage_estimate_is_only_observation_storage_not_peak(self):
        config = dict(ppo=dict(num_envs=300, rollout_length=400))
        self.assertEqual(rollout_observation_bytes(config, (5, 9, 26)), 1_728_000_000)
        config["execution"] = dict(compact_rollout_observations=True)
        self.assertEqual(rollout_observation_bytes(config, (5, 9, 26)), 421_200_000)


if __name__ == "__main__":
    unittest.main()
