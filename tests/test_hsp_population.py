"""Host-only queue lifecycle and artifact validation; never imports a GPU framework."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_hsp_population as queue


class PopulationTests(unittest.TestCase):
    def setUp(self):
        temporary_root = queue.ROOT / "outputs" / "population_queue_tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.pool = self.root / "pool"
        self.base = json.loads((queue.ROOT / "configs/hsp_counter_circuit_first_teammate_fullbatch.json").read_text())
        self.base_path = self.root / "base.json"
        queue.write_json(self.base_path, self.base)
        self.config = dict(format=queue.FORMAT, base_config=str(self.base_path), seeds=[7, 8],
                           steps_per_candidate=10000000, expected_peak_mib=1536,
                           allocator_overhead_mib=768, evaluation_episodes_per_placement=100,
                           evaluation_seed=1, selection_seed=0, selection_size=1, existing_runs={})
        self.config_path = self.root / "configuration.json"
        queue.write_json(self.config_path, self.config)

    def effective(self, seed):
        return dict(implementation=queue.IMPLEMENTATION_VERSION, hsp_source_commit=queue.HSP_SOURCE_COMMIT,
                    stage=self.base["stage"], layout="random3", horizon=400, seed=seed,
                    purpose="stage1_gpu_port_training", agent=deepcopy(self.base["agent"]),
                    ppo={**self.base["ppo"], "value_norm_epsilon": 1e-5, "value_norm_variance_floor": .01},
                    hidden_weights=[[0.] * 14, [0.] * 13 + [1.]])

    def checkpoint(self, path, seed, steps, corrupt=False, weights=None):
        configuration = self.effective(seed)
        if weights is not None:
            configuration["hidden_weights"] = weights
        payload = f"checkpoint-{seed}-{steps}".encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        metadata = dict(format=queue.IMPLEMENTATION_VERSION, upstream_commit=queue.HSP_SOURCE_COMMIT,
                        config=configuration, config_sha256=queue.digest(configuration),
                        payload_sha256=hashlib.sha256(payload).hexdigest(),
                        environment_steps=steps, update_count=steps // 3200)
        queue.write_json(str(path) + ".json", metadata)
        if corrupt:
            path.write_bytes(b"corrupt")
        return path

    def training(self, run_dir, seed):
        provenance = dict(configuration=self.effective(seed), target_environment_steps=10000000)
        queue.write_json(run_dir / "config.json", provenance)
        queue.write_json(run_dir / "result.json", dict(status="complete", environment_steps=10000000,
                         update_count=3125, all_state_on_gpu=True))
        queue.write_json(run_dir / "status.json", {"status": "complete"})
        paths = []
        for role in range(2):
            path = run_dir / "agents" / f"role_{role}.msgpack"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"agent-{seed}-{role}".encode())
            queue.write_json(str(path) + ".json", dict(format=queue.IMPLEMENTATION_VERSION + "-agent",
                             role=role, provenance=provenance,
                             payload_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            paths.append(str(path))
        queue.write_json(run_dir / "launches" / "000" / "monitor.json", {"status": "complete", "returncode": 0})
        return paths

    def evaluation(self, run_dir, paths):
        exports = [dict(path=path, role=role, payload_sha256=queue.read_json(path + ".json")["payload_sha256"])
                   for role, path in enumerate(paths)]
        result = dict(all_arrays_on_gpu=True, shared_reward_counted_once=True, horizon=400, seed=1,
                      episodes_per_placement=100, exports=exports, conditions={})
        for name in ("learned_stochastic", "learned_greedy", "role0_random", "role0_stay"):
            result["conditions"][name] = {"placements": {
                f"role0_player{player}": dict(episodes=100, all_complete_episodes=True, all_finite=True)
                for player in range(2)}}
        queue.write_json(run_dir / "evaluation.json", result)
        queue.write_json(run_dir / "status.json", {"status": "complete"})
        queue.write_json(run_dir / "launches" / "000" / "monitor.json", {"status": "complete", "returncode": 0})

    def prepared(self):
        candidate = queue.PopulationQueue(self.pool, self.config_path, poll_seconds=.001)
        self.pool.mkdir(parents=True, exist_ok=True)
        candidate.freeze()
        return candidate

    def test_lock_rejects_a_duplicate_queue(self):
        with queue.queue_lock(self.pool):
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                with queue.queue_lock(self.pool):
                    pass

    def test_interrupt_only_signals_the_verified_adopted_monitor(self):
        candidate = self.prepared()
        candidate.adopted_monitor = (1234, self.pool / "seed_007/train_001")
        with patch.object(queue, "process_matches", return_value=False), patch.object(queue.os, "kill") as kill:
            candidate.stop_adopted_on_interrupt()
            kill.assert_not_called()
        with patch.object(queue, "process_matches", return_value=True), patch.object(queue.os, "kill") as kill:
            candidate.stop_adopted_on_interrupt()
            kill.assert_called_once_with(1234, queue.signal.SIGTERM)

    def test_frozen_protocol_rejects_later_config_edits(self):
        self.prepared()
        altered = deepcopy(self.config)
        altered["evaluation_seed"] = 8
        queue.write_json(self.config_path, altered)
        other = queue.PopulationQueue(self.pool, self.config_path)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            other.freeze()

    def test_checkpoint_selection_rejects_corruption_other_seed_and_changed_weights(self):
        directory = self.pool / "seed_007"
        good = self.checkpoint(directory / "train_001/checkpoints/update_000100.msgpack", 7, 320000)
        self.checkpoint(directory / "train_001/checkpoints/update_000200.msgpack", 7, 640000, corrupt=True)
        self.checkpoint(directory / "train_001/checkpoints/update_000300.msgpack", 8, 960000)
        self.checkpoint(directory / "train_001/checkpoints/update_000400.msgpack", 7, 1280000, weights=[[1.] * 14] * 2)
        best, rejected = queue.latest_valid_checkpoint(directory, self.base, 7, 10000000,
                                                       expected_config_hash=queue.digest(self.effective(7)))
        self.assertEqual(best, str(good))
        self.assertEqual(len(rejected), 3)

    def test_full_budget_checkpoint_can_be_restored_for_export_recovery(self):
        path = self.checkpoint(self.pool / "seed_007/train_001/checkpoints/update_003125.msgpack", 7, 10000000)
        self.assertEqual(queue.valid_checkpoint(path, self.base, 7, 10000000), 10000000)

    def test_completed_training_requires_exact_steps_and_intact_exports(self):
        directory = self.pool / "seed_007/train_001"
        paths = self.training(directory, 7)
        self.assertEqual(queue.validate_training(directory, self.base, 7, 10000000), paths)
        Path(paths[0]).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            queue.validate_training(directory, self.base, 7, 10000000)
        self.training(directory, 7)
        report = queue.read_json(directory / "result.json")
        report["environment_steps"] = 1001600
        queue.write_json(directory / "result.json", report)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            queue.validate_training(directory, self.base, 7, 10000000)

    def test_evaluation_cannot_silently_use_another_model(self):
        paths = self.training(self.pool / "seed_007/train_001", 7)
        directory = self.pool / "seed_007/eval_001"
        self.evaluation(directory, paths)
        report = queue.validate_evaluation(directory / "evaluation.json", paths, self.config)
        report["exports"][0]["payload_sha256"] = "wrong"
        queue.write_json(directory / "evaluation.json", report)
        with self.assertRaisesRegex(ValueError, "different candidate"):
            queue.validate_evaluation(directory / "evaluation.json", paths, self.config)

    def test_dead_adopted_monitor_stops_before_another_gpu_launch(self):
        candidate = self.prepared()
        candidate.active_seed = 7
        candidate.stage = "training"
        directory = self.pool / "seed_007/train_001"
        queue.write_json(directory / "launches/000/monitor.json", {"status": "running", "monitor_pid": 999999999})
        with patch.object(queue, "process_matches", return_value=False), patch.object(queue.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "no longer alive"):
                candidate.wait_run(directory)

    def test_sequential_candidates_publish_only_verified_complete_entries(self):
        candidate = self.prepared()
        calls = []
        def fake_launch(directory, action, extras):
            calls.append((candidate.active_seed, action))
            if action == "train":
                self.training(directory, candidate.active_seed)
            else:
                self.evaluation(directory, candidate.entry(candidate.active_seed)["agent_paths"])
        with patch.object(candidate, "launch", side_effect=fake_launch):
            candidate.candidate(7)
            candidate.candidate(8)
            candidate.candidate(7)  # Idempotent restart does not launch again.
        self.assertEqual(calls, [(7, "train"), (7, "evaluate"), (8, "train"), (8, "evaluate")])
        manifest = queue.read_json(self.pool / "manifest.json")
        self.assertEqual(manifest["completed_count"], 2)
        self.assertEqual([entry["seed"] for entry in manifest["candidates"]], [7, 8])
        self.assertEqual(queue.read_json(self.pool / "progress.json")["trained_environment_steps"], 20000000)

    def test_failure_stops_the_queue_and_records_the_seed(self):
        candidate = queue.PopulationQueue(self.pool, self.config_path)
        calls = []
        def fail(seed):
            calls.append(seed)
            candidate.active_seed = seed
            candidate.stage = "training"
            candidate.entry(seed)["training_dir"] = str(self.pool / f"seed_{seed:03d}/train_001")
            raise RuntimeError("controlled test failure")
        with patch.dict(queue.os.environ, {"FASTAP_ROOT": str(queue.ROOT)}), patch.object(candidate, "candidate", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "controlled"):
                candidate.run()
        self.assertEqual(calls, [7])
        status = queue.read_json(self.pool / "status.json")
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["active_seed"], 7)
        self.assertIn("seed_007", status["active_run_dir"])


if __name__ == "__main__":
    unittest.main()
