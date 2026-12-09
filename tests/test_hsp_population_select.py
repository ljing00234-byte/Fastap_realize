"""Selection tests over saved statistics; no GPU, training or game simulation."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hsp_gpu import HSP_SOURCE_COMMIT, IMPLEMENTATION_VERSION
from hsp_gpu.population_select import EVENT_TYPES, ROOT, greedy_select, normalize_events, select_population


class PopulationSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary_root = ROOT / ".tmp" / "hsp-selection-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def fixture(self, count=3):
        entries = []
        for seed in range(1, count + 1):
            training = self.directory / f"seed{seed}" / "train"
            config = dict(implementation=IMPLEMENTATION_VERSION, hsp_source_commit=HSP_SOURCE_COMMIT,
                          stage="stage1_one_biased_adaptive_pair", layout="random3", horizon=400,
                          agent={"hidden_size": 64}, ppo={"num_envs": 8, "rollout_length": 400},
                          purpose="stage1_gpu_port_training", event_names=list(EVENT_TYPES) + ["stay"],
                          seed=seed, hidden_weights=[[0] * 14, [0] * 13 + [1]])
            provenance = dict(configuration=config, target_environment_steps=10_000_000)
            self.write(training / "config.json", provenance)
            paths, exports, validations = [], [], []
            for role in range(2):
                path = training / "agents" / f"role_{role}.msgpack"
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = f"seed{seed}-role{role}".encode()
                path.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                meta = dict(format=IMPLEMENTATION_VERSION + "-agent", role=role,
                            agent_config=config["agent"], observation_shape=[5, 8, 26], action_dim=6,
                            provenance=provenance, hidden_weights=config["hidden_weights"][role],
                            payload_sha256=digest)
                self.write(Path(str(path) + ".json"), meta)
                paths.append(str(path))
                exports.append(dict(path=str(path), role=role, provenance=provenance,
                                    hidden_weights=meta["hidden_weights"], payload_sha256=digest))
                validations.append(dict(role=role, path=str(path), inference_roundtrip_equal=True,
                                        value_scale_roundtrip_equal=True))
            result = dict(status="complete", purpose="stage1_gpu_port_training", environment_steps=10_000_000,
                          all_state_on_gpu=True, checkpoint_roundtrip_equal=True, agents=validations)
            self.write(training / "result.json", result)
            conditions = {}
            for name in ("learned_stochastic", "learned_greedy", "role0_random", "role0_stay"):
                placements = {}
                for physical in (0, 1):
                    roles = []
                    for role in range(2):
                        events = dict.fromkeys(EVENT_TYPES + ("stay",), 0.)
                        events["pickup_dish_from_D"] = seed * (2 + physical) if role == 0 else 999.
                        if name == "learned_greedy":
                            events["pickup_dish_from_D"] = 10000.
                        events["stay"] = 200.
                        roles.append(dict(logical_role=role, event_counts_per_episode=events))
                    placements[f"role0_player{physical}"] = dict(
                        role0_physical_player=physical, episodes=2, all_complete_episodes=True,
                        all_finite=True, task_returns=[0., 0.], task_return_mean=0.,
                        successful_episodes=0, roles=roles)
                conditions[name] = dict(deterministic=name == "learned_greedy", role_controls=[0, 0],
                                        placements=placements)
            evaluation = dict(seed=1, horizon=400, all_arrays_on_gpu=True, shared_reward_counted_once=True,
                              event_order=list(EVENT_TYPES) + ["stay"], episodes_per_placement=2,
                              conditions=conditions, exports=exports)
            evaluation_path = training.parent / "evaluation.json"
            self.write(evaluation_path, evaluation)
            entries.append(dict(seed=seed, training_dir=str(training), evaluation_path=str(evaluation_path),
                                agent_paths=paths, environment_steps=10_000_000))
        manifest = dict(format="hsp-gpu-population-v1", expected_candidates=count, completed_count=count,
                        target_environment_steps=10_000_000, evaluation_seed=1,
                        evaluation_episodes_per_placement=2, selection_seed=0, candidates=entries)
        path = self.directory / "manifest.json"
        self.write(path, manifest)
        return path, manifest

    def test_column_normalization_keeps_author_epsilon_and_zero_columns(self):
        metric, denominator = normalize_events([[0, 0, 2], [0, 4, 4]])
        np.testing.assert_allclose(denominator, [.001, 4.001, 4.001])
        np.testing.assert_allclose(metric, [[0, 0, 2/4.001], [0, 4/4.001, 4/4.001]])
        self.assertTrue(np.isfinite(metric).all())
        with self.assertRaises(ValueError):
            normalize_events([[float("nan")]])

    def test_max_sum_not_max_min_and_seed_order_tie_breaking(self):
        selected, order = greedy_select([1, 2, 3, 4, 5], [[0], [1], [2], [3], [4]], 3, selection_seed=0)
        self.assertEqual(order, [5, 1, 2])  # A max-min algorithm would pick seed 3 third.
        self.assertEqual(selected, [1, 2, 5])
        selected, order = greedy_select([1, 2, 3, 4], np.zeros((4, 12)), 3, selection_seed=0)
        self.assertEqual(order, [1, 2, 3])
        self.assertEqual(len(set(selected)), 3)

    def test_selects_stochastic_role0_events_and_keeps_zero_reward_candidates(self):
        path, _ = self.fixture()
        report = select_population(path, self.directory / "selected", k=2)
        validated = json.loads((self.directory / "selected/validated_candidates.json").read_text())
        index = EVENT_TYPES.index("pickup_dish_from_D")
        self.assertEqual([x["role0_event_sum"][index] for x in validated["candidates"]], [5, 10, 15])
        self.assertEqual(len(report["event_types"]), 12)
        self.assertNotIn("stay", report["event_types"])
        self.assertFalse(report["task_reward_filter_applied"])
        self.assertTrue(all(x["quality"]["zero_task_return_with_training_partner"] for x in validated["candidates"]))
        pool = json.loads((self.directory / "selected/selected_pool.json").read_text())
        self.assertEqual(pool["count"], 2)
        self.assertTrue(all(x["role"] == 0 for x in pool["teammates"]))
        self.assertFalse(pool["complete_original_hsp_mixed_pool"])

    def test_refuses_incomplete_population_before_writing_a_selected_pool(self):
        path, manifest = self.fixture()
        manifest["completed_count"] = 2
        self.write(path, manifest)
        with self.assertRaisesRegex(ValueError, "All expected"):
            select_population(path, self.directory / "selected", k=2)
        self.assertFalse((self.directory / "selected").exists())

    def test_refuses_undertrained_candidate(self):
        path, manifest = self.fixture()
        result_path = Path(manifest["candidates"][0]["training_dir"]) / "result.json"
        result = json.loads(result_path.read_text()); result["environment_steps"] = 1_001_600
        self.write(result_path, result)
        with self.assertRaisesRegex(ValueError, "required formal training"):
            select_population(path, self.directory / "selected", k=2)

    def test_refuses_tampered_export_and_stale_evaluation(self):
        path, manifest = self.fixture()
        entry = manifest["candidates"][0]
        model = Path(entry["agent_paths"][0]); original = model.read_bytes()
        model.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            select_population(path, self.directory / "selected", k=2)
        model.write_bytes(original)
        evaluation_path = Path(entry["evaluation_path"])
        evaluation = json.loads(evaluation_path.read_text()); evaluation["exports"][0]["payload_sha256"] = "stale"
        self.write(evaluation_path, evaluation)
        with self.assertRaisesRegex(ValueError, "different model"):
            select_population(path, self.directory / "selected", k=2)

    def test_refuses_incomplete_eval_or_wrong_logical_role(self):
        path, manifest = self.fixture()
        evaluation_path = Path(manifest["candidates"][0]["evaluation_path"])
        original = json.loads(evaluation_path.read_text())
        for problem in ("incomplete", "role"):
            evaluation = copy.deepcopy(original)
            item = evaluation["conditions"]["learned_stochastic"]["placements"]["role0_player0"]
            if problem == "incomplete":
                item["all_complete_episodes"] = False
            else:
                item["roles"][0]["logical_role"] = 1
            self.write(evaluation_path, evaluation)
            with self.assertRaises(ValueError):
                select_population(path, self.directory / "selected", k=2)


if __name__ == "__main__":
    unittest.main()
