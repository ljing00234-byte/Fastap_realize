"""CPU integrity checks for population admission and interrupted checkpoints.

Model payloads below are deliberately small byte fixtures: these tests verify
queue provenance and checksum rules, not model inference or game simulation.
No numerical framework or GPU worker is imported or started.
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from scripts import run_lbf_hsp_population as queue


class LBFPopulationQueueTests(unittest.TestCase):
    def setUp(self):
        temporary_root = queue.ROOT / ".tmp/lbf/queue-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        population, base, candidates = queue.configuration(queue.ROOT / "configs/lbf_hsp_population.json")
        stride = base["ppo"]["num_envs"] * base["ppo"]["rollout_length"]
        target = ((population["steps_per_candidate"] + stride - 1) // stride) * stride
        self.spec = candidates[0]
        self.frozen = dict(format=population["format"], population_config=population,
                           base_config=base, candidates=candidates,
                           target_environment_steps=target, source_sha256={},
                           hsp_source_commit="79be728dafaa6217cc15d285525bb4dc149bdeda")
        self.settings = queue.candidate_config(base, self.spec, population)
        frozen_path = self.directory / "population_protocol.json"
        queue.write_json(frozen_path, self.frozen)
        train_dir = self.directory / self.spec["candidate_id"]
        self.candidate_protocol = dict(candidate=self.spec, config=self.settings,
            population_protocol_path=str(frozen_path), population_protocol_sha256=queue.file_hash(frozen_path))
        queue.write_json(train_dir / "protocol.json", self.candidate_protocol)

        agent_paths, agent_hashes, metadata_hashes = [], [], []
        for role in ("biased_teammate", "adaptive_partner"):
            path = train_dir / f"{role}.msgpack"
            path.write_bytes(f"fixture-only-{role}".encode())
            digest = queue.file_hash(path)
            metadata = dict(format="lbf-hsp-s1-v1-agent", role=role,
                agent_config=deepcopy(self.settings["agent"]), observation_dim=15,
                critic_dim=30, action_dim=6, contains_optimizer=False,
                provenance=deepcopy(self.candidate_protocol), payload_sha256=digest,
                value_output="normalized", value_normalization=dict(enabled=True, mean=0., var=1.))
            metadata_path = Path(str(path) + ".json")
            queue.write_json(metadata_path, metadata)
            agent_paths.append(str(path))
            agent_hashes.append(digest)
            metadata_hashes.append(queue.file_hash(metadata_path))

        per_role = population["evaluation_episodes_per_role"]
        count = 2 * per_role
        conditions = {}
        for name in ("trained_pair", "candidate_with_noop", "candidate_with_random",
                     "adaptive_with_noop", "adaptive_with_random"):
            collected = 3 if name == "trained_pair" else 0
            records = [dict(board_id=i % per_role, candidate_physical_agent=i // per_role,
                food_collected=collected, completed=bool(collected), any_food=bool(collected),
                episode_length=20 if collected else 100, team_return=collected / 6.,
                native_agent_returns=[collected / 6., collected / 6.],
                collection_events_with_both_load=collected, invalid_actions=0)
                for i in range(count)]
            conditions[name] = dict(n_episodes=count, episodes=records,
                mean_food_collected=float(collected), food_fraction=collected / 3.,
                success_rate=float(bool(collected)), any_food_rate=float(bool(collected)),
                mean_team_return=collected / 6., successful_episodes=count if collected else 0,
                collected_food_items=count * collected,
                collection_events_with_both_load=count * collected, invalid_actions=0)
        self.evaluation_path = train_dir / "evaluation_final.json"
        self.evaluation = dict(format="lbf-hsp-pair-evaluation-v1", candidate=self.spec,
            environment_steps=target, training_seed=self.spec["seed"], seed=population["evaluation_seed"],
            episodes_per_role=per_role, episodes_per_condition=count, checkpoint_reload_exact=True,
            all_numerical_arrays_on_gpu=True, evaluation_uses_reloaded_exports=True,
            conditions=conditions, events=dict(eventpass_matches_quality=True, all_arrays_on_gpu=True,
                event_names=[f"collect_from_{side}" for side in population["preferred_sides"]],
                selection_vector=[6., 0., 0., 0.]))
        queue.write_json(self.evaluation_path, self.evaluation)
        self.entry = dict(**self.spec, environment_steps=target, training_dir=str(train_dir),
            agent_paths=agent_paths, agent_sha256=agent_hashes, agent_metadata_sha256=metadata_hashes,
            evaluation_path=str(self.evaluation_path), evaluation_sha256=queue.file_hash(self.evaluation_path),
            selection_vector=[6., 0., 0., 0.])

    def checkpoint(self, name, steps, *, settings=None, metadata=True):
        path = self.directory / name
        path.write_bytes(f"checkpoint-fixture-{steps}".encode())
        if metadata:
            queue.write_json(Path(str(path) + ".json"), dict(
                format="lbf-hsp-s1-v1", config=deepcopy(self.settings if settings is None else settings),
                payload_sha256=queue.file_hash(path), environment_steps=steps))
        return path

    def test_complete_two_role_entry_is_accepted(self):
        self.assertIsNone(queue.validate_entry(self.entry, self.frozen))

    def test_empty_export_list_cannot_mark_candidate_complete(self):
        entry = deepcopy(self.entry)
        entry["agent_paths"] = []
        with self.assertRaisesRegex(ValueError, "Exactly two"):
            queue.validate_entry(entry, self.frozen)

    def test_wrong_role_or_provenance_is_rejected_with_fresh_metadata_checksum(self):
        metadata_path = Path(self.entry["agent_paths"][0] + ".json")
        original = queue.read_json(metadata_path)
        for change in ("role", "provenance"):
            with self.subTest(change=change):
                metadata = deepcopy(original)
                if change == "role":
                    metadata["role"] = "adaptive_partner"
                else:
                    metadata["provenance"]["candidate"]["seed"] += 1
                queue.write_json(metadata_path, metadata)
                entry = deepcopy(self.entry)
                entry["agent_metadata_sha256"][0] = queue.file_hash(metadata_path)
                with self.assertRaisesRegex(ValueError, "role, architecture or provenance"):
                    queue.validate_entry(entry, self.frozen)

    def test_wrong_training_seed_is_rejected_with_fresh_evaluation_checksum(self):
        evaluation = deepcopy(self.evaluation)
        evaluation["training_seed"] += 1
        queue.write_json(self.evaluation_path, evaluation)
        entry = deepcopy(self.entry)
        entry["evaluation_sha256"] = queue.file_hash(self.evaluation_path)
        with self.assertRaisesRegex(ValueError, "Evaluation does not match"):
            queue.validate_entry(entry, self.frozen)

    def test_interrupted_new_checkpoint_is_recorded_and_earlier_valid_one_is_chosen(self):
        earlier = self.checkpoint("checkpoint_12800.msgpack", 12800)
        incomplete = self.checkpoint("checkpoint_25600.msgpack", 25600, metadata=False)
        rejection_path = self.directory / "rejected_checkpoints.json"
        selected = queue.resumable_checkpoint([incomplete, earlier], self.settings, rejection_path)
        self.assertEqual(selected, earlier)
        rejected = queue.read_json(rejection_path)["rejected_checkpoints"]
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["path"], str(incomplete))
        self.assertIn("FileNotFoundError", rejected[0]["error"])

    def test_incompatible_complete_checkpoint_fails_without_silent_fallback(self):
        earlier = self.checkpoint("checkpoint_12800.msgpack", 12800)
        incompatible = deepcopy(self.settings)
        incompatible["seed"] += 1
        later = self.checkpoint("checkpoint_25600.msgpack", 25600, settings=incompatible)
        with self.assertRaisesRegex(RuntimeError, "configuration differs"):
            queue.resumable_checkpoint([earlier, later], self.settings, self.directory / "rejected.json")

    def test_no_valid_partial_checkpoint_refuses_silent_restart(self):
        incomplete = self.checkpoint("checkpoint_12800.msgpack", 12800, metadata=False)
        rejection_path = self.directory / "rejected.json"
        with self.assertRaisesRegex(RuntimeError, "No valid checkpoint remains"):
            queue.resumable_checkpoint([incomplete], self.settings, rejection_path)
        self.assertEqual(len(queue.read_json(rejection_path)["rejected_checkpoints"]), 1)


if __name__ == "__main__":
    unittest.main()
