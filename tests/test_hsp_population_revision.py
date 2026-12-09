"""CPU-only tests for explicit HSP source provenance transitions."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_hsp_population as queue
from scripts import run_hsp_population_revision as revision


class RevisionTests(unittest.TestCase):
    def setUp(self):
        project = queue.ROOT
        temporary_root = project / "outputs" / "population_revision_tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pool = self.root / "outputs" / "pool"
        self.pool.mkdir(parents=True)
        self.base = json.loads((project / "configs/hsp_counter_circuit_first_teammate_fullbatch.json").read_text())
        self.base_path = self.root / "configs/base.json"
        queue.write_json(self.base_path, self.base)
        self.config = dict(format=queue.FORMAT, base_config=str(self.base_path),
                           seeds=[7, 1, 2, 3, 4, 5, 6, 8], steps_per_candidate=10000000,
                           expected_peak_mib=1536, allocator_overhead_mib=768,
                           evaluation_episodes_per_placement=100, evaluation_seed=1,
                           selection_size=4, selection_seed=0, existing_runs={})
        self.config_path = self.root / "configs/population.json"
        queue.write_json(self.config_path, self.config)
        names = ["hsp_gpu/__init__.py", "hsp_gpu/runner.py", "hsp_gpu/training.py",
                 "hsp_gpu/rewards.py", "hsp_gpu/agents.py", "hsp_gpu/environment.py",
                 "scripts/run_hsp_gpu.py", "scripts/run_hsp_population.py", "scripts/gpu2_monitor.py",
                 "scripts/run_nest_experiment1.py", "requirements-hsp-gpu-env-lock.txt"]
        for name in names:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"original fixture: {name}\n")
        self.old_files = {name: revision.file_sha(self.root / name) for name in names}
        queue.write_json(self.pool / "source_snapshot.json", {"files": self.old_files,
                         "git_head_at_queue_start": "fixture"})
        self.addCleanup(patch.stopall)
        patch.object(queue, "ROOT", self.root).start()
        patch.object(revision, "ROOT", self.root).start()
        original = queue.PopulationQueue(self.pool, self.config_path)
        original.freeze()
        queue.write_json(self.pool / "ledger.json", original.ledger)
        self.snapshot_bytes = (self.pool / "source_snapshot.json").read_bytes()
        self.frozen_bytes = (self.pool / "frozen_config.json").read_bytes()
        self.change_source("hsp_gpu/training.py", "only a reviewed execution scheduling change\n")
        self.change_source(revision.ENTRY, "reviewed continuation entry fixture\n")
        self.new_files = {name: revision.file_sha(self.root / name)
                          for name in [*self.old_files, revision.ENTRY]}
        self.evidence_path = self.root / "outputs" / "equivalence.json"
        self.evidence = {"accepted": True,
                         "checks": {name: True for name in revision.REQUIRED_CHECKS},
                         "source_files": {"hsp_gpu/training.py": self.new_files["hsp_gpu/training.py"]}}
        self.record = dict(id="execution-v1", reason="Measured scheduling-only acceleration",
                           original_source_snapshot_sha256=revision.file_sha(self.pool / "source_snapshot.json"),
                           original_frozen_config_sha256=revision.file_sha(self.pool / "frozen_config.json"),
                           old_files=self.old_files, new_files=self.new_files)
        self.record_path = self.pool / "revisions/reviewed.json"
        self.write_evidence()

    def change_source(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def write_record(self):
        queue.write_json(self.record_path, self.record)

    def write_evidence(self):
        queue.write_json(self.evidence_path, self.evidence)
        self.record["evidence"] = {"path": str(self.evidence_path), "sha256": revision.file_sha(self.evidence_path)}
        self.write_record()

    def prepared(self):
        candidate = revision.RevisionQueue(self.pool, self.config_path, self.record_path, retry_failed=True)
        candidate.freeze()
        return candidate

    def test_valid_revision_preserves_original_snapshots_and_validates_new_sources(self):
        candidate = self.prepared()
        candidate.verify_sources()
        self.assertEqual(candidate.sources["files"], self.new_files)
        self.assertEqual((self.pool / "source_snapshot.json").read_bytes(), self.snapshot_bytes)
        self.assertEqual((self.pool / "frozen_config.json").read_bytes(), self.frozen_bytes)

    def test_missing_record_or_wrong_original_snapshot_hash_fails(self):
        self.record_path.unlink()
        with self.assertRaisesRegex(ValueError, "revision id"):
            self.prepared()
        self.record["original_source_snapshot_sha256"] = "0" * 64
        self.write_record()
        with self.assertRaisesRegex(ValueError, "source snapshot checksum"):
            self.prepared()

    def test_incomplete_original_map_and_wrong_frozen_hash_fail(self):
        self.record["old_files"] = {name: sha for name, sha in self.old_files.items() if name != "hsp_gpu/rewards.py"}
        self.write_record()
        with self.assertRaisesRegex(ValueError, "complete original source map"):
            self.prepared()
        self.record["old_files"] = self.old_files
        self.record["original_frozen_config_sha256"] = "0" * 64
        self.write_record()
        with self.assertRaisesRegex(ValueError, "frozen configuration checksum"):
            self.prepared()

    def test_population_or_ppo_configuration_changes_are_not_execution_revisions(self):
        for field, value in (("evaluation_seed", 2), ("expected_peak_mib", 2000), ("seeds", [7, 8])):
            altered = deepcopy(self.config)
            altered[field] = value
            queue.write_json(self.config_path, altered)
            with self.assertRaises(ValueError):
                self.prepared()
        queue.write_json(self.config_path, self.config)
        altered = deepcopy(self.base)
        altered["ppo"]["update_epochs"] = 10
        queue.write_json(self.base_path, altered)
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            self.prepared()

    def test_reward_source_changes_and_unrecorded_modules_are_rejected(self):
        self.change_source("hsp_gpu/rewards.py", "changed rewards\n")
        self.record["new_files"]["hsp_gpu/rewards.py"] = revision.file_sha(self.root / "hsp_gpu/rewards.py")
        self.write_record()
        with self.assertRaisesRegex(ValueError, "Unreviewed source changes"):
            self.prepared()
        self.change_source("hsp_gpu/rewards.py", "original fixture: hsp_gpu/rewards.py\n")
        self.record["new_files"]["hsp_gpu/rewards.py"] = self.old_files["hsp_gpu/rewards.py"]
        self.change_source("hsp_gpu/unrecorded.py", "unrecorded\n")
        self.write_record()
        with self.assertRaisesRegex(ValueError, "omits or invents"):
            self.prepared()

    def test_evidence_requires_acceptance_and_every_required_check(self):
        for change in ("not_accepted", "false_required", "missing_required", "false_extra"):
            self.evidence = {"accepted": True, "checks": {name: True for name in revision.REQUIRED_CHECKS},
                             "source_files": {"hsp_gpu/training.py": self.new_files["hsp_gpu/training.py"]}}
            if change == "not_accepted":
                self.evidence["accepted"] = False
            elif change == "false_required":
                self.evidence["checks"]["training_state_bitwise_equal"] = False
            elif change == "missing_required":
                del self.evidence["checks"]["gpu_budget_respected"]
            else:
                self.evidence["checks"]["another_check"] = False
            self.write_evidence()
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "accept all required"):
                self.prepared()

    def test_corrupt_or_unrelated_evidence_is_rejected(self):
        self.evidence_path.write_text("changed evidence")
        with self.assertRaisesRegex(ValueError, "evidence checksum"):
            self.prepared()
        self.evidence["source_files"]["hsp_gpu/training.py"] = "0" * 64
        self.write_evidence()
        with self.assertRaisesRegex(ValueError, "did not test this execution source"):
            self.prepared()

    def test_later_source_or_review_changes_remain_rejected(self):
        candidate = self.prepared()
        self.change_source("hsp_gpu/training.py", "later edit\n")
        with self.assertRaisesRegex(ValueError, "Current source differs"):
            candidate.verify_sources()
        self.change_source("hsp_gpu/training.py", "only a reviewed execution scheduling change\n")
        self.record["reason"] = "edited after freeze"
        self.write_record()
        with self.assertRaisesRegex(RuntimeError, "record changed"):
            candidate.verify_sources()

    def test_completed_seven_candidates_are_verified_without_any_launch(self):
        candidate = self.prepared()
        for seed in [7, 1, 2, 3, 4, 5, 6]:
            candidate.entry(seed).update(status="complete", training_dir=str(self.pool / f"seed_{seed:03d}/train_001"),
                                         evaluation_path=str(self.pool / f"seed_{seed:03d}/eval_001/evaluation.json"))
        prior_entries = deepcopy(candidate.ledger["candidates"])
        with patch.object(queue, "validate_training", return_value=["a", "b"]) as train, \
                patch.object(queue, "validate_evaluation") as evaluate, patch.object(candidate, "launch") as launch:
            for seed in [7, 1, 2, 3, 4, 5, 6]:
                candidate.candidate(seed)
        self.assertEqual(train.call_count, 7)
        self.assertEqual(evaluate.call_count, 7)
        launch.assert_not_called()
        self.assertEqual(candidate.ledger["candidates"], prior_entries)
        candidate.write_manifest()
        manifest = queue.read_json(self.pool / "manifest.json")
        self.assertEqual(manifest["completed_count"], 7)
        self.assertEqual(manifest["source_snapshot"], str(self.pool / "source_snapshot.json"))
        self.assertEqual(manifest["source_revisions"][0]["id"], "execution-v1")
        self.assertTrue(all("execution_history" not in item for item in manifest["candidates"]))

    def test_new_attempt_records_revision_and_resume_without_replacing_original_entry(self):
        candidate = self.prepared()
        candidate.active_seed = 8
        directory = self.pool / "seed_008/train_002"
        checkpoint = str(self.pool / "seed_008/train_001/checkpoints/update_000100.msgpack")
        with patch.object(queue.PopulationQueue, "launch") as parent_launch:
            candidate.launch(directory, "train", ["--resume", checkpoint])
        parent_launch.assert_called_once_with(directory, "train", ["--resume", checkpoint])
        history = candidate.entry(8)["execution_history"][0]
        self.assertEqual(history["revision_id"], "execution-v1")
        self.assertEqual(history["resume_checkpoint"], checkpoint)


if __name__ == "__main__":
    unittest.main()
