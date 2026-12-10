"""CPU-only boundary tests for ego execution provenance transitions."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts import run_hsp_ego_revision as revision


class EgoRevisionTests(unittest.TestCase):
    def setUp(self):
        temporary_root = revision.ROOT / "outputs" / "ego_revision_tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.names = ["hsp_gpu/ego_training.py", "hsp_gpu/ego_agents.py", "hsp_gpu/ego_runner.py",
                      "hsp_gpu/environment.py", "scripts/run_hsp_ego.py"]
        for name in self.names + [revision.ENTRY, "configs/ego.json", "outputs/pool.json"]:
            self.write(name, {"fixture": name})
        sources = {str(self.root / name): revision.file_sha(self.root / name) for name in self.names}
        inputs = {str(self.root / name): revision.file_sha(self.root / name)
                  for name in ("configs/ego.json", "outputs/pool.json")}
        self.previous = dict(format="hsp-gpu-ego-rnn-v1", configuration={
            "total_environment_steps": 100000000,
            "ppo": {"num_envs": 8, "rollout_length": 400}},
            source_sha256=sources, input_sha256=inputs, partner_seeds=[1, 4],
            partners=[{"seed": 1}, {"seed": 4}], partner_architecture={"hidden_size": 64})
        self.parent_protocol = self.write("outputs/parent/protocol.json", self.previous)
        self.checkpoint = self.root / "outputs/parent/update_000250.msgpack"
        self.checkpoint.write_bytes(b"opaque checkpoint fixture")
        self.metadata_path = Path(str(self.checkpoint) + ".json")
        effective = revision.effective_configuration(self.previous)
        self.metadata = dict(format="hsp-gpu-ego-rnn-v1", upstream_commit=revision.HSP_SOURCE_COMMIT,
                             configuration=effective, configuration_sha256=revision.fingerprint(effective),
                             payload_sha256=revision.file_sha(self.checkpoint), update_count=250,
                             environment_steps=800000)
        self.write(self.metadata_path, self.metadata)
        self.current = deepcopy(self.previous)
        self.changed = "hsp_gpu/ego_training.py"
        self.write(self.changed, {"fixture": "measured execution change"})
        self.current["source_sha256"][str(self.root / self.changed)] = revision.file_sha(self.root / self.changed)
        self.record_path = self.root / "outputs/revision.json"
        self.evidence_path = self.root / "outputs/evidence.json"
        self.record = dict(format=revision.FORMAT, id="execution-v1", reason="Measured execution change",
            original_protocol_sha256=revision.file_sha(self.parent_protocol),
            old_source_sha256=deepcopy(sources), new_source_sha256=deepcopy(self.current["source_sha256"]),
            execution_source_sha256={revision.ENTRY: revision.file_sha(self.root / revision.ENTRY)},
            parent_checkpoint=dict(path=str(self.checkpoint), payload_sha256=revision.file_sha(self.checkpoint),
                                   metadata_sha256=revision.file_sha(self.metadata_path)))
        self.evidence = dict(accepted=True, checks={name: True for name in revision.REQUIRED_CHECKS},
                             source_files={self.changed: revision.file_sha(self.root / self.changed)})
        self.refresh_evidence()

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2) + "\n")
        return path

    def refresh_record(self):
        self.write(self.record_path, self.record)

    def refresh_evidence(self):
        self.write(self.evidence_path, self.evidence)
        self.record["evidence"] = {"path": str(self.evidence_path), "sha256": revision.file_sha(self.evidence_path)}
        self.refresh_record()

    def validate(self):
        return revision.validate_revision(self.record_path, parent_protocol_path=self.parent_protocol,
                                          checkpoint_path=self.checkpoint, current_protocol=self.current,
                                          root=self.root)

    def test_valid_revision_keeps_original_files_and_separates_load_save_provenance(self):
        original = {path: path.read_bytes() for path in (self.parent_protocol, self.checkpoint, self.metadata_path)}
        result = self.validate()
        self.assertEqual(result["status"], "validated_cpu_only")
        self.assertEqual(result["parent_configuration"], self.metadata["configuration"])
        self.assertEqual(result["current_configuration"]["source_sha256"], self.current["source_sha256"])
        self.assertEqual(result["current_configuration"]["execution_revision"]["id"], "execution-v1")
        self.assertEqual(result["initial_environment_steps"], 800000)
        self.assertEqual(original, {path: path.read_bytes() for path in original})

    def test_changed_scientific_config_or_pool_is_rejected(self):
        for key, value in (("configuration", {"ppo": {"num_envs": 16}}),
                           ("partner_seeds", [4, 1]), ("partners", [{"seed": 4}])):
            with self.subTest(key=key):
                previous = self.current[key]
                self.current[key] = value
                with self.assertRaisesRegex(ValueError, "Scientific configuration"):
                    self.validate()
                self.current[key] = previous

    def test_unknown_source_change_is_rejected(self):
        name = str(self.root / "hsp_gpu/environment.py")
        self.write(name, {"changed": True})
        self.current["source_sha256"][name] = revision.file_sha(name)
        self.record["new_source_sha256"] = deepcopy(self.current["source_sha256"])
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            self.validate()

    def test_incomplete_maps_and_unrecorded_module_are_rejected(self):
        original = deepcopy(self.record["old_source_sha256"])
        self.record["old_source_sha256"].pop(str(self.root / "hsp_gpu/environment.py"))
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "complete original"):
            self.validate()
        self.record["old_source_sha256"] = original
        self.refresh_record()
        self.write("hsp_gpu/unrecorded.py", {})
        with self.assertRaisesRegex(ValueError, "omits or invents"):
            self.validate()

    def test_live_source_or_input_change_is_rejected(self):
        path = self.root / self.changed
        original = path.read_bytes()
        self.write(path, {"later_edit": True})
        with self.assertRaisesRegex(ValueError, "Current source differs"):
            self.validate()
        path.write_bytes(original)
        self.write("outputs/pool.json", {"different_pool": True})
        with self.assertRaisesRegex(ValueError, "Current input differs"):
            self.validate()

    def test_parent_protocol_and_checkpoint_bytes_are_bound(self):
        old = self.record["original_protocol_sha256"]
        self.record["original_protocol_sha256"] = "0" * 64
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "Original protocol checksum"):
            self.validate()
        self.record["original_protocol_sha256"] = old
        self.refresh_record()
        self.checkpoint.write_bytes(b"changed checkpoint")
        with self.assertRaisesRegex(ValueError, "Parent checkpoint binding"):
            self.validate()

    def test_rehashed_wrong_parent_configuration_still_fails(self):
        self.metadata["configuration"] = revision.effective_configuration(self.current)
        self.metadata["configuration_sha256"] = revision.fingerprint(self.metadata["configuration"])
        self.write(self.metadata_path, self.metadata)
        self.record["parent_checkpoint"]["metadata_sha256"] = revision.file_sha(self.metadata_path)
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "original protocol"):
            self.validate()

    def test_checkpoint_counters_are_checked(self):
        self.metadata["environment_steps"] += 1
        self.write(self.metadata_path, self.metadata)
        self.record["parent_checkpoint"]["metadata_sha256"] = revision.file_sha(self.metadata_path)
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "checkpoint counters"):
            self.validate()

    def test_revision_entry_must_be_bound(self):
        self.record["execution_source_sha256"][revision.ENTRY] = "0" * 64
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "actual revision entry"):
            self.validate()

    def test_evidence_must_accept_all_checks_and_match_hash(self):
        for name in revision.REQUIRED_CHECKS:
            self.evidence["checks"][name] = False
            self.refresh_evidence()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "every required"):
                self.validate()
            self.evidence["checks"][name] = True
        self.refresh_evidence()
        self.evidence_path.write_text("changed evidence")
        with self.assertRaisesRegex(ValueError, "evidence checksum"):
            self.validate()

    def test_evidence_must_bind_actual_optimized_module(self):
        self.evidence["source_files"] = {"hsp_gpu/ego_agents.py": revision.file_sha(self.root / "hsp_gpu/ego_agents.py")}
        self.refresh_evidence()
        with self.assertRaisesRegex(ValueError, "did not test this execution source"):
            self.validate()

    def test_source_path_cannot_escape_project(self):
        self.record["execution_source_sha256"] = {"../elsewhere.py": "0" * 64}
        self.refresh_record()
        with self.assertRaisesRegex(ValueError, "parent traversal"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
