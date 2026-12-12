"""Host-only LBF FCP contracts; numerical execution is deferred to GPU2 check."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from lbf_gpu import fcp_manifest
from scripts.run_lbf_fcp_population import build_protocol, ROOT


class LBFPopulationContracts(unittest.TestCase):
    def setUp(self):
        parent = ROOT / ".tmp/lbf_fcp_host_tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_budget_and_native_episode_boundary(self):
        protocol = build_protocol(ROOT / "configs/lbf_fcp/population.json")
        self.assertEqual(protocol["target_environment_steps"], 120_000_000)
        self.assertEqual(protocol["target_updates"], 3000)
        self.assertEqual(protocol["updates_per_member"], 250)
        self.assertEqual(protocol["samples_per_update"], 80_000)
        self.assertEqual(protocol["environment_horizon"], 100)
        self.assertEqual(protocol["ppo_rollout_length"], 400)
        self.assertEqual(protocol["dropped_steps_per_member"], 0)

    def test_rejects_wrong_reward_or_signed_observation_encoding(self):
        cfg = json.loads((ROOT / "configs/lbf_fcp/population.json").read_text())
        for field, value in (("dense_shaping", True), ("observation_storage", "uint8")):
            changed = deepcopy(cfg)
            changed[field] = value
            file = self.root / "bad.json"
            file.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                build_protocol(file)

    def test_optimizer_is_inherited_not_reimplemented(self):
        tree = ast.parse((ROOT / "lbf_gpu/fcp_training.py").read_text())
        trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LBFFCPTrainer")
        self.assertEqual([base.id for base in trainer.bases], ["SharedPolicyPopulationTrainer"])
        self.assertNotIn("_optimize", [node.name for node in trainer.body if isinstance(node, ast.FunctionDef)])
        self.assertNotIn("uint8", (ROOT / "lbf_gpu/fcp_training.py").read_text())

    def pool(self):
        entries = []
        environment = json.loads((ROOT / "configs/lbf_gpu_7x7.json").read_text())
        for member in range(1, 13):
            for tag in ("init", "mid", "final"):
                model = self.root / f"member{member}_{tag}.msgpack"
                model.write_bytes(f"LBF policy{member} {tag}".encode())
                side = Path(str(model) + ".json")
                metadata = dict(format="lbf-hsp-s1-v1-agent", agent_config={"hidden_sizes": [64, 64]},
                    observation_dim=15, critic_dim=30, action_dim=6, payload_sha256=fcp_manifest.sha256(model),
                    provenance=dict(method="fcp", member_id=member, member_seed=member,
                                    environment=environment, purpose="training_pool",
                                    environment_steps=10_000_000 if tag == "final" else 40_000))
                side.write_text(json.dumps(metadata))
                entries.append(dict(seed=len(entries) + 1, member_id=member, member_seed=member, checkpoint_tag=tag,
                    model_path=str(model), metadata_path=str(side), payload_sha256=fcp_manifest.sha256(model),
                    metadata_sha256=fcp_manifest.sha256(side)))
        path = self.root / "pool.json"
        path.write_text(json.dumps(dict(format=fcp_manifest.FORMAT, method="fcp", purpose="training_pool",
            count=36, teammates=entries, environment=environment, source_sha256={})))
        return path

    def test_full_checkpoint_pool_identity_and_tamper_rejection(self):
        path = self.pool()
        validated = fcp_manifest.validate_pool(path, root=self.root)
        self.assertEqual(len(validated["partners"]), 36)
        self.assertEqual(validated["partner_architecture"]["observation_dim"], 15)
        model = Path(validated["partners"][0]["path"])
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "payload or lineage"):
            fcp_manifest.validate_pool(path, root=self.root)

    def test_missing_mid_checkpoint_rejected(self):
        path = self.pool()
        data = json.loads(path.read_text())
        data["teammates"][1]["checkpoint_tag"] = "final"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "complete12-member"):
            fcp_manifest.validate_pool(path, root=self.root)


if __name__ == "__main__":
    unittest.main()
