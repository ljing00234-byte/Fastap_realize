"""Host admission tests for frozen LBF FCP recurrent ego experiments."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lbf_gpu import fcp_ego_protocol as protocol
from scripts.run_lbf_fcp_ego_suite import build_suite


class LBFFCPEgoHostTests(unittest.TestCase):
    def setUp(self):
        scratch = protocol.ROOT / ".tmp" / "lbf_fcp_ego_tests"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = protocol.read(protocol.ROOT / "configs/lbf_fcp/ego_seed1.json")

    def make_pool(self):
        entries = []
        for member in range(1, 13):
            for tag in ("init", "mid", "final"):
                model = self.root / f"member{member}_{tag}.msgpack"
                model.write_bytes(f"independent model {member} {tag}".encode())
                metadata = dict(format="lbf-hsp-s1-v1-agent", agent_config={"hidden_sizes": [64, 64]},
                    observation_dim=15, critic_dim=30, action_dim=6, role=0,
                    payload_sha256=protocol.sha256(model), provenance=dict(method="fcp", member_id=member,
                        member_seed=member, environment=self.cfg["environment"], purpose="training_pool",
                        environment_steps=10_000_000 if tag == "final" else 40_000))
                sidecar = Path(str(model) + ".json")
                protocol.write_json(sidecar, metadata)
                entries.append(dict(seed=len(entries) + 1, member_id=member, member_seed=member,
                    checkpoint_tag=tag, model_path=str(model), metadata_path=str(sidecar),
                    payload_sha256=protocol.sha256(model), metadata_sha256=protocol.sha256(sidecar)))
        pool = self.root / "pool.json"
        protocol.write_json(pool, dict(format="lbf-fcp-frozen-pool-v1", method="fcp", purpose="training_pool",
            count=36, teammates=entries, environment=self.cfg["environment"], source_sha256={}))
        self.cfg["selected_pool"] = str(pool)
        config = self.root / "config.json"
        protocol.write_json(config, self.cfg)
        return config, pool

    def test_three_seeds_have_same_settings_and_explicit_floor_budget(self):
        original = deepcopy(self.cfg)
        original.pop("seed")
        for seed in (1, 2, 3):
            cfg = protocol.read(protocol.ROOT / f"configs/lbf_fcp/ego_seed{seed}.json")
            result = protocol.validate_configuration(cfg)
            self.assertEqual(result["target_updates"], 833)
            self.assertEqual(result["actual_environment_steps"], 99_960_000)
            self.assertEqual(result["dropped_remainder_environment_steps"], 40_000)
            self.assertEqual(cfg.pop("seed"), seed)
            self.assertEqual(cfg, original)

    def test_pool_loads_without_gpu_and_preserves_environment_and_ids(self):
        config, _ = self.make_pool()
        result = protocol.build_protocol(config)
        self.assertEqual(result["partner_ids"], list(range(1, 37)))
        self.assertEqual(result["partner_architecture"]["observation_dim"], 15)
        self.assertEqual(result["configuration"]["environment"]["horizon"], 100)
        self.assertEqual(result["configuration"]["ppo"]["rollout_length"], 400)
        protocol.verify_files(result)
        Path(result["partners"][0]["path"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Frozen input"):
            protocol.verify_files(result)

    def test_rejects_uint8_and_scientific_budget_changes(self):
        changes = (
            lambda c: c["execution"].update(compact_rollout_observations=True),
            lambda c: c["ppo"].update(num_envs=8),
            lambda c: c["ppo"].update(update_epochs=5),
            lambda c: c["environment"].update(horizon=400),
            lambda c: c.update(evaluation_seed=20001),
        )
        for change in changes:
            cfg = deepcopy(self.cfg)
            change(cfg)
            with self.assertRaises(ValueError):
                protocol.validate_configuration(cfg)

    def test_rollout_aggregation_uses_food_completion_and_separate_ego_seats(self):
        episodes = [dict(ego_physical_agent=0, completed=True, team_return=.5, food_collected=3),
                    dict(ego_physical_agent=1, completed=False, team_return=1/6, food_collected=1)]
        result = protocol.summarize_evaluation([dict(episodes=episodes)])
        self.assertEqual(result["summary"]["success_rate"], .5)
        self.assertEqual(result["by_ego_physical_agent"]["0"]["success_rate"], 1.)
        self.assertEqual(result["by_ego_physical_agent"]["1"]["success_rate"], 0.)
        self.assertEqual(result["summary"]["mean_food_collected"], 2.)

    def test_suite_requires_matching_completed_profile(self):
        config, _ = self.make_pool()
        one = protocol.build_protocol(config)
        def fake_build(path):
            result = deepcopy(one)
            result["configuration"]["seed"] = int(Path(path).stem[-1])
            return result
        profile_dir = self.root / "profile"
        protocol.write_json(profile_dir / "protocol.json", one)
        protocol.write_json(profile_dir / "memory_profile.json", dict(within_compiler_budget=True,
            executed_training_updates=0, expected_process_peak_mib=3000))
        protocol.write_json(profile_dir / "status.json", dict(status="profile_complete"))
        with patch("scripts.run_lbf_fcp_ego_suite.build_protocol", side_effect=fake_build):
            suite = build_suite(profile_dir, 3000)
            self.assertEqual(suite["total_actual_environment_steps"], 299_880_000)
            protocol.write_json(profile_dir / "memory_profile.json", dict(within_compiler_budget=False,
                executed_training_updates=0, expected_process_peak_mib=3000))
            with self.assertRaisesRegex(ValueError, "successful seed1"):
                build_suite(profile_dir, 3000)

    def test_completion_rejects_missing_integrity_checks_even_after_full_step_count(self):
        config, _ = self.make_pool()
        frozen = protocol.build_protocol(config)
        run = self.root / "complete"
        protocol.write_json(run / "protocol.json", frozen)
        protocol.write_json(run / "status.json", dict(status="complete", target_complete=True, environment_steps=99_960_000))
        protocol.write_json(run / "latest_checkpoint.json", dict(update=833))
        protocol.write_json(run / "validation.json", dict(checkpoint_roundtrip=False))
        with self.assertRaisesRegex(ValueError, "integrity"):
            protocol.validate_completed(run, frozen)


if __name__ == "__main__":
    unittest.main()
