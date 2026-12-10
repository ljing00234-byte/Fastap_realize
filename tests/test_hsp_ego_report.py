"""CPU-only gates preventing unfinished or unrelated ego results in HTML.

The six cases exercise the report importer with synthetic in-memory records.
No learning framework, game, model deserializer or GPU is imported.
"""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import export_hsp_ego_report as report


class HSPEgoReportGateTests(unittest.TestCase):
    def setUp(self):
        temporary_root = report.ROOT / ".tmp/hsp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="ego_report_gate_", dir=temporary_root)
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name)
        self.pool_path = report.ROOT / "outputs/hsp_population_20261209/selected/selected_pool.json"
        model = self.run_dir / "agents/ego.msgpack"
        metadata_path = Path(str(model) + ".json")
        self.config = copy.deepcopy(report.read_json(
            report.ROOT / "configs/hsp_ego_counter_circuit_biased18.json"))
        self.config["final_eval_episodes_per_placement"] = 2
        target_steps = self.config["total_environment_steps"]
        update_steps = self.config["ppo"]["num_envs"] * self.config["ppo"]["rollout_length"]
        protocol = dict(configuration=self.config, partner_seeds=report.SEEDS,
                        input_sha256={str(self.pool_path): "poolhash"}, source_sha256={"source": "hash"})
        metadata = dict(
            format="hsp-gpu-ego-rnn-v1-agent", logical_role=1, payload_sha256="modelhash",
            provenance=dict(configuration=protocol, target_environment_steps=target_steps,
                            segment_endpoint_updates=target_steps // update_steps))
        evaluation = dict(
            format="hsp-gpu-recurrent-ego-evaluation-v1", protocol_sha256=report.object_sha256(protocol),
            training_environment_steps=target_steps,
            ego_export=dict(path=str(model), metadata_path=str(metadata_path),
                            payload_sha256="modelhash", metadata_sha256="metahash"),
            seed=self.config["evaluation_seed"], horizon=400, episodes_per_placement=2,
            partner_seeds=report.SEEDS, deterministic=False, shared_reward_counted_once=True,
            all_arrays_on_gpu=True, recurrent_carry_reset_each_episode=True, partners=[])
        for seed in report.SEEDS:
            placements = {}
            for role0 in (0, 1):
                score = 20 * (role0 + 1)
                placements[f"role0_player{role0}"] = dict(
                    task_returns=[score, score], episodes=2,
                    role0_physical_player=role0, ego_physical_player=1-role0,
                    all_complete_episodes=True, all_finite=True, successful_episodes=2,
                    task_return_mean=score, delivery_success_rate=1,
                    roles=[dict(event_counts_per_episode=dict(delivery=score / 20)),
                           dict(event_counts_per_episode=dict(delivery=0))])
            evaluation["partners"].append(dict(seed=seed, placements=placements))
        evaluation.update(evaluated_episodes=72, evaluated_environment_steps=28800,
                          successful_episodes=72, task_return_mean=30, delivery_success_rate=1)
        status = dict(status="complete", action="train", target_complete=True,
                      environment_steps=target_steps, export=str(model))
        self.files = {self.run_dir / "status.json": status,
                      self.run_dir / "protocol.json": protocol,
                      self.run_dir / "evaluation.json": evaluation,
                      metadata_path: metadata}
        self.hashes = {self.pool_path: "poolhash", model: "modelhash", metadata_path: "metahash"}

    def import_results(self):
        with patch.object(Path, "is_file", return_value=True), \
             patch.object(report, "read_json", side_effect=lambda path: self.files[path]), \
             patch.object(report, "sha256", side_effect=lambda path: self.hashes[path]):
            return report.verified_ego_evaluation(self.run_dir, self.config, self.pool_path)

    def test_final_bound_evaluation_imports_and_maps_ego_placement(self):
        result, reason = self.import_results()
        self.assertEqual(reason, "verified_final_evaluation")
        # role0_player1 means the ego is in physical position 0.
        self.assertEqual(result["rows"][0]["placements"][0]["mean"], 40)
        self.assertEqual(result["rows"][0]["placements"][1]["mean"], 20)

    def test_incomplete_training_remains_unmeasured(self):
        self.files[self.run_dir / "status.json"]["target_complete"] = False
        result, reason = self.import_results()
        self.assertIsNone(result)
        self.assertEqual(reason, "formal_training_target_not_complete")

    def test_preflight_remains_unmeasured(self):
        self.files[self.run_dir / "status.json"]["action"] = "check"
        result, reason = self.import_results()
        self.assertIsNone(result)
        self.assertEqual(reason, "formal_training_target_not_complete")

    def test_missing_model_binding_remains_unmeasured(self):
        self.files[self.run_dir / "evaluation.json"].pop("ego_export")
        result, reason = self.import_results()
        self.assertIsNone(result)
        self.assertIn("ego_export", reason)

    def test_wrong_export_checksum_remains_unmeasured(self):
        self.files[self.run_dir / "evaluation.json"]["ego_export"]["payload_sha256"] = "wrong"
        result, reason = self.import_results()
        self.assertIsNone(result)
        self.assertIn("checksum mismatch", reason)

    def test_inconsistent_summary_remains_unmeasured(self):
        self.files[self.run_dir / "evaluation.json"]["partners"][0]["placements"]["role0_player0"]["task_return_mean"] = 999
        result, reason = self.import_results()
        self.assertIsNone(result)
        self.assertIn("summaries disagree", reason)


if __name__ == "__main__":
    unittest.main()
