"""Host-only normalization and evaluation-record integration contracts."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from hsp_gpu.evaluation_protocol import (TASK_REWARD_DEFINITION, digest, learned_evaluation_records,
                                        script_evaluation_records, normalize_partner_seat)
from scripts.normalize_overcooked_returns import normalize_records, records_from_document


class NormalizationTests(unittest.TestCase):
    def evaluation(self, *, script=False, seed=11001, value=20.0):
        placements = {f"role0_player{partner_seat}": dict(role0_physical_player=partner_seat,
            ego_physical_player=1-partner_seat, episodes=100, task_returns=[value]*100,
            all_complete_episodes=True, all_finite=True) for partner_seat in (0, 1)}
        partner = dict(script_name="deliver_soup", placements=placements) if script else dict(seed=seed, placements=placements)
        return dict(horizon=400, seed=30001, shared_reward_counted_once=True, episodes_per_placement=100,
                    partners=[partner], ego_export_sha256="ego-checkpoint")

    def response_run(self):
        return dict(target_environment_steps=10_000_000, completed_training_environment_steps=10_080_000,
                    selected_environment_steps=3_000_000, convergence_verified=False)

    def pair(self):
        ego = learned_evaluation_records(self.evaluation(), {11001: "partner-checkpoint"})
        report = self.evaluation(value=40.0, seed=0)
        report["ego_export_sha256"] = "selected-response-checkpoint"
        response = learned_evaluation_records(report, {0: "partner-checkpoint"}, response_run=self.response_run())
        return ego, response

    def test_payload_identity_survives_response_pool_renumbering(self):
        ego, response = self.pair()
        self.assertEqual({x["partner_id"] for x in ego}, {"learned:partner-checkpoint"})
        self.assertEqual({x["partner_id"] for x in response}, {"learned:partner-checkpoint"})
        result = normalize_records(ego, response)
        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(result["by_ego_physical_player"]["0"]["mean_partner_normalized_task_return"], .5)
        self.assertEqual(result["records"][0]["response_selected_checkpoint_environment_steps"], 3_000_000)
        self.assertEqual(result["records"][0]["response_completed_training_environment_steps"], 10_080_000)
        self.assertFalse(result["all_response_convergence_verified"])

    def test_explicit_completed_budget_does_not_use_early_checkpoint_age(self):
        ego, response = self.pair()
        response[0]["environment_steps"] = 3_000_000  # Legacy field may describe the selected model.
        result = normalize_partner_seat(ego[0], response[0])
        self.assertEqual(result["normalized_task_return"], .5)
        response[0].pop("completed_training_environment_steps")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            normalize_partner_seat(ego[0], response[0])

    def test_script_identity_matches_response_launcher_formula(self):
        evidence = dict(script_name="deliver_soup", reference_commit="source-commit",
                        adapter_source_sha256={"adapter.py": "source-sha"}, action_parity_verified=True)
        records = script_evaluation_records(self.evaluation(script=True), {"deliver_soup": evidence})
        expected = digest(dict(script_name="deliver_soup", reference_commit="source-commit",
                               adapter_source_sha256={"adapter.py": "source-sha"}))
        self.assertEqual(records[0]["partner_id"], "script:deliver_soup")
        self.assertEqual(records[0]["partner_payload_sha256"], expected)
        self.assertEqual(records[0]["task_reward_definition"], TASK_REWARD_DEFINITION)

    def test_missing_real_returns_or_partial_evaluation_cannot_make_records(self):
        report = self.evaluation()
        report["partners"][0]["placements"]["role0_player0"].pop("task_returns")
        with self.assertRaisesRegex(ValueError, "at least 100"):
            learned_evaluation_records(report, {11001: "weights"})
        report = self.evaluation()
        report["partners"][0]["placements"].pop("role0_player0")
        with self.assertRaisesRegex(ValueError, "both physical seats"):
            learned_evaluation_records(report, {11001: "weights"})
        with self.assertRaisesRegex(ValueError, "evaluation must run first"):
            records_from_document({"status": "planned", "task_return_mean": 0})

    def test_failure_flags_and_wrong_seat_mapping_are_not_ignored(self):
        report = self.evaluation()
        report["partners"][0]["placements"]["role0_player0"]["all_complete_episodes"] = False
        with self.assertRaisesRegex(ValueError, "complete-episode"):
            learned_evaluation_records(report, {11001: "weights"})
        report = self.evaluation()
        report["partners"][0]["placements"]["role0_player0"]["ego_physical_player"] = 0
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            learned_evaluation_records(report, {11001: "weights"})

    def test_exact_partner_seat_seed_and_episode_ids_must_match(self):
        ego, response = self.pair()
        for key, value in (("evaluation_seed", 123), ("partner_payload_sha256", "other"),
                           ("task_reward_definition", "shared_native_sparse_reward_counted_once")):
            modified = deepcopy(response)
            modified[0][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatch"):
                normalize_records(ego, modified)
        modified = deepcopy(response)
        modified[0]["episode_ids"] = list(reversed(range(100)))
        with self.assertRaisesRegex(ValueError, "episode IDs"):
            normalize_records(ego, modified)
        with self.assertRaisesRegex(ValueError, "lacks one physical seat"):
            normalize_records(ego, response[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate response"):
            normalize_records(ego, response + response)

    def test_undefined_denominators_are_reported_without_zero_imputation(self):
        ego, response = self.pair()
        for row in response:
            row["task_returns"] = [0.0]*100
        result = normalize_records(ego, response)
        for seat in ("0", "1"):
            self.assertIsNone(result["by_ego_physical_player"][seat]["mean_partner_normalized_task_return"])
            self.assertEqual(result["by_ego_physical_player"][seat]["undefined_partner_ids"], ["learned:partner-checkpoint"])

    def test_all_ego_records_require_one_checkpoint_identity(self):
        ego, response = self.pair()
        ego[0].pop("ego_export_sha256")
        with self.assertRaisesRegex(ValueError, "Every ego record"):
            normalize_records(ego, response)
        ego[0]["ego_export_sha256"] = "other-checkpoint"
        with self.assertRaisesRegex(ValueError, "one ego checkpoint"):
            normalize_records(ego, response)

    def test_cli_reads_existing_records_and_preserves_input_provenance(self):
        root = Path(__file__).resolve().parents[1]
        temporary_root = root / ".tmp/hsp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
            directory = Path(directory)
            ego, response = self.pair()
            ego_file, response_file, output = (directory/name for name in ("ego.json", "response.json", "normalized.json"))
            ego_file.write_text(json.dumps(dict(normalization_records=ego)))
            response_file.write_text(json.dumps(response))
            result = subprocess.run([sys.executable, "-B", str(root/"scripts/normalize_overcooked_returns.py"),
                str(output), "--ego-evaluation", str(ego_file), "--response-records", str(response_file)],
                cwd=root, text=True, capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = json.loads(output.read_text())
            self.assertEqual(len(saved["records"]), 2)
            self.assertEqual(len(saved["input_sha256"]), 2)


if __name__ == "__main__":
    unittest.main()
