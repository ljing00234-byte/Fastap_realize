"""Host-only evidence contracts: no simulation or policy execution."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import hashlib
import tempfile
import sys
import unittest

import numpy as np

from hsp_gpu.evaluation_protocol import (normalize_partner_seat, validate_split_lineage,
                                        validate_evaluation_plan, validate_artifacts)
from hsp_gpu.overcooked_parity import (canonical_gpu, project_gpu_observation_to_cpu,
                                     observation_differences, validate_actions)
from scripts.check_overcooked_script_parity import coupled_choices


class EvaluationProtocolTests(unittest.TestCase):
    def partner(self, name, run, member, payload):
        return dict(partner_id=name, kind="learned", source_run_id=run,
                    source_member_id=member, payload_sha256=payload)

    def records(self):
        ego = dict(partner_id="heldout_1", partner_payload_sha256="partner-weights", ego_physical_player=0,
                   horizon=400, task_reward_definition="native_shared_delivery_reward_counted_once",
                   evaluation_seed=23001, task_returns=[20.0] * 100)
        response = {**ego, "task_returns": [40.0] * 100, "target_environment_steps": 10_000_000,
                    "environment_steps": 10_000_000, "convergence_verified": False}
        return ego, response

    def test_lineage_rejects_different_checkpoints_of_same_training_policy(self):
        train = self.partner("train_final", "run-a", 1, "final")
        test = self.partner("heldout_mid", "run-a", 1, "middle")
        with self.assertRaisesRegex(ValueError, "lineage leaks"):
            validate_split_lineage([train], [], [test])
        test["source_run_id"] = "independent-run"
        self.assertEqual(validate_split_lineage([train], [], [test])["test"]["source_policies"], 1)

    def test_payload_copy_is_not_an_independent_partner(self):
        train = self.partner("a", "a", 1, "same-bytes")
        test = self.partner("b", "b", 2, "same-bytes")
        with self.assertRaisesRegex(ValueError, "payload leaks"):
            validate_split_lineage([train], [], [test])

    def test_normalization_keeps_seat_and_convergence_limit(self):
        ego, response = self.records()
        result = normalize_partner_seat(ego, response)
        self.assertEqual(result["normalized_task_return"], 0.5)
        self.assertFalse(result["response_convergence_verified"])
        self.assertFalse(result["best_response_optimality_verified"])
        response["ego_physical_player"] = 1
        with self.assertRaisesRegex(ValueError, "ego_physical_player"):
            normalize_partner_seat(ego, response)

    def test_undefined_denominator_and_above_one_are_not_hidden(self):
        ego, response = self.records()
        response["task_returns"] = [0.0] * 100
        self.assertIsNone(normalize_partner_seat(ego, response)["normalized_task_return"])
        response["task_returns"] = [10.0] * 100
        self.assertEqual(normalize_partner_seat(ego, response)["normalized_task_return"], 2.0)

    def test_short_evaluation_or_incomplete_response_is_rejected(self):
        ego, response = self.records()
        ego["task_returns"] = [20.] * 99
        with self.assertRaisesRegex(ValueError, "at least 100"):
            normalize_partner_seat(ego, response)
        ego, response = self.records()
        response["environment_steps"] = 9_000_000
        with self.assertRaisesRegex(ValueError, "incomplete"):
            normalize_partner_seat(ego, response)

    def test_unverified_script_fails_closed(self):
        entry = dict(kind="official_script", reference_commit="reference", script_name="deliver_soup")
        with self.assertRaisesRegex(ValueError, "not verified"):
            validate_artifacts([entry], Path.cwd())

    def test_stale_script_parity_is_rejected(self):
        temp_root = Path(__file__).resolve().parents[1] / ".tmp/hsp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
            root = Path(temporary)
            source = root / "hsp_gpu/official_scripts.py"
            source.parent.mkdir()
            source.write_text("verified adapter source")
            report = root / "parity.json"
            report.write_text(json.dumps(dict(reference_commit="source", script_name="deliver_soup",
                action_parity_verified=True, adapter_source_sha256={"hsp_gpu/official_scripts.py":
                hashlib.sha256(source.read_bytes()).hexdigest()})))
            entry = dict(kind="official_script", reference_commit="source", script_name="deliver_soup",
                         gpu_adapter_verified=True, adapter_parity_report=str(report))
            validate_artifacts([entry], root)
            source.write_text("modified adapter")
            with self.assertRaisesRegex(ValueError, "changed after action parity"):
                validate_artifacts([entry], root)

    def test_coupled_random_tape_restores_original_rng_functions(self):
        import random
        previous_python, previous_numpy = random.choice, np.random.choice
        with coupled_choices([.75, .1, .9]) as cursor:
            self.assertEqual(random.choice([0, 1, 2, 3]), 3)
            self.assertEqual(np.random.choice(np.array([0, 1]), p=[.5, .5]), 0)
            self.assertEqual(random.choice(["left", "right"]), "right")
            self.assertEqual(cursor[0], 3)
        self.assertIs(random.choice, previous_python)
        self.assertIs(np.random.choice, previous_numpy)

    def test_plan_does_not_claim_runtime_ready(self):
        path = Path(__file__).resolve().parents[1] / "configs/overcooked_heldout_evaluation.json"
        config = json.loads(path.read_text())
        result = validate_evaluation_plan(config)
        self.assertTrue(result["plan_valid"])
        self.assertFalse(result["runtime_ready"])
        config["test_seed"] = config["training_pool_validation_seed"]
        with self.assertRaisesRegex(ValueError, "separate"):
            validate_evaluation_plan(config)


class ParityCanonicalizationTests(unittest.TestCase):
    def test_pinned_cpu_observation_hides_unowned_soup_when_a_player_holds_soup(self):
        # Offline reference encoding of a fixed saved state, with no rollout.
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "third_party/HSP"))
        from hsp.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import (
            OvercookedGridworld, OvercookedState, PlayerState, ObjectState)
        mdp = OvercookedGridworld.from_layout_name("random3")
        pot = ObjectState("soup", (3, 0), ("onion", 3, 20))
        players = [PlayerState((6, 2), (0, 1), ObjectState("dish", (6, 2))),
                   PlayerState((4, 1), (0, -1), ObjectState("soup", (4, 1), ("onion", 3, 20)))]
        state = OvercookedState(players, {(3, 0): pot}, None, timestep=78)
        hidden = np.stack(mdp.lossless_state_encoding(state))
        self.assertEqual(state.objects[(3, 0)].state, ("onion", 3, 20))
        np.testing.assert_array_equal(hidden[:, 3, 0, 15:17], [[0, 0], [0, 0]])
        state.players[1].remove_object()
        visible = np.stack(mdp.lossless_state_encoding(state))
        np.testing.assert_array_equal(visible[:, 3, 0, 15:17], [[3, 20], [3, 20]])
        differences = observation_differences(visible, hidden)
        self.assertGreaterEqual(differences["differing_elements"], 4)
        self.assertTrue(any(x["feature"] == "elapsed_cooking_time" for x in differences["examples"]))

    def test_actions_require_physical_integer_pairs(self):
        self.assertEqual(validate_actions([[5, 4], [0, 2]]), [[5, 4], [0, 2]])
        for values in ([], [[6, 1]], [[True, 2]], [[1]], [[1.0, 2]]):
            with self.assertRaises(ValueError):
                validate_actions(values)

    def test_projection_maps_coordinates_clock_and_occupied_counter(self):
        rows = ("XPX", "1 2")
        obs = np.zeros((2, 2, 3, 26), dtype=np.float32)
        obs[:, 0, 1, 10] = 1  # pot at x=1,y=0
        obs[:, 0, 1, 18] = 3  # three onions in cooking soup
        obs[:, 0, 1, 20] = 7  # countdown seven = elapsed thirteen
        obs[:, 0, 0, 23] = 1  # onion on counter hides native wall channel
        mapped = project_gpu_observation_to_cpu(obs, rows)
        self.assertEqual(mapped.shape, (2, 3, 2, 20))
        self.assertTrue(np.all(mapped[:, 1, 0, 16] == 13))
        self.assertTrue(np.all(mapped[:, 1, 0, 15] == 3))
        self.assertTrue(np.all(mapped[:, 0, 0, 11] == 1))
        self.assertTrue(np.all(mapped[:, 0, 0, 19] == 1))
        obs[:, 0, 1, 16] = 3
        obs[:, 0, 1, 18] = 0
        obs[:, 0, 1, 20] = 0
        self.assertTrue(np.all(project_gpu_observation_to_cpu(obs, rows)[:, 1, 0, 16] == 0))

    def test_canonical_pots_and_held_soup(self):
        rows = ("XPX", "1 2")
        maze = np.zeros((2, 3, 3), dtype=np.uint8)
        maze[0, 1] = [8, 0, 19]
        state = SimpleNamespace(agent_pos=np.array([[0, 1], [2, 1]]), agent_inv=np.array([9, 1]),
                                agent_dir_idx=np.array([0, 2]), maze_map=maze, time=7)
        data = canonical_gpu(state, rows)
        self.assertEqual(data["objects"], [dict(position=[1, 0], name="soup", state=["onion", 3, 1])])
        self.assertEqual(data["players"][0]["held"]["state"], ["onion", 3, 20])


if __name__ == "__main__":
    unittest.main()
