"""Config/provenance contracts: deliberately do not import JAX or run a device."""

import unittest

from jaxaht_integration.pipeline import (
    TRAIN_STAGES,
    build_config,
    validate_source_purposes,
)


class OfficialConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = {stage: build_config(stage) for stage in TRAIN_STAGES}

    def test_all_three_ego_conditions_use_identical_official_ppo(self):
        configs = [self.plans[stage]["config"]["algorithm"]
                   for stage in ("ego-brdiv", "ego-trajedi", "ego-union")]
        self.assertEqual(configs[0], configs[1])
        self.assertEqual(configs[1], configs[2])
        self.assertEqual(configs[0]["NUM_EGO_TRAIN_SEEDS"], 1)
        self.assertEqual(configs[0]["EGO_ACTOR_TYPE"], "s5")
        # This is the standalone CC ego default, not BRDiv's nested ego config.
        self.assertEqual(configs[0]["CLIP_EPS"], 0.1)
        self.assertEqual(configs[0]["ENT_COEF"], 0.001)

    def test_k8_override_preserves_k5_defaults_and_tuned_parameters(self):
        for stage in ("brdiv", "trajedi"):
            with self.subTest(stage=stage):
                plan = self.plans[stage]
                original = plan["official_defaults"]["algorithm"]
                effective = plan["config"]["algorithm"]
                self.assertEqual(original["PARTNER_POP_SIZE"], 5)
                self.assertEqual(effective["PARTNER_POP_SIZE"], 8)
                self.assertEqual(effective["NUM_SEEDS"], 1)
                for key in ("LR", "ENT_COEF", "CLIP_EPS", "UPDATE_EPOCHS", "TOTAL_TIMESTEPS"):
                    self.assertEqual(original[key], effective[key])
                override = next(row for row in plan["overrides"] if row["key"] == "algorithm.PARTNER_POP_SIZE")
                self.assertEqual((override["official"], override["effective"]), (5, 8))

    def test_full_budgets_follow_each_upstream_counter(self):
        expected = {
            "brdiv": (330000000, 25600, 12890, 329984000),
            "trajedi": (390000000, 70400, 5539, 389945600),
            "ego-brdiv": (60000000, 51200, 1171, 59955200),
        }
        for stage, values in expected.items():
            with self.subTest(stage=stage):
                budget = self.plans[stage]["budget"]
                actual = tuple(budget[key] for key in (
                    "configured_timesteps", "timesteps_per_update_official_counter",
                    "num_updates", "executed_timesteps_official_counter"))
                self.assertEqual(actual, values)

    def test_bounded_checkpoint_capacity_covers_first_and_final_updates(self):
        # Upstream stores when (update - 1) % interval == 0 OR update == N.
        # N=1 must store once, while N>1 needs two slots; with one slot the
        # final write for N>1 is out of bounds and JAX silently drops it.
        for stage in TRAIN_STAGES:
            for updates in (1, 2, 3):
                with self.subTest(stage=stage, updates=updates):
                    plan = build_config(stage, updates=updates)
                    algorithm = plan["config"]["algorithm"]
                    slots = algorithm["NUM_CHECKPOINTS"]
                    interval = updates // max(1, slots - 1)
                    stored_updates = [i for i in range(1, updates + 1)
                                      if (i - 1) % interval == 0 or i == updates]
                    self.assertGreater(interval, 0)
                    self.assertEqual(len(stored_updates), slots)
                    self.assertEqual(stored_updates[-1], updates)
                    self.assertEqual(plan["budget"]["num_updates"], updates)
                    self.assertEqual(algorithm["ROLLOUT_LENGTH"], 400)
                    self.assertEqual(algorithm["NUM_EVAL_EPISODES"], 1)
                    self.assertEqual(plan["purpose"], "bounded_integration_check")

    def test_resource_override_changes_parallelism_but_not_full_step_budget(self):
        for stage in TRAIN_STAGES:
            with self.subTest(stage=stage):
                plan = build_config(stage, num_envs=8, conf_envs=8, br_envs=8)
                self.assertEqual(plan["budget"]["configured_timesteps"],
                                 self.plans[stage]["budget"]["configured_timesteps"])
                self.assertEqual(plan["config"]["algorithm"]["ROLLOUT_LENGTH"], 400)
                reasons = [x["reason"] for x in plan["overrides"]]
                self.assertIn("explicit shared-GPU memory/resource override", reasons)

    def test_invalid_minibatch_and_update_settings_rejected(self):
        cases = [("brdiv", {"num_envs": 7}), ("trajedi", {"conf_envs": 7}),
                 ("trajedi", {"br_envs": 0}), ("ego-brdiv", {"num_envs": 12}),
                 ("brdiv", {"updates": 0}), ("brdiv", {"population_size": 1})]
        for stage, overrides in cases:
            with self.subTest(stage=stage, overrides=overrides), self.assertRaises(ValueError):
                build_config(stage, **overrides)


class SourcePurposeTests(unittest.TestCase):
    def test_formal_ego_rejects_short_check_pool_and_mixed_union(self):
        full = {"purpose": "official_budget_training"}
        short = {"purpose": "bounded_integration_check"}
        for sources in ([short], [full, short], [short, full]):
            with self.subTest(sources=sources), self.assertRaisesRegex(ValueError, "bounded-check pools"):
                validate_source_purposes("official_budget_training", sources)

    def test_formal_ego_accepts_only_formal_sources(self):
        full = {"purpose": "official_budget_training"}
        validate_source_purposes("official_budget_training", [full])
        validate_source_purposes("official_budget_training", [full, full])

    def test_short_integration_can_use_short_or_formal_sources(self):
        validate_source_purposes("bounded_integration_check", [
            {"purpose": "bounded_integration_check"}, {"purpose": "official_budget_training"}])


if __name__ == "__main__":
    unittest.main()
