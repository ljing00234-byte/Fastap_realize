"""Evaluator counting/role-control checks, not tests of learned skill."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp

from lbf_gpu import LBFConfig, LBFEnvironment
from lbf_gpu.evaluation import build_evaluator


class _PreparedEnvironment:
    """Prepared one-food board isolates successful LOAD and absorbing terminals."""

    def __init__(self):
        self.base = LBFEnvironment(replace(LBFConfig(), num_food=1, horizon=3))
        self.config = self.base.config
        self.horizon = self.base.horizon
        self.num_agents = 2
        self.action_names = self.base.action_names

    def reset(self, key):
        _, state = self.base.reset(key)
        state = state.replace(agents=state.agents.replace(
            position=jnp.asarray(((3, 2), (3, 4)), jnp.int32),
            level=jnp.asarray((1, 1), jnp.int32)),
            food_items=state.food_items.replace(position=jnp.asarray(((3, 3),), jnp.int32),
                                                level=jnp.asarray((2,), jnp.int32)))
        return self.base.observe(state), state

    def step(self, key, state, actions):
        return self.base.step(key, state, actions)


class _LoadPolicy:
    def policy(self, params, observations, available_actions=None):
        del params, available_actions
        return jnp.broadcast_to(jnp.asarray((-1e9, -1e9, -1e9, -1e9, -1e9, 0.)),
                                (*observations.shape[:-1], 6))


class LBFGPUEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Use the monitored GPU launcher")

    def test_cooperation_and_replacement_controls_count_terminal_reward_once(self):
        evaluator = build_evaluator(_PreparedEnvironment(), _LoadPolicy(), episodes_per_role=2)
        result = evaluator(({}, {}), seed=97)
        paired = result["conditions"]["trained_pair"]
        self.assertEqual(paired["n_episodes"], 4)
        self.assertEqual(paired["success_rate"], 1.)
        self.assertAlmostEqual(paired["mean_team_return"], .5)
        self.assertEqual(paired["collected_food_items"], 4)
        self.assertEqual(paired["collection_events_with_both_load"], 4)
        for position in ("0", "1"):
            self.assertEqual(paired["per_placement"][position]["success_rate"], 1.)
        for condition in ("candidate_with_noop", "adaptive_with_noop"):
            self.assertEqual(result["conditions"][condition]["success_rate"], 0.)
            self.assertEqual(result["conditions"][condition]["mean_team_return"], 0.)
        self.assertEqual(len(result["trained_pair_trace"]["steps"]), 1)
        self.assertEqual(result["trained_pair_trace"]["steps"][0]["actions"], [5, 5])
        self.assertTrue(result["all_numerical_arrays_on_gpu"])
        self.assertFalse(result["action_mask_used"])
        for case in result["conditions"].values():
            self.assertEqual(case["invalid_actions"], 0)
            self.assertEqual([r["board_id"] for r in case["episodes"]], [0, 1, 0, 1])

    def test_replay_and_controls_can_be_disabled(self):
        evaluator = build_evaluator(_PreparedEnvironment(), _LoadPolicy(),
                                    episodes_per_role=1, include_controls=False)
        first = evaluator(({}, {}), seed=13)
        second = evaluator(({}, {}), seed=13)
        self.assertEqual(list(first["conditions"]), ["trained_pair"])
        self.assertEqual(first["conditions"]["trained_pair"]["episodes"],
                         second["conditions"]["trained_pair"]["episodes"])
        self.assertEqual(first["trained_pair_trace"], second["trained_pair_trace"])

    def test_episode_count_validation(self):
        with self.assertRaises(ValueError):
            build_evaluator(_PreparedEnvironment(), _LoadPolicy(), episodes_per_role=0)


if __name__ == "__main__":
    unittest.main()
