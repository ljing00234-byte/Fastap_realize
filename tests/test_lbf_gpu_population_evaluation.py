"""GPU regression checks for side-event ownership and evaluation replay."""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from lbf_gpu import LBFConfig, LBFEnvironment
from lbf_gpu.population_evaluation import build_population_evaluator


class _PreparedEnvironment:
    def __init__(self, positions):
        self.base = LBFEnvironment(replace(LBFConfig(), num_food=1, horizon=3))
        self.config, self.horizon = self.base.config, self.base.horizon
        self.num_agents, self.action_names = 2, self.base.action_names
        self.positions = positions

    def reset(self, key):
        _, state = self.base.reset(key)
        state = state.replace(
            agents=state.agents.replace(position=jnp.asarray(self.positions, jnp.int32),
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


class _StochasticLoadPolicy:
    def policy(self, params, observations, available_actions=None):
        del params, available_actions
        return jnp.broadcast_to(jnp.asarray((0., -1e9, -1e9, -1e9, -1e9, 0.)),
                                (*observations.shape[:-1], 6))


class LBFGPUPopulationEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run population evaluation tests through the monitored GPU launcher")

    def test_successful_load_side_owned_by_role_and_not_repeated(self):
        # Food is south of physical agent 0 and north of physical agent 1:
        # their own collection sides are N and S respectively.
        env = _PreparedEnvironment(((2, 3), (4, 3)))
        evaluate = build_population_evaluator(env, _LoadPolicy(), episodes_per_role=2)
        result = evaluate(({}, {}), seed=97)
        events = result["events"]
        self.assertEqual(events["event_names"], ["collect_from_north", "collect_from_south", "collect_from_west", "collect_from_east"])
        np.testing.assert_array_equal(events["role0_per_placement_means"]["0"], [1, 0, 0, 0])
        np.testing.assert_array_equal(events["role0_per_placement_means"]["1"], [0, 1, 0, 0])
        np.testing.assert_array_equal(events["selection_vector"], [1, 1, 0, 0])
        np.testing.assert_array_equal(events["total_events_by_role_and_side"], [[2, 2, 0, 0], [2, 2, 0, 0]])
        self.assertTrue(events["eventpass_matches_quality"])
        self.assertTrue(events["all_arrays_on_gpu"])
        self.assertEqual(result["conditions"]["trained_pair"]["collected_food_items"], 4)
        # Horizon is three, but terminal absorption must not add repeated events.
        self.assertEqual(np.asarray(events["per_episode_role_event_counts"]).sum(), 8)
        for condition in ("candidate_with_noop", "adaptive_with_noop"):
            self.assertEqual(result["conditions"][condition]["collected_food_items"], 0)

    def test_east_west_counts_are_not_relabelled_as_food_ownership(self):
        env = _PreparedEnvironment(((3, 2), (3, 4)))
        result = build_population_evaluator(env, _LoadPolicy(), episodes_per_role=1)(({}, {}), seed=9)
        np.testing.assert_array_equal(result["events"]["role0_per_placement_means"]["0"], [0, 0, 1, 0])
        np.testing.assert_array_equal(result["events"]["role0_per_placement_means"]["1"], [0, 0, 0, 1])
        np.testing.assert_array_equal(result["events"]["selection_vector"], [0, 0, 1, 1])
        self.assertEqual(result["conditions"]["trained_pair"]["mean_team_return"], .5)

    def test_stochastic_pass_replays_quality_without_updating_parameters(self):
        env = _PreparedEnvironment(((2, 3), (4, 3)))
        evaluate = build_population_evaluator(env, _StochasticLoadPolicy(), episodes_per_role=4)
        first, second = evaluate(({}, {}), seed=29), evaluate(({}, {}), seed=29)
        self.assertEqual(first["conditions"]["trained_pair"]["episodes"],
                         second["conditions"]["trained_pair"]["episodes"])
        self.assertEqual(first["events"]["per_episode_role_event_counts"],
                         second["events"]["per_episode_role_event_counts"])
        self.assertTrue(first["events"]["eventpass_matches_quality"])
        collected = first["conditions"]["trained_pair"]["collected_food_items"]
        # Each successful force_coop collection gives one event to each role.
        self.assertEqual(np.asarray(first["events"]["total_events_by_role_and_side"]).sum(), 2*collected)


if __name__ == "__main__":
    unittest.main()
