"""Collection ownership and utility isolation checks under the GPU monitor."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.rewards import compute_rewards as legacy_compute_rewards
from hsp_gpu.training import PPOConfig
from lbf_gpu import LBFConfig, LBFEnvironment
from lbf_gpu.agents import AgentConfig, LBFAgent
from lbf_gpu.inputs import role_order
from lbf_gpu.population_rewards import SideRewardConfig, collection_side_features, compute_rewards
from lbf_gpu.population_training import HSPPopulationEnvironmentAdapter, LBFPopulationTrainer


class LBFPopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run population checks through the monitored GPU launcher")
        cls.env = LBFEnvironment(LBFConfig())

    def prepared(self, positions=((2, 3), (4, 3)), eaten=(False, False, False)):
        _, state = self.env.reset(jax.random.PRNGKey(37))
        return state.replace(
            agents=state.agents.replace(position=jnp.asarray(positions, jnp.int32),
                                        level=jnp.asarray([1, 1], jnp.int32),
                                        loading=jnp.zeros((2,), jnp.bool_)),
            food_items=state.food_items.replace(position=jnp.asarray([[3, 3], [1, 1], [5, 5]], jnp.int32),
                                               level=jnp.asarray([2, 2, 2], jnp.int32),
                                               eaten=jnp.asarray(eaten, jnp.bool_)),
            step_count=jnp.int32(0))

    def test_cardinal_collection_events_have_correct_physical_ownership(self):
        for positions, expected in (
            (((2, 3), (4, 3)), [[1, 0, 0, 0], [0, 1, 0, 0]]),
            (((3, 2), (3, 4)), [[0, 0, 1, 0], [0, 0, 0, 1]]),
        ):
            before = self.prepared(positions)
            actions = jnp.array([5, 5], jnp.int32)
            result = self.env.step(jax.random.PRNGKey(38), before, actions)
            features = collection_side_features(before, result.state, actions)
            np.testing.assert_array_equal(features, expected)
            np.testing.assert_array_equal(collection_side_features(result.state, result.state, actions),
                                          np.zeros((2, 4)))
            self.assertEqual(features.dtype, jnp.float32)

    def test_no_event_without_successful_joint_collection_or_own_load(self):
        before = self.prepared()
        actions = jnp.array([5, 0], jnp.int32)
        result = self.env.step(jax.random.PRNGKey(39), before, actions)
        np.testing.assert_array_equal(collection_side_features(before, result.state, actions), np.zeros((2, 4)))
        # The event extractor independently requires the credited agent's LOAD,
        # even if an external transition reports a newly eaten adjacent food.
        reported = before.replace(food_items=before.food_items.replace(eaten=jnp.array([True, False, False])))
        features = collection_side_features(before, reported, actions)
        np.testing.assert_array_equal(features, [[1, 0, 0, 0], [0, 0, 0, 0]])
        distant = reported.replace(agents=reported.agents.replace(position=jnp.array([[0, 6], [6, 0]])))
        np.testing.assert_array_equal(collection_side_features(before, distant, jnp.array([5, 5])), np.zeros((2, 4)))

    def test_auto_reset_preserves_old_collection_and_role_mapping(self):
        before = self.prepared(eaten=(False, True, True))
        adapter = HSPPopulationEnvironmentAdapter(self.env)
        _, following, task, done, info = adapter.step(jax.random.PRNGKey(40), before, jnp.array([5, 5]))
        self.assertTrue(bool(done))
        self.assertEqual(int(following.step_count), 0)
        np.testing.assert_array_equal(info["features"], [[1, 0, 0, 0], [0, 1, 0, 0]])
        logical = role_order(info["features"][None, ...], jnp.array([True]))[0]
        reward, parts = compute_rewards(logical, task, SideRewardConfig("south", .1).weights(),
                                        jnp.zeros((2,)))
        np.testing.assert_allclose(parts["hidden_events"], [.1, 0], rtol=1e-6)
        np.testing.assert_allclose(reward, [float(task) + .1, float(task)], rtol=1e-6)
        np.testing.assert_array_equal(info["dense_reward"], [0, 0])

    def test_batched_utility_matches_original_hsp_linear_formula(self):
        features = jnp.asarray([[[1, 0, 0, 0], [0, 0, 0, 1]],
                                [[0, 0, 1, 0], [0, 1, 0, 0]]], jnp.float32)
        task = jnp.array([.2, .3])
        weights = SideRewardConfig("west", .2).weights()
        dense = jnp.array([[.02, .03], [.04, .05]])
        actual, parts = compute_rewards(features, task, weights, dense, .5)
        legacy_weights = jnp.pad(weights[:, :-1], ((0, 0), (0, 9)))
        legacy_weights = jnp.concatenate((legacy_weights, weights[:, -1:]), axis=-1)
        expected, reference = legacy_compute_rewards(jnp.pad(features, ((0, 0), (0, 0), (0, 9))),
                                                     task, legacy_weights, dense, .5)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        for name in parts:
            np.testing.assert_allclose(parts[name], reference[name], rtol=1e-6, atol=1e-7)
        with self.assertRaisesRegex(ValueError, "batch dimensions"):
            compute_rewards(features, task[:, None], weights, dense)
        with self.assertRaisesRegex(ValueError, "extra event batch"):
            compute_rewards(features, task, jnp.broadcast_to(weights, (2, 2, 2, 5)), dense)

    def test_dynamic_utilities_do_not_mutate_initializer_or_share_candidate_state(self):
        agent = LBFAgent(AgentConfig(hidden_sizes=(8, 8)))
        trainer = LBFPopulationTrainer(agent, self.env, PPOConfig(num_envs=2, rollout_length=4))
        key = jax.random.PRNGKey(41)
        north = trainer.initialize(key, SideRewardConfig("north", .05).weights())
        east = trainer.initialize(key, SideRewardConfig("east", .2).weights())
        other = trainer.initialize(jax.random.PRNGKey(42), SideRewardConfig("east", .2).weights())
        for left, right in zip(jax.tree.leaves(north.train_states), jax.tree.leaves(east.train_states), strict=True):
            np.testing.assert_array_equal(left, right)
        self.assertFalse(np.array_equal(north.weights, east.weights))
        np.testing.assert_array_equal(trainer.weights, SideRewardConfig().weights())
        self.assertTrue(any(not np.array_equal(left, right) for left, right in zip(
            jax.tree.leaves(east.train_states[0].actor_params),
            jax.tree.leaves(other.train_states[0].actor_params), strict=True)))
        self.assertEqual(int(north.update_count), 0)
        self.assertEqual(int(east.environment_steps), 0)
        with self.assertRaisesRegex(ValueError, "shape"):
            trainer.initialize(key, jnp.zeros((2, 2)))

    def test_configuration_rejects_invalid_side_and_nonfinite_weights(self):
        for settings in ({"preferred_side": "up"}, {"hidden_weight": float("nan")},
                         {"adaptive_task_weight": True}, {"biased_task_weight": float("inf")}):
            with self.assertRaises(ValueError):
                SideRewardConfig(**settings)
        for side, index in (("north", 0), ("south", 1), ("west", 2), ("east", 3)):
            weights = np.asarray(SideRewardConfig(side, .1).weights())
            self.assertAlmostEqual(float(weights[0, index]), .1, places=6)
            np.testing.assert_array_equal(weights[1], [0, 0, 0, 0, 1])
            self.assertEqual(float(weights[0, -1]), 1.)


if __name__ == "__main__":
    unittest.main()
