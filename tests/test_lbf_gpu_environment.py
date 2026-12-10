"""GPU contract checks for the independent Jumanji LBF adapter.

Use the monitored project launcher. Prepared boards exercise game mechanics;
they are not evidence of learned cooperation or policy performance.
"""
from dataclasses import replace
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jumanji.environments.routing.lbf.env import LevelBasedForaging
from jumanji.environments.routing.lbf.generator import RandomGenerator

from lbf_gpu import LBFConfig, LBFEnvironment


class LBFGPUEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run LBF environment tests through the monitored GPU launcher")
        cls.config = LBFConfig()
        cls.env = LBFEnvironment(cls.config)
        cls.native = LevelBasedForaging(
            generator=RandomGenerator(
                grid_size=cls.config.grid_size, num_agents=cls.config.num_agents,
                num_food=cls.config.num_food, fov=cls.config.fov,
                max_agent_level=cls.config.max_agent_level, force_coop=cls.config.force_coop),
            time_limit=cls.config.horizon, normalize_reward=cls.config.normalize_reward,
            penalty=cls.config.penalty,
        )

    def assert_tree_equal(self, actual, expected):
        actual_leaves, actual_structure = jax.tree.flatten(actual)
        expected_leaves, expected_structure = jax.tree.flatten(expected)
        self.assertEqual(actual_structure, expected_structure)
        for left, right in zip(actual_leaves, expected_leaves, strict=True):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    def prepared(self, *, env=None, positions=((3, 2), (3, 4)), levels=(1, 1),
                 foods=((3, 3), (1, 1), (5, 5)), food_levels=(2, 2, 2),
                 eaten=(False, False, False), step_count=0):
        env = env or self.env
        _, state = env.reset(jax.random.PRNGKey(71))
        return state.replace(
            agents=state.agents.replace(
                position=jnp.asarray(positions, dtype=jnp.int32),
                level=jnp.asarray(levels, dtype=jnp.int32),
                loading=jnp.zeros((2,), dtype=jnp.bool_)),
            food_items=state.food_items.replace(
                position=jnp.asarray(foods, dtype=jnp.int32),
                level=jnp.asarray(food_levels, dtype=jnp.int32),
                eaten=jnp.asarray(eaten, dtype=jnp.bool_)),
            step_count=jnp.int32(step_count),
        )

    def transition(self, state, actions=(0, 0), *, env=None):
        return (env or self.env).step(
            jax.random.PRNGKey(83), state, jnp.asarray(actions, dtype=jnp.int32))

    def test_reset_reproducibility_and_observation_contract(self):
        observation, state = self.env.reset(jax.random.PRNGKey(7))
        other_observation, other_state = self.env.reset(jax.random.PRNGKey(7))
        self.assert_tree_equal((observation, state), (other_observation, other_state))
        self.assertEqual(observation.agents_view.shape, (2, 15))
        self.assertEqual(observation.agents_view.dtype, jnp.float32)
        self.assertEqual(observation.action_mask.shape, (2, 6))
        self.assertEqual(observation.action_mask.dtype, jnp.bool_)
        self.assertEqual(observation.step_count.shape, ())
        self.assertEqual(observation.step_count.dtype, jnp.int32)
        self.assertEqual(int(state.step_count), 0)
        self.assertEqual(self.env.global_state(state).shape, (21,))
        self.assertEqual(self.env.global_state(state).dtype, jnp.float32)
        self.assert_tree_equal(self.env.observe(state), observation)
        np.testing.assert_array_equal(self.env.action_mask(state), observation.action_mask)
        self.assertTrue(np.asarray(observation.action_mask)[:, 0].all())
        np.testing.assert_array_equal(
            state.food_items.level, np.full((3,), int(state.agents.level.sum())))
        self.assertEqual(len({tuple(p) for p in np.asarray(state.agents.position)}), 2)
        self.assertFalse(any(np.array_equal(a, f) for a in np.asarray(state.agents.position)
                             for f in np.asarray(state.food_items.position)))

    def test_native_reset_and_transition_parity(self):
        native_reset = jax.jit(self.native.reset)
        native_step = jax.jit(self.native.step)
        actions_sequence = ((0, 0), (1, 4), (3, 2), (5, 5), (4, 1), (0, 5))
        for seed in (3, 29):
            with self.subTest(seed=seed):
                obs, state = self.env.reset(jax.random.PRNGKey(seed))
                native_state, timestep = native_reset(jax.random.PRNGKey(seed))
                self.assert_tree_equal(state, native_state)
                np.testing.assert_array_equal(obs.agents_view, timestep.observation.agents_view)
                for index, actions in enumerate(actions_sequence):
                    action = jnp.asarray(actions, dtype=jnp.int32)
                    result = self.env.step(jax.random.PRNGKey(index), state, action)
                    native_state, timestep = native_step(native_state, action)
                    self.assert_tree_equal(result.state, native_state)
                    np.testing.assert_array_equal(result.observation.agents_view,
                                                  timestep.observation.agents_view)
                    np.testing.assert_array_equal(result.observation.action_mask,
                                                  timestep.observation.action_mask)
                    np.testing.assert_array_equal(result.agent_rewards, timestep.reward)
                    self.assertAlmostEqual(float(result.team_reward),
                                           float(np.asarray(timestep.reward).mean()), places=7)
                    self.assertEqual(bool(result.done), bool(timestep.last()))
                    state = result.state
                    if bool(result.done):
                        break

    def test_joint_load_preserves_native_rewards_and_explicit_team_reduction(self):
        before = self.prepared()
        result = self.transition(before, (5, 5))
        np.testing.assert_array_equal(result.state.food_items.eaten, (True, False, False))
        # One of three equal-level foods: native total credit is 1/3, not 2/3.
        np.testing.assert_allclose(result.agent_rewards, (1 / 6, 1 / 6), rtol=1e-6)
        self.assertAlmostEqual(float(result.team_reward), 1 / 6, places=7)
        self.assertFalse(bool(result.done))
        sum_env = LBFEnvironment(replace(self.config, team_reward_reduction="sum"))
        summed = self.transition(before, (5, 5), env=sum_env)
        self.assert_tree_equal(summed.state, result.state)
        np.testing.assert_array_equal(summed.agent_rewards, result.agent_rewards)
        self.assertAlmostEqual(float(summed.team_reward), 1 / 3, places=7)
        # Collecting the same already-eaten food must not add any further credit.
        repeat = self.transition(result.state, (5, 5))
        np.testing.assert_array_equal(repeat.agent_rewards, (0., 0.))
        self.assertEqual(float(repeat.team_reward), 0.)

    def test_native_reward_split_retains_unequal_agent_levels(self):
        result = self.transition(self.prepared(levels=(1, 2), food_levels=(3, 3, 3)), (5, 5))
        np.testing.assert_allclose(result.agent_rewards, (1 / 9, 2 / 9), rtol=1e-6)
        self.assertAlmostEqual(float(result.team_reward), 1 / 6, places=7)
        self.assertNotEqual(float(result.agent_rewards[0]), float(result.agent_rewards[1]))

    def test_load_mask_allows_cooperation_but_insufficient_loading_does_not_collect(self):
        before = self.prepared()
        self.assertTrue(np.asarray(self.env.action_mask(before))[:, 5].all())
        for actions in ((5, 0), (0, 5)):
            with self.subTest(actions=actions):
                result = self.transition(before, actions)
                np.testing.assert_array_equal(result.state.food_items.eaten, (False, False, False))
                np.testing.assert_array_equal(result.agent_rewards, (0., 0.))
                self.assertEqual(float(result.team_reward), 0.)
        diagonal = self.prepared(positions=((2, 2), (3, 4)))
        result = self.transition(diagonal, (5, 5))
        self.assertFalse(bool(result.state.food_items.eaten[0]))

    def test_movement_collisions_boundaries_and_occupied_food_cells(self):
        no_central_food = ((1, 1), (1, 5), (5, 1))
        before = self.prepared(foods=no_central_food)
        collision = self.transition(before, (4, 3))
        np.testing.assert_array_equal(collision.state.agents.position, before.agents.position)
        border = self.prepared(positions=((0, 0), (6, 6)), foods=no_central_food)
        result = self.transition(border, (1, 2))
        np.testing.assert_array_equal(result.state.agents.position, border.agents.position)
        blocked = self.prepared(positions=((3, 2), (6, 6)))
        result = self.transition(blocked, (4, 0))
        np.testing.assert_array_equal(result.state.agents.position, blocked.agents.position)
        self.assertFalse(bool(self.env.action_mask(blocked)[0, 4]))

    def test_success_is_terminal_without_implicit_reset_and_then_absorbing(self):
        result = self.transition(self.prepared(eaten=(False, True, True)), (5, 5))
        self.assertTrue(bool(result.terminated))
        self.assertFalse(bool(result.truncated))
        self.assertTrue(bool(result.done))
        self.assertEqual(int(result.state.step_count), 1)
        self.assertTrue(np.asarray(result.state.food_items.eaten).all())
        np.testing.assert_array_equal(result.observation.agents_view[:, :9],
                                      np.tile((-1, -1, 0), (2, 3)))
        again = self.transition(result.state, (5, 5))
        self.assert_tree_equal(again.state, result.state)
        np.testing.assert_array_equal(again.agent_rewards, (0., 0.))
        self.assertEqual(float(again.team_reward), 0.)
        self.assertTrue(bool(again.terminated))
        self.assertTrue(bool(again.info["stepped_after_done"]))

    def test_time_limit_is_truncation_and_then_absorbing(self):
        result = self.transition(self.prepared(step_count=99))
        self.assertFalse(bool(result.terminated))
        self.assertTrue(bool(result.truncated))
        self.assertTrue(bool(result.done))
        self.assertEqual(int(result.state.step_count), 100)
        again = self.transition(result.state, (1, 1))
        self.assert_tree_equal(again.state, result.state)
        np.testing.assert_array_equal(again.agent_rewards, (0., 0.))
        self.assertTrue(bool(again.truncated))
        self.assertTrue(bool(again.info["stepped_after_done"]))

    def test_success_at_time_limit_takes_precedence_over_truncation(self):
        before = self.prepared(eaten=(False, True, True), step_count=99)
        result = self.transition(before, (5, 5))
        self.assertEqual(int(result.state.step_count), 100)
        self.assertTrue(bool(result.terminated))
        self.assertFalse(bool(result.truncated))
        self.assertAlmostEqual(float(result.team_reward), 1 / 6, places=7)

    def test_explicit_auto_reset_retains_final_observation_state_and_reward(self):
        before = self.prepared(eaten=(False, True, True))
        actions = jnp.asarray((5, 5), dtype=jnp.int32)
        terminal = self.env.step(jax.random.PRNGKey(1), before, actions)
        reset = self.env.step_and_reset(jax.random.PRNGKey(2), before, actions)
        self.assertTrue(bool(reset.terminated))
        self.assertFalse(bool(reset.truncated))
        self.assert_tree_equal(reset.info["final_observation"], terminal.observation)
        self.assert_tree_equal(reset.info["final_state"], terminal.state)
        np.testing.assert_array_equal(reset.agent_rewards, terminal.agent_rewards)
        self.assertEqual(float(reset.team_reward), float(terminal.team_reward))
        self.assertEqual(int(reset.state.step_count), 0)
        self.assertFalse(np.asarray(reset.state.food_items.eaten).any())
        self.assert_tree_equal(reset.observation, self.env.observe(reset.state))
        self.assertTrue((np.asarray(reset.observation.agents_view)[:, (2, 5, 8)] > 0).all())

    def test_explicit_auto_reset_keeps_nonterminal_transition(self):
        before = self.prepared()
        actions = jnp.asarray((0, 0), dtype=jnp.int32)
        plain = self.env.step(jax.random.PRNGKey(11), before, actions)
        wrapped = self.env.step_and_reset(jax.random.PRNGKey(12), before, actions)
        self.assertFalse(bool(wrapped.done))
        self.assert_tree_equal(wrapped.state, plain.state)
        self.assert_tree_equal(wrapped.observation, plain.observation)
        self.assert_tree_equal(wrapped.info["final_state"], plain.state)
        self.assert_tree_equal(wrapped.info["final_observation"], plain.observation)

    def test_partial_observations_hide_distant_food_and_partner(self):
        partial = LBFEnvironment(replace(self.config, fov=1))
        state = self.prepared(env=partial, positions=((0, 0), (6, 6)))
        observation = partial.observe(state)
        np.testing.assert_array_equal(observation.agents_view[:, :3],
                                      np.tile((-1, -1, 0), (2, 1)))
        np.testing.assert_array_equal(observation.agents_view[:, -3:],
                                      np.tile((-1, -1, 0), (2, 1)))
        self.assertEqual(int(observation.agents_view[0, 5]), 2)
        self.assertEqual(int(observation.agents_view[1, 8]), 2)
        self.assertEqual(partial.global_state(state).shape, (21,))
        # Local visibility changes neither the native board nor centralized state.
        np.testing.assert_array_equal(partial.global_state(state), self.env.global_state(state))

    def test_action_contract_reports_out_of_range_and_rejects_bad_shapes_or_types(self):
        before = self.prepared()
        invalid = self.transition(before, (-1, 6))
        noop = self.transition(before)
        np.testing.assert_array_equal(invalid.info["invalid_actions"], (True, True))
        self.assert_tree_equal(invalid.state, noop.state)
        np.testing.assert_array_equal(invalid.agent_rewards, (0., 0.))
        for actions in (jnp.zeros((2, 1), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32)):
            with self.assertRaises((ValueError, TypeError)):
                self.env.step(jax.random.PRNGKey(1), before, actions)
        with self.assertRaises((ValueError, TypeError)):
            self.env.step(jax.random.PRNGKey(1), before, jnp.zeros((2,), dtype=jnp.float32))

    def test_jit_vmap_batch_is_reproducible_and_resides_on_gpu(self):
        keys = jax.random.split(jax.random.PRNGKey(91), 8)
        reset_batch = jax.jit(jax.vmap(self.env.reset))
        observations, states = reset_batch(keys)
        actions = jnp.zeros((8, 2), dtype=jnp.int32)
        step_batch = jax.jit(jax.vmap(self.env.step))
        result = step_batch(keys, states, actions)
        replay = step_batch(keys, states, actions)
        centralized = jax.jit(jax.vmap(self.env.global_state))(result.state)
        jax.block_until_ready((observations, states, result, centralized))
        self.assert_tree_equal(result, replay)
        self.assertEqual(observations.agents_view.shape, (8, 2, 15))
        self.assertEqual(result.agent_rewards.shape, (8, 2))
        self.assertEqual(result.team_reward.shape, (8,))
        self.assertEqual(result.done.shape, (8,))
        self.assertEqual(centralized.shape, (8, 21))
        np.testing.assert_array_equal(result.state.step_count, np.ones((8,), dtype=np.int32))
        leaves = jax.tree.leaves((observations, states, result, centralized))
        self.assertTrue(leaves)
        self.assertTrue(all(isinstance(leaf, jax.Array) and
                            all(device.platform == "gpu" for device in leaf.devices())
                            for leaf in leaves))
        self.assertTrue(all(np.isfinite(np.asarray(leaf)).all() for leaf in leaves))


if __name__ == "__main__":
    unittest.main()
