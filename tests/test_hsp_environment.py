"""GPU-only HSP event and reward contract tests; no CPU game engine is run."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jaxmarl.environments.overcooked.common import DIR_TO_VEC, OBJECT_TO_INDEX, make_overcooked_map

from hsp_gpu.environment import HSPEnvironment
from hsp_gpu.rewards import compute_rewards, sample_hidden_weights, shaping_coefficient


class HSPEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run HSP environment tests through the monitored GPU launcher")
        cls.env = HSPEnvironment()

    def state(self, positions=((3, 3), (3, 1)), directions=(0, 0), inventory=(1, 1),
              pots=(23, 23), onions=(), plates=(), soups=(), time=0):
        _, state = self.env.reset(jax.random.PRNGKey(19))
        positions = jnp.asarray(positions, dtype=jnp.uint32)
        directions = jnp.asarray(directions, dtype=jnp.int32)
        to_xy = lambda indices: jnp.stack((indices % self.env.base.width,
                                          indices // self.env.base.width), axis=-1)
        points = lambda values: jnp.asarray(values, dtype=jnp.int32).reshape((-1, 2))
        maze = make_overcooked_map(
            state.wall_map, state.goal_pos, positions, directions,
            to_xy(self.env.layout["plate_pile_idx"]), to_xy(self.env.layout["onion_pile_idx"]),
            state.pot_pos, jnp.asarray(pots), points(onions), points(plates), points(soups),
            pad_obs=True, num_agents=2, agent_view_size=self.env.base.agent_view_size)
        return state.replace(agent_pos=positions, agent_dir_idx=directions,
                             agent_dir=DIR_TO_VEC[directions], maze_map=maze,
                             agent_inv=jnp.asarray(inventory, dtype=jnp.int32), time=jnp.int32(time),
                             terminal=jnp.bool_(False))

    def step(self, state, actions=(5, 4)):
        return self.env.step(jax.random.PRNGKey(31), state, jnp.asarray(actions, dtype=jnp.int32))

    def test_reset_is_fixed_north_and_gpu(self):
        obs, state = self.env.reset(jax.random.PRNGKey(7))
        other_obs, other = self.env.reset(jax.random.PRNGKey(91))
        np.testing.assert_array_equal(state.agent_pos, [[3, 3], [3, 1]])
        np.testing.assert_array_equal(state.agent_dir_idx, [0, 0])
        np.testing.assert_array_equal(state.agent_inv, [1, 1])
        np.testing.assert_array_equal(obs, other_obs)
        np.testing.assert_array_equal(other.agent_dir_idx, [0, 0])
        self.assertEqual(obs.shape, (2, *self.env.obs_shape))
        self.assertTrue(all(device.platform == "gpu" for leaf in jax.tree.leaves((obs, state))
                            if isinstance(leaf, jax.Array) for device in leaf.devices()))

    def test_same_counter_drop_then_pickup_uses_intermediate_state(self):
        state = self.state(positions=((3, 1), (3, 3)), directions=(1, 0), inventory=(3, 1))
        _, after, base, done, info = self.step(state, (5, 5))
        expected = np.zeros((2, 13)); expected[0, 0] = 1; expected[1, 3] = 1
        np.testing.assert_array_equal(info["features"], expected)
        np.testing.assert_array_equal(after.agent_inv, [1, 3])
        self.assertEqual(float(base), 0.); self.assertFalse(bool(done))

    def test_reverse_handoff_does_not_invent_early_pickup(self):
        state = self.state(positions=((3, 1), (3, 3)), directions=(1, 0), inventory=(1, 3))
        _, after, _, _, info = self.step(state, (5, 5))
        expected = np.zeros((2, 13)); expected[1, 0] = 1
        np.testing.assert_array_equal(info["features"], expected)
        np.testing.assert_array_equal(after.agent_inv, [1, 1])

    def test_useful_plate_ignores_wall_colors_but_respects_actual_plates(self):
        common = dict(positions=((1, 2), (6, 3)), directions=(3, 0), pots=(22, 23))
        _, _, _, _, useful = self.step(self.state(**common))
        self.assertEqual(float(useful["features"][0, 6]), 1.)
        self.assertEqual(float(useful["features"][0, 8]), 1.)
        self.assertEqual(float(useful["dense_reward"][0]), 3.)
        _, _, _, _, counter_plate = self.step(self.state(**common, plates=((3, 2),)))
        self.assertEqual(float(counter_plate["features"][0, 6]), 1.)
        self.assertEqual(float(counter_plate["features"][0, 8]), 0.)
        _, _, _, _, held_plate = self.step(self.state(**common, inventory=(1, 5)))
        self.assertEqual(float(held_plate["features"][0, 8]), 0.)

    def test_previous_player_counter_drop_changes_useful_plate_condition(self):
        state = self.state(positions=((3, 1), (1, 2)), directions=(1, 3), inventory=(5, 1), pots=(22, 23))
        _, _, _, _, info = self.step(state, (5, 5))
        self.assertEqual(float(info["features"][0, 1]), 1.)
        self.assertEqual(float(info["features"][1, 6]), 1.)
        self.assertEqual(float(info["features"][1, 8]), 0.)

    def test_useful_plate_pot_count_is_from_start_of_interaction(self):
        state = self.state(positions=((3, 1), (1, 2)), directions=(0, 3), inventory=(3, 1))
        _, _, _, _, info = self.step(state, (5, 5))
        self.assertEqual(float(info["features"][0, 10]), 1.)
        self.assertEqual(float(info["features"][1, 6]), 1.)
        self.assertEqual(float(info["features"][1, 8]), 0.)
        np.testing.assert_array_equal(info["dense_reward"], [3., 0.])

    def test_ready_soup_pickup_has_own_event_and_five_shaping(self):
        state = self.state(positions=((3, 1), (6, 3)), directions=(0, 0), inventory=(5, 1), pots=(0, 23))
        _, after, base, _, info = self.step(state)
        self.assertEqual(float(info["features"][0, 9]), 1.)
        self.assertEqual(float(info["features"][0, 7]), 0.)
        self.assertEqual(float(info["dense_reward"][0]), 5.)
        self.assertEqual(int(after.agent_inv[0]), OBJECT_TO_INDEX["dish"])
        self.assertEqual(float(base), 0.)

    def test_terminal_delivery_is_recorded_before_auto_reset(self):
        state = self.state(positions=((6, 2), (3, 3)), directions=(2, 0), inventory=(9, 1), time=399)
        obs, after, base, done, info = self.step(state)
        self.assertTrue(bool(done)); self.assertEqual(float(base), 20.)
        self.assertEqual(float(info["features"][0, 11]), 1.)
        self.assertEqual(float(info["features"][1, 12]), 1.)
        self.assertEqual(int(after.time), 0)
        np.testing.assert_array_equal(after.agent_pos, [[3, 3], [3, 1]])
        np.testing.assert_array_equal(after.agent_inv, [1, 1])
        np.testing.assert_array_equal(after.agent_dir_idx, [0, 0])
        self.assertTrue(np.isfinite(np.asarray(obs)).all())


class HSPRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run HSP reward tests through the monitored GPU launcher")

    def test_author_hidden_weight_support_and_cooperative_role(self):
        samples = jax.jit(jax.vmap(sample_hidden_weights))(jax.random.split(jax.random.PRNGKey(13), 128))
        samples = np.asarray(samples)
        self.assertEqual(samples.shape, (128, 2, 14))
        support = {4: (-10, 0, 10), 6: (0, 10), 9: (-10, 0, 10),
                   10: (-10, 0, 10), 11: (-10, 0), 13: (0, 1)}
        for column in range(14):
            self.assertTrue(np.isin(samples[:, 0, column], support.get(column, (0,))).all())
        cooperative = np.zeros((128, 14)); cooperative[:, -1] = 1
        np.testing.assert_array_equal(samples[:, 1], cooperative)

    def test_reward_channels_are_separate_and_sum_to_training_reward(self):
        features = jnp.zeros((3, 2, 13)).at[:, 0, 4].set(1).at[:, 0, 10].set(1)
        weights = jnp.zeros((2, 14)).at[0, 4].set(-10).at[0, 13].set(1).at[1, 13].set(1)
        task = jnp.asarray([0., 20., 40.])
        dense = jnp.asarray([[3., 0.]] * 3)
        rewards, parts = jax.jit(compute_rewards)(features, task, weights, dense, .5)
        np.testing.assert_allclose(rewards[:, 0], np.asarray(task) - 8.5)
        np.testing.assert_allclose(rewards[:, 1], task)
        np.testing.assert_allclose(rewards, parts["hidden_events"] + parts["task"] + parts["dense"])
        np.testing.assert_array_equal(task, [0, 20, 40])

    def test_zero_shaping_horizon_keeps_official_constant(self):
        self.assertEqual(float(shaping_coefficient(1., jnp.float32(10_000_000), 0)), 1.)
        self.assertEqual(float(shaping_coefficient(1., jnp.float32(50), 100)), .5)
        self.assertEqual(float(shaping_coefficient(1., jnp.float32(200), 100)), 0.)


if __name__ == "__main__":
    unittest.main()
