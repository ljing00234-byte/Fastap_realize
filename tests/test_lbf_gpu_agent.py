"""MLP and role-input contract tests; run in the monitored GPU worker."""
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from lbf_gpu.agents import AgentConfig, LBFAgent, categorical_entropy
from lbf_gpu.inputs import policy_inputs, role_order


class LBFGPUAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run agent tests through the monitored GPU launcher")
        cls.agent = LBFAgent(AgentConfig(hidden_sizes=(16, 16)))
        cls.params = cls.agent.init(jax.random.PRNGKey(71))

    def test_masked_actions_and_noop_fallback(self):
        obs = jnp.ones((128, 15), jnp.float32)
        critic = jnp.ones((128, 30), jnp.float32)
        mask = jnp.zeros((128, 6), jnp.bool_).at[:64, 5].set(True)
        output = jax.jit(self.agent.act)(self.params, obs, critic, jax.random.PRNGKey(13),
                                          available_actions=mask)
        np.testing.assert_array_equal(output.action[:64], np.full(64, 5))
        np.testing.assert_array_equal(output.action[64:], np.zeros(64))
        np.testing.assert_allclose(output.log_prob, 0, atol=1e-7)
        np.testing.assert_allclose(output.entropy, 0, atol=1e-7)
        self.assertTrue(np.isfinite(np.asarray(output.value)).all())
        self.assertTrue(all(device.platform == "gpu" for item in output for device in item.devices()))

    def test_rollout_log_prob_matches_ppo_replay(self):
        obs = jax.random.normal(jax.random.PRNGKey(14), (32, 15))
        critic = jax.random.normal(jax.random.PRNGKey(15), (32, 30))
        mask = jnp.ones((32, 6), jnp.bool_).at[:, 2].set(False)
        output = self.agent.act(self.params, obs, critic, jax.random.PRNGKey(16), available_actions=mask)
        replay = jax.jit(self.agent.evaluate_actions)(self.params, obs[:7], critic[:7], output.action[:7],
                                                      available_actions=mask[:7])
        np.testing.assert_allclose(replay.log_prob, output.log_prob[:7], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(replay.entropy, output.entropy[:7], rtol=1e-6, atol=1e-6)
        self.assertFalse(np.any(np.asarray(output.action) == 2))

    def test_masked_policy_gradient_is_finite_and_critic_independent(self):
        obs = jnp.ones((3, 15), jnp.float32)
        critic = jnp.ones((3, 30), jnp.float32)
        mask = jnp.asarray([[True, False, False, False, False, True], [False] * 6,
                            [False, False, False, False, False, True]])

        def actor_loss(params):
            result = self.agent.evaluate_actions(params, obs, critic, jnp.asarray([5, 0, 5]), mask)
            return -jnp.mean(result.log_prob + .01 * result.entropy)

        grad = jax.jit(jax.grad(actor_loss))(self.params)
        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(grad)))
        self.assertTrue(any(np.any(np.asarray(x) != 0) for x in jax.tree.leaves(grad["actor"])))
        self.assertTrue(all(np.all(np.asarray(x) == 0) for x in jax.tree.leaves(grad["critic"])))
        critic_grad = jax.grad(lambda p: self.agent.value(p, critic).sum())(self.params)
        self.assertTrue(all(np.all(np.asarray(x) == 0) for x in jax.tree.leaves(critic_grad["actor"])))

    def test_entropy_with_infinite_mask_has_finite_gradient(self):
        def entropy(x):
            return categorical_entropy(jnp.where(jnp.asarray([True, False, True]), x, -jnp.inf))
        value, gradient = jax.value_and_grad(entropy)(jnp.asarray([0., 1., 2.]))
        self.assertTrue(np.isfinite(np.asarray(value)))
        self.assertTrue(np.isfinite(np.asarray(gradient)).all())
        self.assertEqual(float(gradient[1]), 0.)

    def test_role_swap_is_reversible_and_critic_is_own_first(self):
        views = jnp.arange(60, dtype=jnp.float32).reshape(2, 2, 15)
        masks = jnp.arange(24).reshape(2, 2, 6) % 2 == 0
        flips = jnp.asarray([False, True])
        np.testing.assert_array_equal(role_order(role_order(views, flips), flips), views)
        observation = SimpleNamespace(agents_view=views, action_mask=masks,
                                      step_count=jnp.asarray([0, 50]))
        actors, critics, reordered_masks = policy_inputs(observation, flips)
        np.testing.assert_array_equal(actors[0], views[0])
        np.testing.assert_array_equal(actors[1], views[1, ::-1])
        np.testing.assert_array_equal(critics[..., :15], actors)
        np.testing.assert_array_equal(critics[..., 15:30], actors[:, ::-1])
        self.assertEqual(critics.shape, (2, 2, 30))
        np.testing.assert_array_equal(reordered_masks, role_order(masks, flips))

    def test_config_roundtrip_and_shape_validation(self):
        self.assertEqual(AgentConfig().hidden_sizes, (64, 64))
        self.assertTrue(AgentConfig().feature_normalization)
        config = AgentConfig(hidden_sizes=(32, 64), input_scale=5.)
        self.assertEqual(AgentConfig.from_dict(config.to_dict()), config)
        with self.assertRaises(ValueError):
            AgentConfig(hidden_sizes=(True, 16))
        with self.assertRaises(ValueError):
            AgentConfig(input_scale=float("nan"))
        with self.assertRaises(ValueError):
            self.agent.policy(self.params, jnp.zeros((2, 14)))
        with self.assertRaises(ValueError):
            role_order(jnp.zeros((2, 3, 4)), jnp.zeros(2, jnp.bool_))


if __name__ == "__main__":
    unittest.main()
