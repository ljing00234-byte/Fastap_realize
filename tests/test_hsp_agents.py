"""Agent contracts, executed only inside the monitored GPU test launcher."""
import json
import unittest

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.agents import AgentConfig, HSPAgent


class HSPAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run HSP agent tests through the project's monitored GPU 2 launcher")
        cls.config = AgentConfig(hidden_size=8, conv_features=(4, 8, 4))
        cls.agent = HSPAgent(cls.config, (5, 8, 26))
        cls.params = cls.agent.init(jax.random.PRNGKey(71))
        cls.obs = jax.random.bernoulli(jax.random.PRNGKey(72), shape=(3, 5, 8, 26)).astype(jnp.float32)
        cls.critic_obs = jnp.concatenate([cls.obs, 1 - cls.obs], axis=-1)

    def test_actor_has_no_critic_input_or_parameter_dependence(self):
        key = jax.random.PRNGKey(73)
        first = self.agent.act(self.params, self.obs, self.critic_obs, key)
        other = self.agent.act(self.params, self.obs, jnp.zeros_like(self.critic_obs), key)
        np.testing.assert_array_equal(first.action, other.action)
        np.testing.assert_array_equal(first.log_prob, other.log_prob)
        changed = {"actor": self.params["actor"],
                   "critic": jax.tree.map(lambda x: x + 0.2, self.params["critic"])}
        np.testing.assert_array_equal(self.agent.policy(self.params, self.obs), self.agent.policy(changed, self.obs))

    def test_critic_loss_has_exactly_zero_actor_gradients(self):
        gradients = jax.grad(lambda p: jnp.square(self.agent.value(p, self.critic_obs)).sum())(self.params)
        for leaf in jax.tree.leaves(gradients["actor"]):
            np.testing.assert_array_equal(leaf, np.zeros(leaf.shape, dtype=leaf.dtype))
        self.assertGreater(sum(float(jnp.square(x).sum()) for x in jax.tree.leaves(gradients["critic"])), 0.0)

    def test_sample_recomputation_and_leading_dimensions(self):
        sample = jax.jit(self.agent.act)(self.params, self.obs, self.critic_obs, jax.random.PRNGKey(74))
        replay = jax.jit(self.agent.evaluate_actions)(self.params, self.obs, self.critic_obs, sample.action)
        np.testing.assert_allclose(sample.log_prob, replay.log_prob, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(sample.entropy, replay.entropy, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(sample.value, replay.value, rtol=1e-6, atol=1e-6)
        logits = self.agent.policy(self.params, jnp.stack([self.obs, self.obs]))
        self.assertEqual(logits.shape, (2, 3, 6))
        np.testing.assert_allclose(logits[0], self.agent.policy(self.params, self.obs), rtol=1e-6, atol=1e-6)
        self.assertEqual(self.agent.policy(self.params, self.obs[0]).shape, (6,))

    def test_invalid_action_masks_have_explicit_stay_fallback(self):
        mask = jnp.zeros((3, 6), dtype=jnp.bool_).at[0, 2].set(True)
        output = jax.jit(self.agent.act)(self.params, self.obs, self.critic_obs, jax.random.PRNGKey(75), False, mask)
        np.testing.assert_array_equal(output.action, np.array([2, 4, 4]))
        self.assertTrue(np.isfinite(output.log_prob).all())
        np.testing.assert_allclose(output.entropy, 0.0, atol=1e-6)

    def test_serialized_params_and_config_restore_identical_policy(self):
        config = AgentConfig.from_dict(json.loads(json.dumps(self.config.to_dict())))
        agent = HSPAgent(config, self.agent.observation_shape)
        restored = serialization.from_bytes(agent.init(jax.random.PRNGKey(77)), serialization.to_bytes(self.params))
        restored = jax.tree.map(jnp.asarray, restored)
        np.testing.assert_array_equal(agent.policy(restored, self.obs), self.agent.policy(self.params, self.obs))
        np.testing.assert_array_equal(agent.value(restored, self.critic_obs), self.agent.value(self.params, self.critic_obs))

    def test_contract_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            self.agent.policy(self.params, self.critic_obs)
        with self.assertRaises(ValueError):
            self.agent.value(self.params, self.obs)
        with self.assertRaises(ValueError):
            self.agent.evaluate_actions(self.params, self.obs, self.critic_obs, jnp.zeros((3, 1), dtype=jnp.int32))


if __name__ == "__main__":
    unittest.main()
