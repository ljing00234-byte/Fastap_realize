"""Recurrent ego contracts; run only through the monitored GPU 2 launcher."""
import unittest

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.agents import AgentConfig
from hsp_gpu.ego_agents import RecurrentHSPAgent, TorchGRUCell, make_critic_observation


class RecurrentEgoAgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Use the monitored GPU 2 launcher for recurrent ego tests")
        cls.agent = RecurrentHSPAgent(AgentConfig(hidden_size=8, conv_features=(4, 8, 4)), (5, 8, 26))
        cls.params = cls.agent.init(jax.random.PRNGKey(2101))
        cls.obs = jax.random.bernoulli(jax.random.PRNGKey(2102), shape=(2, 5, 8, 26)).astype(jnp.float32)
        cls.critic_obs = make_critic_observation(cls.obs, 1 - cls.obs, jnp.array([2 / 19, 1.0]))

    def test_gru_matches_independent_gate_equations_and_mask_reset(self):
        rng = np.random.default_rng(2103)
        cell = TorchGRUCell(4)
        x, hidden = rng.normal(size=(2, 3)).astype(np.float32), rng.normal(size=(2, 4)).astype(np.float32)
        masks = np.array([1, 0], np.float32)
        params = cell.init(jax.random.PRNGKey(2104), jnp.asarray(x), jnp.asarray(hidden), jnp.asarray(masks))["params"]
        params = {**params,
                  "weight_ih": jnp.asarray(rng.normal(size=(12, 3)).astype(np.float32)),
                  "weight_hh": jnp.asarray(rng.normal(size=(12, 4)).astype(np.float32)),
                  "bias_ih": jnp.asarray(rng.normal(size=(12,)).astype(np.float32)),
                  "bias_hh": jnp.asarray(rng.normal(size=(12,)).astype(np.float32))}
        p = jax.device_get(params)
        masked = hidden * masks[:, None]
        ir, iz, inn = np.split(x @ p["weight_ih"].T + p["bias_ih"], 3, -1)
        hr, hz, hn = np.split(masked @ p["weight_hh"].T + p["bias_hh"], 3, -1)
        reset = 1 / (1 + np.exp(-(ir + hr)))
        update = 1 / (1 + np.exp(-(iz + hz)))
        expected_h = (1 - update) * np.tanh(inn + reset * hn) + update * masked
        expected = (expected_h - expected_h.mean(-1, keepdims=True)) / np.sqrt(expected_h.var(-1, keepdims=True) + 1e-5)
        result, next_h = jax.jit(cell.apply)({"params": params}, jnp.asarray(x), jnp.asarray(hidden), jnp.asarray(masks))
        np.testing.assert_allclose(next_h, expected_h, rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)
        _, zero_h = cell.apply({"params": params}, jnp.asarray(x), jnp.zeros_like(hidden), jnp.ones_like(masks))
        np.testing.assert_allclose(next_h[1], zero_h[1], rtol=2e-6, atol=2e-6)

    def test_sequence_replays_rollout_and_chunk_boundary_carry(self):
        masks = jnp.ones((6, 2), jnp.float32).at[3, 1].set(0)
        observations = jnp.stack([self.obs + i * 0.01 for i in range(6)])
        hidden = jnp.ones((2, 8), jnp.float32) * 0.5
        stepped = []
        middle = None
        for t in range(6):
            logits, hidden = self.agent.policy(self.params, observations[t], hidden, masks[t])
            stepped.append(logits)
            if t == 2:
                middle = hidden
        initial = jnp.ones((2, 8), jnp.float32) * 0.5
        outputs, final_h = jax.jit(self.agent.actor_sequence)(self.params, observations, initial, masks)
        np.testing.assert_allclose(outputs, jnp.stack(stepped), atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(final_h, hidden, atol=2e-6, rtol=2e-5)
        tail, tail_h = self.agent.actor_sequence(self.params, observations[3:], middle, masks[3:])
        np.testing.assert_allclose(tail, outputs[3:], atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(tail_h, final_h, atol=2e-6, rtol=2e-5)

    def test_policy_ids_are_critic_only_and_do_not_change_actor_actions(self):
        obs = np.asarray(self.obs)
        critic = np.asarray(self.critic_obs)
        np.testing.assert_array_equal(critic[..., :26], obs)
        np.testing.assert_array_equal(critic[..., 26], -np.ones((2, 5, 8)))
        np.testing.assert_array_equal(critic[..., 27:53], 1 - obs)
        np.testing.assert_allclose(critic[0, ..., 53], 2 / 19)
        np.testing.assert_array_equal(critic[1, ..., 53], np.ones((5, 8)))
        h = self.agent.initial_carry((2,))
        key, masks = jax.random.PRNGKey(2105), jnp.ones((2,))
        original, actor_h, _ = self.agent.act(self.params, self.obs, self.critic_obs, *h, key, masks)
        changed, changed_actor_h, _ = self.agent.act(self.params, self.obs, jnp.zeros_like(self.critic_obs), *h, key, masks)
        np.testing.assert_array_equal(original.action, changed.action)
        np.testing.assert_array_equal(original.log_prob, changed.log_prob)
        np.testing.assert_array_equal(actor_h, changed_actor_h)

    def test_critic_loss_does_not_update_actor(self):
        h = self.agent.initial_carry((2,))[1]
        gradients = jax.grad(lambda params: jnp.square(self.agent.value(params, self.critic_obs, h, jnp.ones((2,)))[0]).sum())(self.params)
        for leaf in jax.tree.leaves(gradients["actor"]):
            np.testing.assert_array_equal(leaf, np.zeros(leaf.shape, leaf.dtype))
        self.assertGreater(sum(float(jnp.square(x).sum()) for x in jax.tree.leaves(gradients["critic"])), 0)

    def test_export_restore_preserves_recurrent_inference(self):
        restored = serialization.from_bytes(self.agent.init(jax.random.PRNGKey(2106)), serialization.to_bytes(self.params))
        restored = jax.tree.map(jnp.asarray, restored)
        h = jnp.ones((2, 8))
        before = self.agent.policy(self.params, self.obs, h, jnp.ones((2,)))
        after = self.agent.policy(restored, self.obs, h, jnp.ones((2,)))
        for old, new in zip(before, after):
            np.testing.assert_array_equal(old, new)


if __name__ == "__main__":
    unittest.main()
