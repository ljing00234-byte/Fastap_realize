"""GPU unit checks for training contracts; no long training or CPU fallback.

Run these through the project's monitored GPU test entry point. The tiny
injected agent/game keep the tests about PPO, role ownership and checkpoint
continuation; the separate smoke run exercises the real Overcooked environment.
"""
from __future__ import annotations

import unittest
from typing import NamedTuple

from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.training import (
    PPOConfig, S1Trainer, ValueNormState, centralized_observations,
    denormalize_values, generalized_advantages, normalize_values, role_order,
    update_value_norm, value_moments,
)


class Output(NamedTuple):
    action: object
    log_prob: object
    value: object
    entropy: object


class Evaluation(NamedTuple):
    log_prob: object
    entropy: object
    value: object


class TinyAgent:
    """A differentiable test policy with strictly separate actor/critic trees."""
    observation_shape = (1, 1, 2)
    action_dim = 6

    def init(self, key):
        a, c = jax.random.split(key)
        return {"actor": {"w": jax.random.normal(a, (2, 6)) * .05},
                "critic": {"w": jax.random.normal(c, (4,)) * .05}}

    def policy(self, params, obs, available_actions=None):
        return obs.reshape(obs.shape[:-3] + (2,)) @ params["actor"]["w"]

    def value(self, params, critic_obs):
        return critic_obs.reshape(critic_obs.shape[:-3] + (4,)) @ params["critic"]["w"]

    def evaluate_actions(self, params, obs, critic_obs, actions, available_actions=None):
        log_probs = jax.nn.log_softmax(self.policy(params, obs))
        probabilities = jnp.exp(log_probs)
        return Evaluation(jnp.take_along_axis(log_probs, actions[..., None], -1)[..., 0],
                          -(probabilities * log_probs).sum(axis=-1), self.value(params, critic_obs))

    def act(self, params, obs, critic_obs, key, deterministic=False, available_actions=None):
        logits = self.policy(params, obs)
        actions = jnp.argmax(logits, axis=-1) if deterministic else jax.random.categorical(key, logits)
        evaluated = self.evaluate_actions(params, obs, critic_obs, actions)
        return Output(actions, evaluated.log_prob, evaluated.value, evaluated.entropy)


@struct.dataclass
class TinyState:
    time: object


class TinyEnvironment:
    """Pure-JAX fixture with a real terminal boundary and distinct player data."""
    horizon = 3
    obs_shape = (1, 1, 2)
    action_dim = 6

    def reset(self, key):
        del key
        return jnp.asarray([[[[1., 0.]]], [[[0., 1.]]]]), TinyState(jnp.int32(0))

    def step(self, key, state, actions):
        obs, initial = self.reset(key)
        next_time = state.time + 1
        done = next_time >= self.horizon
        next_state = TinyState(jnp.where(done, initial.time, next_time))
        features = jnp.zeros((2, 13)).at[:, 0].set((actions == 0).astype(jnp.float32))
        reward = jnp.any(actions == 0).astype(jnp.float32)
        return obs, next_state, reward, done, {"features": features, "dense_reward": jnp.zeros(2)}


def all_equal(left, right):
    return all(np.array_equal(a, b) for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right)))


class HSPTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("HSP training tests require the monitored physical GPU 2")

    def test_gae_stops_at_terminal_but_bootstraps_rollout_cut(self):
        rewards = jnp.array([1., 2., 3.])
        values = jnp.array([.1, .2, .3])
        dones = jnp.array([False, True, False])
        advantages, targets = generalized_advantages(rewards, values, dones, jnp.array(.4), 1., 1.)
        np.testing.assert_allclose(advantages, [2.9, 1.8, 3.1], rtol=1e-6)
        np.testing.assert_allclose(targets, [3., 2., 3.4], rtol=1e-6)
        changed, _ = generalized_advantages(rewards.at[2].set(300), values, dones, jnp.array(40.), 1., 1.)
        np.testing.assert_allclose(changed[:2], advantages[:2])

    def test_value_norm_updates_are_debiased_and_roundtrip(self):
        state = update_value_norm(ValueNormState.empty(), jnp.array([1., 3.]))
        mean, variance = value_moments(state)
        np.testing.assert_allclose(mean, 2., atol=1e-5)
        np.testing.assert_allclose(variance, 1., atol=1e-5)
        values = jnp.array([-2., 0., 6.])
        np.testing.assert_allclose(denormalize_values(normalize_values(values, state), state), values, atol=1e-6)
        state = update_value_norm(state, jnp.array([3., 5.]))
        self.assertGreater(float(state.debias), 1e-5)
        self.assertGreater(float(value_moments(state)[0]), 2.)

    def test_role_swap_is_its_own_inverse_and_critic_order_is_own_first(self):
        data = jnp.array([[1., 9.], [2., 8.]])
        flip = jnp.array([False, True])
        mapped = role_order(data, flip)
        np.testing.assert_array_equal(mapped, [[1., 9.], [8., 2.]])
        np.testing.assert_array_equal(role_order(mapped, flip), data)
        observations = mapped[..., None, None, None]
        shared = centralized_observations(observations)
        np.testing.assert_array_equal(shared[:, :, 0, 0], [[[1., 9.], [9., 1.]], [[8., 2.], [2., 8.]]])

    def make_trainer(self, **overrides):
        settings = dict(num_envs=4, rollout_length=4, update_epochs=2, num_minibatches=2)
        settings.update(overrides)
        weights = jnp.zeros((2, 14)).at[0, 0].set(3).at[:, -1].set(1)
        return S1Trainer(TinyAgent(), TinyEnvironment(), PPOConfig(**settings), weights)

    def test_two_independent_policies_update_and_metrics_account_for_rewards(self):
        trainer = self.make_trainer()
        before = trainer.initialize(jax.random.PRNGKey(2))
        after, metrics = trainer.update(before)
        jax.block_until_ready((after, metrics))
        for role in range(2):
            self.assertFalse(all_equal(before.train_states[role].actor_params, after.train_states[role].actor_params))
            self.assertFalse(all_equal(before.train_states[role].critic_params, after.train_states[role].critic_params))
            self.assertGreater(float(after.train_states[role].value_norm.debias), 0.)
        self.assertEqual(int(metrics["completed_episodes"]), 4)
        self.assertEqual(int(after.environment_steps), 16)
        self.assertEqual(int(after.update_count), 1)
        np.testing.assert_allclose(metrics["training_reward_mean"], metrics["hidden_event_reward_mean"] +
                                   metrics["task_component_mean"] + metrics["dense_reward_mean"], atol=1e-6)
        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves((after, metrics))))

    def test_zero_critic_coefficient_does_not_block_actor_updates(self):
        trainer = self.make_trainer(value_coefficient=0.)
        before = trainer.initialize(jax.random.PRNGKey(3))
        after, _ = trainer.update(before)
        for role in range(2):
            self.assertTrue(all_equal(before.train_states[role].critic_params, after.train_states[role].critic_params))
            self.assertFalse(all_equal(before.train_states[role].actor_params, after.train_states[role].actor_params))

    def test_full_state_checkpoint_continuation_is_deterministic(self):
        trainer = self.make_trainer()
        state = trainer.initialize(jax.random.PRNGKey(4))
        state, _ = trainer.update(state)
        restored = serialization.from_bytes(state, serialization.to_bytes(state))
        expected, expected_metrics = trainer.update(state)
        actual, actual_metrics = trainer.update(restored)
        self.assertTrue(all_equal(expected, actual))
        self.assertTrue(all_equal(expected_metrics, actual_metrics))
        self.assertEqual(int(actual.update_count), 2)
        self.assertEqual(int(actual.environment_steps), 32)

    def test_config_rejects_incomplete_minibatches_and_invalid_norm(self):
        with self.assertRaises(ValueError):
            PPOConfig(num_envs=3, rollout_length=5, num_minibatches=2).validate()
        with self.assertRaises(ValueError):
            PPOConfig(value_norm_beta=1).validate()
        with self.assertRaises(ValueError):
            PPOConfig(learning_rate=float("nan")).validate()


if __name__ == "__main__":
    unittest.main()
