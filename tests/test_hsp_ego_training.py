"""Monitored-GPU contracts for frozen-partner recurrent ego PPO.

Small injected policies and games isolate episode ownership, hidden-state
handling, shaping, sequence minibatches, parameter isolation and continuation.
The real environment and real CNN/GRU integration are tested by the launcher.
"""
from __future__ import annotations

import unittest

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.agents import ActionOutput, categorical_entropy, categorical_log_prob
from hsp_gpu.ego_training import (
    FrozenPoolEgoTrainer, episode_assignments, partner_placement_totals, recurrent_chunks,
)
from hsp_gpu.training import PPOConfig
from tests.test_hsp_training import TinyAgent, TinyEnvironment, all_equal


class TinyRecurrentAgent:
    observation_shape = (1, 1, 2)
    action_dim = 6

    def init(self, key):
        keys = jax.random.split(key, 4)
        return {"actor": {"w": jax.random.normal(keys[0], (2, 6)) * .05,
                          "rec": jax.random.normal(keys[1], (4, 6)) * .05},
                "critic": {"w": jax.random.normal(keys[2], (6,)) * .05,
                           "rec": jax.random.normal(keys[3], (4,)) * .05}}

    def initial_carry(self, batch_shape):
        zero = jnp.zeros(tuple(batch_shape) + (4,), jnp.float32)
        return zero, zero

    def actor_step(self, params, obs, hidden, masks):
        flat = obs.reshape(obs.shape[:-3] + (2,))
        new_hidden = jnp.tanh(hidden * masks[..., None] + flat[..., :1])
        logits = flat @ params["actor"]["w"] + new_hidden @ params["actor"]["rec"]
        return logits, new_hidden

    def value(self, params, obs, hidden, masks):
        flat = obs.reshape(obs.shape[:-3] + (6,))
        new_hidden = jnp.tanh(hidden * masks[..., None] + flat[..., :1])
        values = flat @ params["critic"]["w"] + new_hidden @ params["critic"]["rec"]
        return values, new_hidden

    def act(self, params, obs, critic_obs, actor_h, critic_h, key, masks):
        logits, actor_h = self.actor_step(params, obs, actor_h, masks)
        values, critic_h = self.value(params, critic_obs, critic_h, masks)
        actions = jax.random.categorical(key, logits).astype(jnp.int32)
        return ActionOutput(actions, categorical_log_prob(logits, actions), values,
                            categorical_entropy(logits)), actor_h, critic_h

    def actor_sequence(self, params, obs, initial_actor_h, masks):
        def step(hidden, data):
            logits, hidden = self.actor_step(params, data[0], hidden, data[1])
            return hidden, logits
        hidden, logits = jax.lax.scan(step, initial_actor_h, (obs, masks))
        return logits, hidden

    def critic_sequence(self, params, obs, initial_critic_h, masks):
        def step(hidden, data):
            values, hidden = self.value(params, data[0], hidden, data[1])
            return hidden, values
        hidden, values = jax.lax.scan(step, initial_critic_h, (obs, masks))
        return values, hidden


class DenseTinyEnvironment(TinyEnvironment):
    def step(self, key, state, actions):
        obs, state, reward, done, info = super().step(key, state, actions)
        info["dense_reward"] = jnp.array([1., 7.])
        return obs, state, reward, done, info


class HSPEgoTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Ego numerical tests require monitored physical GPU 2")

    def make_trainer(self, *, env=None, shaping_horizon=1000, **settings):
        values = dict(num_envs=4, rollout_length=6, update_epochs=2, num_minibatches=2)
        values.update(settings)
        partner = TinyAgent()
        actors = [partner.init(jax.random.PRNGKey(100 + i))["actor"] for i in range(3)]
        pool = jax.tree.map(lambda *items: jnp.stack(items), *actors)
        return FrozenPoolEgoTrainer(TinyRecurrentAgent(), partner, env or TinyEnvironment(),
                                    PPOConfig(**values), pool, shaping_horizon=shaping_horizon,
                                    recurrent_chunk_length=2)

    def test_episode_identity_and_masks_survive_rollout_boundaries(self):
        trainer = self.make_trainer(rollout_length=4)
        start = trainer.initialize(jax.random.PRNGKey(7))
        following, trace, _, _ = jax.jit(trainer._collect_rollout)(start)
        ids = np.asarray(trace.partner_indices)
        placements = np.asarray(trace.ego_placements)
        for t in (1, 2):
            np.testing.assert_array_equal(ids[t], ids[0])
            np.testing.assert_array_equal(placements[t], placements[0])
        np.testing.assert_array_equal(trace.masks, np.array([[0]*4, [1]*4, [1]*4, [0]*4]))
        next_state, next_trace, _, _ = jax.jit(trainer._collect_rollout)(following)
        np.testing.assert_array_equal(next_trace.partner_indices[0], ids[3])
        np.testing.assert_array_equal(next_trace.partner_indices[1], ids[3])
        np.testing.assert_array_equal(next_trace.masks[:3], np.array([[1]*4, [1]*4, [0]*4]))
        # The earlier episode's partial reward is preserved across a rollout cut.
        np.testing.assert_array_equal(next_state.episode_task_returns,
                                      next_trace.base_rewards[-2:].sum(axis=0))

    def test_only_terminal_environments_resample_and_accounting_uses_old_ids(self):
        old = jnp.array([0, 1, 2, 1])
        flips = jnp.array([False, True, False, True])
        done = jnp.array([False, True, False, True])
        changed, changed_flips = episode_assignments(old, flips, done, jax.random.PRNGKey(5),
                                                      jax.random.PRNGKey(6), 3)
        np.testing.assert_array_equal(changed[jnp.array([0, 2])], old[jnp.array([0, 2])])
        np.testing.assert_array_equal(changed_flips[jnp.array([0, 2])], flips[jnp.array([0, 2])])
        totals = partner_placement_totals(old, 1 - flips.astype(jnp.int32), done.astype(jnp.float32), 3)
        np.testing.assert_array_equal(totals, [[0, 0], [2, 0], [0, 0]])

    def test_dense_reward_belongs_to_ego_and_anneals_each_vector_step(self):
        trainer = self.make_trainer(env=DenseTinyEnvironment(), shaping_horizon=40,
                                    shaping_factor=2., rollout_length=4)
        state = trainer.initialize(jax.random.PRNGKey(9))
        state = state.replace(role_flip=jnp.array([False, True, False, True]),
                              environment_steps=jnp.int32(8))
        _, trace, _, _ = jax.jit(trainer._collect_rollout)(state)
        coefficients = 2 * (1 - (8 + np.arange(4) * 4) / 40)
        # First three transitions finish the initial episode, so original roles
        # still own the terminal transition's shaping rewards.
        np.testing.assert_allclose(trace.dense_components[:3],
                                   coefficients[:3, None] * np.array([[7, 1, 7, 1]]), rtol=1e-6)
        np.testing.assert_allclose(trace.rewards, trace.base_rewards + trace.dense_components, rtol=1e-6)
        # policy ID channels exist only in the centralized critic input.
        self.assertEqual(trace.observations.shape[-1], 2)
        self.assertEqual(trace.critic_observations.shape[-1], 6)
        np.testing.assert_array_equal(trace.critic_observations[..., 2], -1.)
        expected_id = np.asarray(trainer.partner_policy_ids)[np.asarray(trace.partner_indices)]
        np.testing.assert_allclose(np.asarray(trace.critic_observations[..., 5])[..., 0, 0], expected_id)

    def test_chunk_replay_preserves_sequence_order_and_terminal_hidden_reset(self):
        indices = jnp.arange(6)[:, None] + jnp.array([0, 100])[None, :]
        np.testing.assert_array_equal(recurrent_chunks(indices, 2),
                                      [[0, 2, 4, 100, 102, 104], [1, 3, 5, 101, 103, 105]])
        trainer = self.make_trainer()
        state = trainer.initialize(jax.random.PRNGKey(11))
        _, trajectory, advantages, targets = jax.jit(trainer._collect_rollout)(state)
        batch = trainer._optimization_batch(trajectory, advantages, targets)
        logits, _ = trainer.agent.actor_sequence(trainer.parameters(state), batch.observations,
                                                 batch.actor_hidden, batch.masks)
        values, _ = trainer.agent.critic_sequence(trainer.parameters(state), batch.critic_observations,
                                                  batch.critic_hidden, batch.masks)
        np.testing.assert_allclose(categorical_log_prob(logits, batch.actions), batch.old_log_probs, atol=1e-6)
        np.testing.assert_allclose(values, batch.old_normalized_values, atol=1e-6)

    def test_ego_updates_while_entire_partner_population_remains_immutable(self):
        trainer = self.make_trainer()
        start = trainer.initialize(jax.random.PRNGKey(13))
        following, metrics = trainer.update(start)
        jax.block_until_ready((following, metrics))
        self.assertTrue(all_equal(start.partner_actor_params, following.partner_actor_params))
        self.assertFalse(all_equal(start.train_state.actor_params, following.train_state.actor_params))
        self.assertFalse(all_equal(start.train_state.critic_params, following.train_state.critic_params))
        self.assertEqual(int(following.environment_steps), 24)
        self.assertEqual(float(metrics["partner_episode_counts"].sum()), 8)
        self.assertEqual(float(metrics["partner_step_counts"].sum()), 24)
        self.assertAlmostEqual(float(metrics["partner_task_return_sums"].sum()),
                               float(metrics["completed_episode_task_return_mean"]) * 8)
        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves((following, metrics))))

    def test_checkpoint_continuation_preserves_hidden_rng_pool_and_optimizer(self):
        trainer = self.make_trainer(rollout_length=4)
        state = trainer.initialize(jax.random.PRNGKey(17))
        state, _ = trainer.update(state)
        restored = serialization.from_bytes(state, serialization.to_bytes(state))
        expected, expected_metrics = trainer.update(state)
        actual, actual_metrics = trainer.update(restored)
        self.assertTrue(all_equal(expected, actual))
        self.assertTrue(all_equal(expected_metrics, actual_metrics))
        self.assertEqual(int(actual.environment_steps), 32)


if __name__ == "__main__":
    unittest.main()
