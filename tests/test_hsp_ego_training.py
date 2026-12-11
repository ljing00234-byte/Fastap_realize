"""Monitored-GPU contracts for frozen-partner recurrent ego PPO.

Small injected policies and games isolate episode ownership, hidden-state
handling, shaping, sequence minibatches, parameter isolation and continuation.
The real environment and real CNN/GRU integration are tested by the launcher.
"""
from __future__ import annotations

import unittest
import json

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.agents import ActionOutput, categorical_entropy, categorical_log_prob
from hsp_gpu.ego_training import (
    FrozenPoolEgoTrainer, episode_assignments, partner_placement_totals, recurrent_chunks,
    gather_recurrent_observations,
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
        # Match the production CNN/GRU precision contract. Default matmul can
        # choose different reduced-precision kernels when partitioning changes
        # batch dimensions, obscuring the accumulation-equivalence question.
        logits = (jnp.matmul(flat, params["actor"]["w"], precision=jax.lax.Precision.HIGHEST)
                  + jnp.matmul(new_hidden, params["actor"]["rec"], precision=jax.lax.Precision.HIGHEST))
        return logits, new_hidden

    def value(self, params, obs, hidden, masks):
        flat = obs.reshape(obs.shape[:-3] + (6,))
        new_hidden = jnp.tanh(hidden * masks[..., None] + flat[..., :1])
        values = (jnp.matmul(flat, params["critic"]["w"], precision=jax.lax.Precision.HIGHEST)
                  + jnp.matmul(new_hidden, params["critic"]["rec"], precision=jax.lax.Precision.HIGHEST))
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

    def make_trainer(self, *, env=None, shaping_horizon=1000, gradient_accumulation_chunks=0,
                     compact_rollout_observations=False, **settings):
        values = dict(num_envs=4, rollout_length=6, update_epochs=2, num_minibatches=2)
        values.update(settings)
        partner = TinyAgent()
        actors = [partner.init(jax.random.PRNGKey(100 + i))["actor"] for i in range(3)]
        pool = jax.tree.map(lambda *items: jnp.stack(items), *actors)
        return FrozenPoolEgoTrainer(TinyRecurrentAgent(), partner, env or TinyEnvironment(),
                                    PPOConfig(**values), pool, shaping_horizon=shaping_horizon,
                                    recurrent_chunk_length=2,
                                    gradient_accumulation_chunks=gradient_accumulation_chunks,
                                    compact_rollout_observations=compact_rollout_observations)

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

    def test_partition_gradients_preserve_full_batch_update_and_value_norm(self):
        """Partitioning must not increase Adam/ValueNorm updates or change RNG."""
        reference = self.make_trainer(env=DenseTinyEnvironment(), num_minibatches=1)
        bounded = self.make_trainer(env=DenseTinyEnvironment(), num_minibatches=1,
                                    gradient_accumulation_chunks=3)
        expected = reference.initialize(jax.random.PRNGKey(31))
        actual = expected

        def differences(left_tree, right_tree):
            left_paths, _ = jax.tree_util.tree_flatten_with_path(left_tree)
            right_leaves = jax.tree.leaves(right_tree)
            result = []
            for (path, left), right in zip(left_paths, right_leaves, strict=True):
                a, b = np.asarray(left), np.asarray(right)
                delta = np.abs(a.astype(float) - b.astype(float))
                worst = np.unravel_index(delta.argmax(), delta.shape) if delta.ndim else ()
                result.append(dict(path=jax.tree_util.keystr(path), shape=list(a.shape),
                                   maximum_absolute_difference=float(delta.max()),
                                   reference_norm=float(np.linalg.norm(a.astype(float).reshape(-1))),
                                   difference_norm=float(np.linalg.norm(delta.reshape(-1))),
                                   worst_index=[int(index) for index in worst], reference_at_worst=float(a[worst]),
                                   partitioned_at_worst=float(b[worst]),
                                   matches_tolerance=bool(np.allclose(a, b, rtol=3e-5, atol=3e-6))))
            return result

        # Isolate one identical fixed rollout and exactly one optimizer step.
        # First-step Adam moments start from zero, so mu / (1-beta1) recovers
        # the post-clipping gradient and isolates reduction error from Adam's
        # small-gradient sensitivity. This does not alter production optimizers.
        fixed_reference = self.make_trainer(env=DenseTinyEnvironment(), num_minibatches=1, update_epochs=1)
        fixed_partitioned = self.make_trainer(env=DenseTinyEnvironment(), num_minibatches=1, update_epochs=1,
                                              gradient_accumulation_chunks=3)
        following, trajectory, advantages, targets = jax.jit(reference._collect_rollout)(expected)
        _, optimize_key = jax.random.split(following.rng)
        fixed_a, metrics_a = jax.jit(fixed_reference._optimize_policy)(expected.train_state,
            fixed_reference._optimization_batch(trajectory, advantages, targets), optimize_key)
        fixed_b, metrics_b = jax.jit(fixed_partitioned._optimize_policy)(expected.train_state,
            fixed_partitioned._optimization_batch(trajectory, advantages, targets), optimize_key)
        jax.block_until_ready((fixed_a, fixed_b, metrics_a, metrics_b))

        def first_step_gradients(policy, metrics):
            result = {}
            for side in ("actor", "critic"):
                optimizer = getattr(policy, f"{side}_opt_state")
                moments = [node for node in jax.tree.leaves(optimizer,
                    is_leaf=lambda node: hasattr(node, "mu") and hasattr(node, "nu"))
                    if hasattr(node, "mu") and hasattr(node, "nu")]
                self.assertEqual(len(moments), 1)
                self.assertEqual(int(moments[0].count), 1)
                unclip = max(float(metrics[f"{side}_grad_norm"]) / reference.config.max_grad_norm, 1.)
                result[side] = jax.tree.map(lambda mu: np.asarray(mu) / .1 * unclip, moments[0].mu)
            return result

        diagnostics = dict(kind="fixed_batch_gradient_and_continuation_equivalence",
                           fixture_matmul_precision="HIGHEST (matches production CNN/GRU)",
                           tolerances=dict(rtol=3e-5, atol=3e-6),
                           fixed_batch_single_step_state=differences(fixed_a, fixed_b),
                           fixed_batch_single_step_gradients=differences(
                               first_step_gradients(fixed_a, metrics_a), first_step_gradients(fixed_b, metrics_b)),
                           fixed_batch_metrics={side: {key: float(value) for key, value in values.items()}
                                                for side, values in (("reference", metrics_a), ("partitioned", metrics_b))},
                           updates=[])
        failures = []
        for update in range(1, 4):
            expected, left_metrics = reference.update(expected)
            actual, right_metrics = bounded.update(actual)
            jax.block_until_ready((expected, actual, left_metrics, right_metrics))
            state_differences = differences(expected, actual)
            metric_differences = differences(left_metrics, right_metrics)
            exceeded = [item for item in state_differences + metric_differences if not item["matches_tolerance"]]
            failures.extend(dict(update=update, **item) for item in exceeded)
            exact_fields = {}
            for field in ("rng", "environment_steps", "partner_indices", "role_flip"):
                exact_fields[field] = bool(np.array_equal(getattr(expected, field), getattr(actual, field)))
            exact_fields["value_norm"] = all_equal(expected.train_state.value_norm, actual.train_state.value_norm)
            failures.extend(dict(update=update, path=field, bitwise_equal=False)
                            for field, equal in exact_fields.items() if not equal)
            diagnostics["updates"].append(dict(update=update, state=state_differences,
                                                metrics=metric_differences, exact_fields=exact_fields))
        print("HSP_GRADIENT_EQUIVALENCE_DIAGNOSTICS=" + json.dumps(diagnostics, allow_nan=False), flush=True)
        self.assertFalse(failures, json.dumps(failures, allow_nan=False))

    def test_compact_storage_restores_fractional_critic_ids_without_quantization(self):
        reference = self.make_trainer(env=DenseTinyEnvironment(), num_minibatches=1,
                                      gradient_accumulation_chunks=3)
        compact = self.make_trainer(env=DenseTinyEnvironment(), num_minibatches=1,
                                    gradient_accumulation_chunks=3, compact_rollout_observations=True)
        state = reference.initialize(jax.random.PRNGKey(33))
        _, trajectory, _, _ = jax.jit(compact._collect_rollout)(state)
        self.assertEqual(trajectory.observations.dtype, jnp.uint8)
        self.assertEqual(trajectory.critic_observations.dtype, jnp.uint8)
        self.assertEqual(trajectory.critic_observations.shape[-1], 4)
        expected, left_metrics = reference.update(state)
        actual, right_metrics = compact.update(state)
        jax.block_until_ready((expected, actual, left_metrics, right_metrics))
        self.assertEqual(float(right_metrics["observation_storage_max_error"]), 0)
        for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
            np.testing.assert_allclose(left, right, rtol=3e-5, atol=3e-6)
        np.testing.assert_allclose(right_metrics["partner_shaping_return_sums"],
                                   right_metrics["partner_training_return_sums"] - right_metrics["partner_task_return_sums"])
        self.assertAlmostEqual(float(right_metrics["completed_episode_shaping_return_mean"]),
                               float(right_metrics["partner_shaping_return_sums"].sum()) /
                               float(right_metrics["completed_episodes"]), places=5)

    def test_partition_size_must_divide_existing_minibatch(self):
        with self.assertRaisesRegex(ValueError, "gradient_accumulation_chunks"):
            self.make_trainer(gradient_accumulation_chunks=5)

    def test_lazy_observation_gather_preserves_noncontiguous_chunks_and_environment_order(self):
        # Three environments and four chunks per environment; select across
        # both boundaries in a nonmonotonic order, preserving channel content.
        observations = jnp.arange(8 * 3 * 2 * 2 * 2).reshape(8, 3, 2, 2, 2)
        selected = jnp.array([7, 0, 11, 4], jnp.int32)
        gathered = jax.jit(lambda value: gather_recurrent_observations(value, selected, 2))(observations)
        np.testing.assert_array_equal(gathered, recurrent_chunks(observations, 2)[:, selected])
        compact = self.make_trainer(num_minibatches=1, gradient_accumulation_chunks=3,
                                    compact_rollout_observations=True)
        state = compact.initialize(jax.random.PRNGKey(35))
        _, trace, advantages, targets = jax.jit(compact._collect_rollout)(state)
        batch = compact._optimization_batch(trace, advantages, targets)
        self.assertEqual(batch.observations.shape[:2], (6, 4))
        self.assertEqual(batch.critic_observations.shape[:2], (6, 4))
        self.assertEqual(batch.actions.shape[:2], (2, 12))

    def test_production_cnn_gru_compact_partition_preserves_small_fixed_seed_update(self):
        """Real 32/64/32 CNN + GRU64 and native GPU game; only 20 transitions."""
        from hsp_gpu.agents import AgentConfig, HSPAgent
        from hsp_gpu.ego_agents import RecurrentHSPAgent
        from hsp_gpu.environment import HSPEnvironment

        environment = HSPEnvironment(horizon=400)
        architecture = AgentConfig(hidden_size=64, conv_features=(32, 64, 32))
        agent = RecurrentHSPAgent(architecture, environment.obs_shape, environment.action_dim)
        partner = HSPAgent(architecture, environment.obs_shape, environment.action_dim)
        actors = [partner.init(jax.random.PRNGKey(200 + index))["actor"] for index in range(2)]
        pool = jax.tree.map(lambda *values: jnp.stack(values), *actors)
        config = PPOConfig(num_envs=2, rollout_length=10, update_epochs=1, num_minibatches=1)
        full = FrozenPoolEgoTrainer(agent, partner, environment, config, pool, recurrent_chunk_length=10)
        bounded = FrozenPoolEgoTrainer(agent, partner, environment, config, pool, recurrent_chunk_length=10,
                                       gradient_accumulation_chunks=1, compact_rollout_observations=True)
        initial = full.initialize(jax.random.PRNGKey(37))
        expected, metrics_a = full.update(initial)
        actual, metrics_b = bounded.update(initial)
        jax.block_until_ready((expected, actual, metrics_a, metrics_b))
        left_paths, _ = jax.tree_util.tree_flatten_with_path((expected, metrics_a))
        right_leaves = jax.tree.leaves((actual, metrics_b))
        differences = []
        for (path, left), right in zip(left_paths, right_leaves, strict=True):
            a, b = np.asarray(left), np.asarray(right)
            delta = np.abs(a.astype(float) - b.astype(float))
            differences.append(dict(path=jax.tree_util.keystr(path), shape=list(a.shape),
                                    maximum_absolute_difference=float(delta.max()),
                                    matches_tolerance=bool(np.allclose(a, b, rtol=3e-5, atol=3e-6))))
        norm_comparison = {field: dict(reference=float(getattr(expected.train_state.value_norm, field)),
                                       partitioned=float(getattr(actual.train_state.value_norm, field)))
                           for field in ("mean", "mean_square", "debias")}
        for record in norm_comparison.values():
            record["absolute_difference"] = abs(record["reference"] - record["partitioned"])
        moment_deltas = {field: norm_comparison[field]["absolute_difference"] / (1 - config.value_norm_beta)
                         for field in ("mean", "mean_square")}
        print("HSP_PRODUCTION_EQUIVALENCE_DIAGNOSTICS=" + json.dumps(dict(
            environment="Counter Circuit GPU adapter, horizon 400", parallel_environments=2,
            rollout_steps=10, epochs=1, architecture="CNN32/64/32_GRU64", differences=differences),
            allow_nan=False), flush=True)
        print("HSP_PRODUCTION_VALUENORM_DIAGNOSTICS=" + json.dumps(dict(
            value_norm=norm_comparison, implied_first_batch_target_moment_differences=moment_deltas,
            interpretation="Mean/second-moment reductions use float32 numerical tolerance; debias and optimizer counts must be exact.",
            tolerances=dict(rtol=3e-5, atol=3e-6)), allow_nan=False), flush=True)
        if any(not item["matches_tolerance"] for item in differences):
            print("HSP_PRODUCTION_FIXED_BATCH_DIAGNOSTICS=" + json.dumps(
                production_fixed_batch_diagnostic(full, bounded, initial, expected, actual, metrics_a, metrics_b),
                allow_nan=False), flush=True)
        self.assertFalse([item for item in differences if not item["matches_tolerance"]])
        for field in ("rng", "environment_steps", "update_count", "partner_indices", "role_flip", "partner_episode_counts"):
            np.testing.assert_array_equal(getattr(expected, field), getattr(actual, field))
        for field in ("env_state", "observations"):
            self.assertTrue(all_equal(getattr(expected, field), getattr(actual, field)))
        # Fused float32 reductions can differ by a few ulps; the general tree
        # comparison above already checks both moment values at the unchanged
        # numerical tolerance. Debias detects unintended extra norm updates.
        np.testing.assert_array_equal(expected.train_state.value_norm.debias, actual.train_state.value_norm.debias)
        for policy in (expected.train_state, actual.train_state):
            for side in ("actor", "critic"):
                moments = [node for node in jax.tree.leaves(getattr(policy, f"{side}_opt_state"),
                    is_leaf=lambda node: hasattr(node, "mu") and hasattr(node, "nu"))
                    if hasattr(node, "mu") and hasattr(node, "nu")]
                self.assertEqual(len(moments), 1)
                self.assertEqual(int(moments[0].count), 1)
        self.assertEqual(float(metrics_b["observation_storage_max_error"]), 0.)


def production_fixed_batch_diagnostic(full, bounded, initial, expected, actual, metrics_a, metrics_b):
    """Failure-only probe: preserve the original assertions and production code."""
    from hsp_gpu.ego_training import RecurrentBatch

    def compare(a, b):
        records = []
        paths, _ = jax.tree_util.tree_flatten_with_path(a)
        for (path, left), right in zip(paths, jax.tree.leaves(b), strict=True):
            left, right = np.asarray(left), np.asarray(right)
            delta = left.astype(float) - right.astype(float)
            records.append(dict(path=jax.tree_util.keystr(path), shape=list(left.shape),
                max_abs=float(np.max(np.abs(delta))), left_norm=float(np.linalg.norm(left.astype(float))),
                right_norm=float(np.linalg.norm(right.astype(float))),
                equal=bool(np.array_equal(left, right))))
        return records

    following, trace, advantages, targets = jax.jit(full._collect_rollout)(initial)
    _, compact_trace, compact_advantages, compact_targets = jax.jit(bounded._collect_rollout)(initial)
    batch = full._optimization_batch(trace, advantages, targets)
    _, optimize_key = jax.random.split(following.rng)
    _, permutation_key = jax.random.split(optimize_key)
    order = jax.random.permutation(permutation_key, batch.actions.shape[1])
    batch = RecurrentBatch(*(getattr(batch, name)[:, order] for name in (
        "observations", "critic_observations", "actions", "old_log_probs", "old_normalized_values",
        "advantages", "targets", "masks")), batch.actor_hidden[order], batch.critic_hidden[order], None)

    def select(data, index):
        return RecurrentBatch(*(getattr(data, name)[:, index:index+1] for name in (
            "observations", "critic_observations", "actions", "old_log_probs", "old_normalized_values",
            "advantages", "targets", "masks")), data.actor_hidden[index:index+1],
            data.critic_hidden[index:index+1], None)

    def loss_from_logits(logits, data):
        log_ratio = categorical_log_prob(logits, data.actions) - data.old_log_probs
        ratio = jnp.exp(log_ratio)
        surrogate = jnp.minimum(ratio * data.advantages,
            jnp.clip(ratio, 1-full.config.clip_epsilon, 1+full.config.clip_epsilon) * data.advantages)
        return -surrogate.mean() - full.config.entropy_coefficient * categorical_entropy(logits).mean()

    def actor_loss(params, data):
        logits, _ = full.agent.actor_sequence({"actor": params}, data.observations, data.actor_hidden, data.masks)
        return loss_from_logits(logits, data), logits

    gradient = jax.jit(jax.value_and_grad(actor_loss, has_aux=True))
    left = gradient(initial.train_state.actor_params, batch)
    pieces = [select(batch, index) for index in range(batch.actions.shape[1])]
    right = [gradient(initial.train_state.actor_params, piece) for piece in pieces]
    jax.block_until_ready((left, right))
    split_gradients = jax.tree.map(lambda *values: sum(values)/len(values), *(item[1] for item in right))
    split_logits = jnp.concatenate([item[0][1] for item in right], axis=1)
    logits_gradient = jax.jit(jax.grad(loss_from_logits))
    full_logit_gradient = logits_gradient(left[0][1], batch)
    split_logit_gradient = jnp.concatenate([
        logits_gradient(item[0][1], piece)/len(pieces) for item, piece in zip(right, pieces)], axis=1)

    def recovered_gradient(state, metrics):
        optimizer = state.train_state.actor_opt_state
        moments = [node for node in jax.tree.leaves(optimizer,
            is_leaf=lambda node: hasattr(node, "mu") and hasattr(node, "nu"))
            if hasattr(node, "mu") and hasattr(node, "nu")][0]
        unclip = max(float(metrics["actor_grad_norm"])/full.config.max_grad_norm, 1.)
        return jax.tree.map(lambda mu: mu/.1*unclip, moments.mu)

    trace_fields = ("actions", "log_probs", "normalized_values", "values", "rewards", "actor_hidden", "masks")
    return dict(
        update_metrics={side: {key: float(values[key]) for key in (
            "actor_grad_norm", "policy_loss", "entropy", "advantage_mean", "advantage_std")}
            for side, values in (("full", metrics_a), ("partitioned", metrics_b))},
        rollout=compare({name: getattr(trace, name) for name in trace_fields},
                        {name: getattr(compact_trace, name) for name in trace_fields}),
        advantages=compare(advantages, compact_advantages), targets=compare(targets, compact_targets),
        fixed_batch_logits=compare(left[0][1], split_logits),
        fixed_batch_logit_gradient=compare(full_logit_gradient, split_logit_gradient),
        fixed_batch_actor_gradient=compare(left[1], split_gradients),
        full_update_vs_fixed_gradient=compare(recovered_gradient(expected, metrics_a), left[1]),
        partitioned_update_vs_fixed_gradient=compare(recovered_gradient(actual, metrics_b), split_gradients),
        input_actions=np.asarray(batch.actions).tolist(),
        normalized_advantages=np.asarray(batch.advantages).tolist(),
        full_logit_gradient=np.asarray(full_logit_gradient).tolist(),
        split_logit_gradient=np.asarray(split_logit_gradient).tolist(),
    )


if __name__ == "__main__":
    unittest.main()
