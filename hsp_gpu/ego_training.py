"""Recurrent PPO for one ego against an immutable HSP S1 partner population.

The environment and both agent interfaces are injected. Logical role 0 is the
frozen partner and role 1 is the trainable ego. Only ego actor/critic parameters
have optimizers. Population membership and physical placement are sampled at
episode boundaries and remain fixed within each episode.

This module adds no filesystem or process orchestration. It reuses the existing
S1 PPO configuration, GAE and ValueNorm implementation, with sequence-preserving
minibatches for truncated backpropagation through the ego recurrent state.
"""
from __future__ import annotations

import math
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp
import optax

from .agents import categorical_entropy, categorical_log_prob
from .rewards import shaping_coefficient
from .training import (
    PPOConfig, PolicyTrainState, ValueNormState, denormalize_values,
    generalized_advantages, normalize_values, role_order, update_value_norm,
    value_moments,
)


@struct.dataclass
class EgoRunnerState:
    train_state: PolicyTrainState
    env_state: Any
    observations: Any
    role_flip: Any
    partner_indices: Any
    actor_hidden: Any
    critic_hidden: Any
    rnn_masks: Any
    rng: Any
    update_count: Any
    environment_steps: Any
    episode_task_returns: Any
    episode_training_returns: Any
    partner_actor_params: Any
    partner_episode_counts: Any
    partner_task_return_sums: Any
    partner_success_counts: Any


@struct.dataclass
class EgoTrajectory:
    observations: Any
    critic_observations: Any
    actor_hidden: Any
    critic_hidden: Any
    masks: Any
    actions: Any
    log_probs: Any
    normalized_values: Any
    values: Any
    rewards: Any
    dones: Any
    base_rewards: Any
    dense_components: Any
    features: Any
    partner_indices: Any
    ego_placements: Any
    completed_task_returns: Any
    completed_training_returns: Any
    observation_storage_error: Any


@struct.dataclass
class RecurrentBatch:
    observations: Any
    critic_observations: Any
    actions: Any
    old_log_probs: Any
    old_normalized_values: Any
    advantages: Any
    targets: Any
    masks: Any
    actor_hidden: Any
    critic_hidden: Any
    partner_indices: Any = None


def episode_assignments(partner_indices, role_flip, dones, partner_key, role_key,
                        pool_size, random_roles=True):
    """Change assignments only after the transition terminating an episode."""
    choices = jax.random.randint(partner_key, partner_indices.shape, 0, pool_size)
    flips = jax.random.bernoulli(role_key, shape=role_flip.shape)
    if not random_roles:
        flips = jnp.zeros_like(flips)
    return (jnp.where(dones, choices, partner_indices),
            jnp.where(dones, flips, role_flip))


def partner_placement_totals(partner_indices, ego_placements, values, pool_size):
    """Sum transitions/episodes by partner and ego's physical placement."""
    indices = (partner_indices * 2 + ego_placements).reshape(-1)
    return jnp.bincount(indices, weights=values.reshape(-1), length=pool_size * 2).reshape(pool_size, 2)


def recurrent_chunks(value, length):
    """[time, env, ...] -> [chunk_time, env*chunks_per_env, ...]."""
    time, envs = value.shape[:2]
    if time % length:
        raise ValueError("rollout_length must be divisible by recurrent_chunk_length")
    return value.swapaxes(0, 1).reshape((envs * (time // length), length) + value.shape[2:]).swapaxes(0, 1)


def gather_recurrent_observations(value, chunk_indices, length):
    """Gather [L, selected chunks, ...] directly from the [T, env, ...] rollout.

    Chunk numbering is environment-major, exactly as ``recurrent_chunks``.
    This avoids materializing a transposed copy of the entire image buffer.
    """
    chunks_per_environment = value.shape[0] // length
    environments = chunk_indices // chunks_per_environment
    starts = (chunk_indices % chunks_per_environment) * length
    timesteps = starts[None, :] + jnp.arange(length)[:, None]
    return value[timesteps, environments[None, :]]


class FrozenPoolEgoTrainer:
    """One recurrent ego, frozen feed-forward partners, GPU-only numerical work."""

    def __init__(self, ego_agent, partner_agent, env, config: PPOConfig,
                 partner_actor_params, *, shaping_horizon=100_000_000,
                 recurrent_chunk_length=10, partner_policy_ids=None,
                 success_return_threshold=20.0, gradient_accumulation_chunks=0,
                 compact_rollout_observations=False):
        config.validate()
        if type(recurrent_chunk_length) is not int or recurrent_chunk_length < 1:
            raise ValueError("recurrent_chunk_length must be a positive integer")
        if config.rollout_length % recurrent_chunk_length:
            raise ValueError("rollout_length must divide into complete recurrent chunks")
        chunks = config.steps_per_update // recurrent_chunk_length
        if chunks % config.num_minibatches:
            raise ValueError("Recurrent chunk count must divide into complete minibatches")
        if (type(gradient_accumulation_chunks) is not int or gradient_accumulation_chunks < 0
                or gradient_accumulation_chunks and
                (chunks // config.num_minibatches) % gradient_accumulation_chunks):
            raise ValueError("gradient_accumulation_chunks must divide each PPO minibatch, or be zero")
        # An execution-only partition: advantages and ValueNorm use the full
        # PPO batch; clipping and Adam happen once after all partition gradients
        # are averaged. It does not create extra minibatches/optimizer updates.
        self.gradient_accumulation_chunks = gradient_accumulation_chunks
        self.lazy_trajectory_observations = bool(gradient_accumulation_chunks and config.num_minibatches == 1)
        if type(compact_rollout_observations) is not bool:
            raise ValueError("compact_rollout_observations must be boolean")
        self.compact_rollout_observations = compact_rollout_observations
        if type(shaping_horizon) is not int or shaping_horizon < 0:
            raise ValueError("shaping_horizon must be a nonnegative integer")
        if isinstance(success_return_threshold, bool) or not math.isfinite(success_return_threshold):
            raise ValueError("success_return_threshold must be finite")
        # Environment-specific reporting only; this threshold never enters PPO.
        self.success_return_threshold = float(success_return_threshold)
        self.agent, self.partner_agent, self.env, self.config = ego_agent, partner_agent, env, config
        self.recurrent_chunk_length, self.shaping_horizon = recurrent_chunk_length, shaping_horizon
        self.partner_actor_params = jax.tree.map(jnp.asarray, partner_actor_params)
        leaves = jax.tree.leaves(self.partner_actor_params)
        if not leaves or any(leaf.ndim < 1 for leaf in leaves):
            raise ValueError("Frozen partner actor leaves need a leading population axis")
        self.pool_size = leaves[0].shape[0]
        if self.pool_size < 1 or any(leaf.shape[0] != self.pool_size for leaf in leaves):
            raise ValueError("Frozen partner population axes must agree and be nonempty")
        # Official YAML ordering contains adaptive at index 0, then partners.
        # Frozen IDs are (YAML index+1)/total policies; trainable ego gets -1.
        self.partner_policy_ids = jnp.asarray(
            (jnp.arange(self.pool_size, dtype=jnp.float32) + 2) / (self.pool_size + 1)
            if partner_policy_ids is None else partner_policy_ids, jnp.float32)
        if self.partner_policy_ids.shape != (self.pool_size,):
            raise ValueError("One critic policy ID is required per partner")
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=config.adam_epsilon))
        self.critic_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.critic_learning_rate, eps=config.adam_epsilon))
        self._compiled_initialize = jax.jit(self._initialize)
        self._compiled_update = jax.jit(self._update)

    def initialize(self, key):
        return self._compiled_initialize(key)

    def update(self, state):
        return self._compiled_update(state)

    def parameters(self, state):
        return state.train_state.parameters()

    def _initialize(self, key):
        key, reset_key, role_key, partner_key, agent_key = jax.random.split(key, 5)
        observations, env_state = jax.vmap(self.env.reset)(jax.random.split(reset_key, self.config.num_envs))
        params = self.agent.init(agent_key)
        policy = PolicyTrainState(params["actor"], params["critic"],
                                  self.actor_optimizer.init(params["actor"]),
                                  self.critic_optimizer.init(params["critic"]), ValueNormState.empty())
        indices, flips = episode_assignments(
            jnp.zeros(self.config.num_envs, jnp.int32), jnp.zeros(self.config.num_envs, jnp.bool_),
            jnp.ones(self.config.num_envs, jnp.bool_), partner_key, role_key,
            self.pool_size, self.config.random_roles)
        actor_hidden, critic_hidden = self.agent.initial_carry((self.config.num_envs,))
        zeros = jnp.zeros((self.config.num_envs,), jnp.float32)
        totals = jnp.zeros((self.pool_size, 2), jnp.float32)
        return EgoRunnerState(policy, env_state, observations, flips, indices,
                              actor_hidden, critic_hidden, zeros, key,
                              jnp.int32(0), jnp.int32(0), zeros, zeros,
                              self.partner_actor_params, totals, totals, totals)

    def _raw_values(self, normalized, norm):
        if not self.config.use_value_norm:
            return normalized
        return denormalize_values(normalized, norm, self.config.value_norm_epsilon,
                                  self.config.value_norm_variance_floor)

    def _critic_observation(self, observations, partners):
        from .ego_agents import make_critic_observation
        return make_critic_observation(observations[:, 1], observations[:, 0],
                                       self.partner_policy_ids[partners], ego_id=-1.)

    def _collect_rollout(self, state):
        config = self.config
        def step(carry, timestep):
            key, env_state, physical_obs, flip, partners, actor_h, critic_h, masks, task_acc, training_acc = carry
            key, partner_act_key, ego_act_key, env_key, partner_key, role_key = jax.random.split(key, 6)
            observations = role_order(physical_obs, flip)
            critic_obs = self._critic_observation(observations, partners)
            selected_actors = jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf[partners]),
                                          state.partner_actor_params)
            partner_logits = jax.vmap(lambda actor, obs: self.partner_agent.policy({"actor": actor}, obs))(
                selected_actors, observations[:, 0])
            partner_actions = jax.random.categorical(partner_act_key, partner_logits).astype(jnp.int32)
            output, next_actor_h, next_critic_h = self.agent.act(
                state.train_state.parameters(), observations[:, 1], critic_obs,
                actor_h, critic_h, ego_act_key, masks)
            actions = jnp.stack([partner_actions, output.action], axis=1)
            next_obs, next_env, task_reward, done, info = jax.vmap(self.env.step)(
                jax.random.split(env_key, config.num_envs), env_state, role_order(actions, flip))
            # Use pre-transition roles/partner IDs for rewards and completed
            # episode accounting; automatic resets have already returned new obs.
            # The author's callback runs after each vectorized environment step;
            # this transition uses its pre-step cumulative environment count.
            coefficient = shaping_coefficient(config.shaping_factor,
                state.environment_steps + timestep * config.num_envs, self.shaping_horizon)
            dense = role_order(info["dense_reward"], flip)[:, 1] * coefficient
            features = role_order(info["features"], flip)
            rewards = task_reward + dense
            task_acc, training_acc = task_acc + task_reward, training_acc + rewards
            if self.compact_rollout_observations:
                # Native Overcooked planes are uint8 before the environment's
                # float32 cast. IDs stay as indices and are restored only in
                # the optimizer microbatch; fractional critic IDs are never
                # quantized. Record roundtrip error to fail closed elsewhere.
                stored_obs = observations.astype(jnp.uint8)
                storage_error = jnp.max(jnp.abs(observations - stored_obs.astype(observations.dtype)))
                actor_obs = stored_obs[:, 1]
                critic_storage = jnp.concatenate((stored_obs[:, 1], stored_obs[:, 0]), axis=-1)
            else:
                actor_obs, critic_storage = observations[:, 1], critic_obs
                storage_error = jnp.float32(0)
            transition = EgoTrajectory(
                actor_obs, critic_storage, actor_h, critic_h, masks,
                output.action, output.log_prob, output.value,
                self._raw_values(output.value, state.train_state.value_norm), rewards,
                done, task_reward, dense, features, partners, 1 - flip.astype(jnp.int32),
                jnp.where(done, task_acc, 0.), jnp.where(done, training_acc, 0.), storage_error)
            partners, flip = episode_assignments(partners, flip, done, partner_key, role_key,
                                                 self.pool_size, config.random_roles)
            return (key, next_env, next_obs, flip, partners, next_actor_h, next_critic_h,
                    (~done).astype(jnp.float32), jnp.where(done, 0., task_acc),
                    jnp.where(done, 0., training_acc)), transition

        carry, trajectory = jax.lax.scan(
            step, (state.rng, state.env_state, state.observations, state.role_flip,
                   state.partner_indices, state.actor_hidden, state.critic_hidden,
                   state.rnn_masks, state.episode_task_returns, state.episode_training_returns),
            jnp.arange(config.rollout_length, dtype=jnp.int32), unroll=2)
        key, env_state, observations, flip, partners, actor_h, critic_h, masks, task_acc, training_acc = carry
        following = state.replace(rng=key, env_state=env_state, observations=observations,
                                  role_flip=flip, partner_indices=partners, actor_hidden=actor_h,
                                  critic_hidden=critic_h, rnn_masks=masks,
                                  episode_task_returns=task_acc, episode_training_returns=training_acc)
        critic_obs = self._critic_observation(role_order(observations, flip), partners)
        last_value, _ = self.agent.value(state.train_state.parameters(), critic_obs, critic_h, masks)
        last_value = self._raw_values(last_value, state.train_state.value_norm)
        advantages, targets = generalized_advantages(trajectory.rewards, trajectory.values, trajectory.dones,
                                                     last_value, config.gamma, config.gae_lambda)
        return following, trajectory, advantages, targets

    def _optimization_batch(self, trajectory, advantages, targets):
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)
        chunk = lambda value: recurrent_chunks(value, self.recurrent_chunk_length)
        observation = (lambda value: value) if self.lazy_trajectory_observations else chunk
        return RecurrentBatch(observation(trajectory.observations), observation(trajectory.critic_observations),
                              chunk(trajectory.actions), chunk(trajectory.log_probs),
                              chunk(trajectory.normalized_values), chunk(advantages), chunk(targets),
                              chunk(trajectory.masks), chunk(trajectory.actor_hidden)[0],
                              chunk(trajectory.critic_hidden)[0],
                              chunk(trajectory.partner_indices) if self.compact_rollout_observations else None)

    def _optimize_policy(self, policy, batch, key):
        config = self.config
        chunks = config.steps_per_update // self.recurrent_chunk_length
        chunks_per_minibatch = chunks // config.num_minibatches

        def minibatch_step(current, data, chunk_order=None):
            # The one-minibatch execution path retains the unshuffled rollout
            # and gathers only one gradient partition at a time. Targets are
            # small: keep their original permutation/reduction order so the
            # ValueNorm update still matches the ordinary PPO path.
            ordered_targets = data.targets if chunk_order is None else data.targets[:, chunk_order]
            norm = current.value_norm
            if config.use_value_norm:
                norm = update_value_norm(norm, ordered_targets, config.value_norm_beta)
                value_targets = normalize_values(ordered_targets, norm, config.value_norm_epsilon,
                                                  config.value_norm_variance_floor)
            else:
                value_targets = ordered_targets

            def actor_loss(actor_params, data):
                logits, _ = self.agent.actor_sequence(
                    {"actor": actor_params, "critic": current.critic_params}, data.observations,
                    data.actor_hidden, data.masks)
                log_ratio = categorical_log_prob(logits, data.actions) - data.old_log_probs
                ratio = jnp.exp(log_ratio)
                surrogate = jnp.minimum(ratio * data.advantages,
                                        jnp.clip(ratio, 1-config.clip_epsilon, 1+config.clip_epsilon) * data.advantages)
                policy_loss = -surrogate.mean()
                entropy = categorical_entropy(logits).mean()
                return policy_loss - config.entropy_coefficient * entropy, (
                    policy_loss, entropy, ((ratio - 1) - log_ratio).mean(),
                    (jnp.abs(ratio - 1) > config.clip_epsilon).mean())

            def critic_loss(critic_params, data, value_targets):
                critic_observations = data.critic_observations
                if self.compact_rollout_observations:
                    from .ego_agents import make_critic_observation
                    channels = self.agent.observation_shape[-1]
                    physical = critic_observations.astype(jnp.float32)
                    critic_observations = make_critic_observation(
                        physical[..., :channels], physical[..., channels:],
                        self.partner_policy_ids[data.partner_indices], ego_id=-1.)
                predicted, _ = self.agent.critic_sequence(
                    {"actor": current.actor_params, "critic": critic_params}, critic_observations,
                    data.critic_hidden, data.masks)
                clipped = data.old_normalized_values + jnp.clip(
                    predicted - data.old_normalized_values, -config.clip_epsilon, config.clip_epsilon)

                def error_loss(error):
                    if not config.use_huber_loss:
                        return 0.5 * jnp.square(error)
                    absolute = jnp.abs(error)
                    quadratic = jnp.minimum(absolute, config.huber_delta)
                    return 0.5 * jnp.square(quadratic) + config.huber_delta * (absolute - quadratic)

                losses = error_loss(value_targets - predicted)
                if config.clip_value_loss:
                    losses = jnp.maximum(losses, error_loss(value_targets - clipped))
                value_loss = losses.mean()
                return config.value_coefficient * value_loss, value_loss

            actor_gradient = jax.value_and_grad(actor_loss, has_aux=True)
            critic_gradient = jax.value_and_grad(critic_loss, has_aux=True)
            if self.gradient_accumulation_chunks:
                partition_size = self.gradient_accumulation_chunks
                partitions = chunks_per_minibatch // partition_size

                def partition_sequence(value):
                    return value.reshape((self.recurrent_chunk_length, partitions, partition_size)
                                         + value.shape[2:]).swapaxes(0, 1)

                def partition_hidden(value):
                    return value.reshape((partitions, partition_size) + value.shape[1:])

                def accumulate(total, inputs):
                    piece, piece_targets = inputs
                    (_, actor_metrics), actor_grad = actor_gradient(current.actor_params, piece)
                    (_, value_metric), critic_grad = critic_gradient(
                        current.critic_params, piece, piece_targets)
                    contribution = (actor_grad, critic_grad, actor_metrics, value_metric)
                    return jax.tree.map(lambda a, b: a + b / partitions, total, contribution), None

                zeros = (jax.tree.map(jnp.zeros_like, current.actor_params),
                         jax.tree.map(jnp.zeros_like, current.critic_params),
                         tuple(jnp.float32(0) for _ in range(4)), jnp.float32(0))
                if chunk_order is not None:
                    def gather_and_accumulate(total, inputs):
                        indices, piece_targets = inputs
                        def selected(name):
                            value = getattr(data, name)
                            if self.lazy_trajectory_observations and name in ("observations", "critic_observations"):
                                return gather_recurrent_observations(value, indices, self.recurrent_chunk_length)
                            return value[:, indices]
                        piece = RecurrentBatch(
                            *(selected(name) for name in (
                                "observations", "critic_observations", "actions", "old_log_probs",
                                "old_normalized_values", "advantages", "targets", "masks")),
                            data.actor_hidden[indices], data.critic_hidden[indices],
                            data.partner_indices[:, indices] if data.partner_indices is not None else None)
                        return accumulate(total, (piece, piece_targets))

                    accumulated, _ = jax.lax.scan(gather_and_accumulate, zeros,
                        (chunk_order.reshape(partitions, partition_size), partition_sequence(value_targets)))
                else:
                    pieces = RecurrentBatch(
                        *(partition_sequence(getattr(data, name)) for name in (
                            "observations", "critic_observations", "actions", "old_log_probs",
                            "old_normalized_values", "advantages", "targets", "masks")),
                        partition_hidden(data.actor_hidden), partition_hidden(data.critic_hidden),
                        partition_sequence(data.partner_indices) if data.partner_indices is not None else None)
                    accumulated, _ = jax.lax.scan(accumulate, zeros,
                                                  (pieces, partition_sequence(value_targets)))
                actor_grads, critic_grads, (pg_loss, entropy, approx_kl, clip_fraction), value_loss = accumulated
            else:
                (_, (pg_loss, entropy, approx_kl, clip_fraction)), actor_grads = actor_gradient(
                    current.actor_params, data)
                (_, value_loss), critic_grads = critic_gradient(current.critic_params, data, value_targets)
            actor_updates, actor_opt_state = self.actor_optimizer.update(
                actor_grads, current.actor_opt_state, current.actor_params)
            critic_updates, critic_opt_state = self.critic_optimizer.update(
                critic_grads, current.critic_opt_state, current.critic_params)
            current = current.replace(actor_params=optax.apply_updates(current.actor_params, actor_updates),
                                      critic_params=optax.apply_updates(current.critic_params, critic_updates),
                                      actor_opt_state=actor_opt_state, critic_opt_state=critic_opt_state,
                                      value_norm=norm)
            return current, dict(policy_loss=pg_loss, value_loss=value_loss, entropy=entropy,
                                 approx_kl=approx_kl, clip_fraction=clip_fraction,
                                 actor_grad_norm=optax.global_norm(actor_grads),
                                 critic_grad_norm=optax.global_norm(critic_grads))

        def epoch_step(carry, _):
            current, key = carry
            key, permutation_key = jax.random.split(key)
            order = jax.random.permutation(permutation_key, chunks)
            if config.num_minibatches == 1 and self.gradient_accumulation_chunks:
                current, metrics = minibatch_step(current, batch, chunk_order=order)
                return (current, key), metrics

            def sequence_minibatches(value):
                return value[:, order].reshape(
                    (self.recurrent_chunk_length, config.num_minibatches, chunks_per_minibatch)
                    + value.shape[2:]).swapaxes(0, 1)

            def hidden_minibatches(value):
                return value[order].reshape((config.num_minibatches, chunks_per_minibatch) + value.shape[1:])

            minibatches = RecurrentBatch(
                *(sequence_minibatches(getattr(batch, name)) for name in (
                    "observations", "critic_observations", "actions", "old_log_probs",
                    "old_normalized_values", "advantages", "targets", "masks")),
                hidden_minibatches(batch.actor_hidden), hidden_minibatches(batch.critic_hidden),
                sequence_minibatches(batch.partner_indices) if batch.partner_indices is not None else None)
            current, metrics = jax.lax.scan(minibatch_step, current, minibatches)
            return (current, key), metrics

        (policy, _), metrics = jax.lax.scan(epoch_step, (policy, key), None, length=config.update_epochs)
        return policy, jax.tree.map(lambda value: value.mean(), metrics)

    def _update(self, state):
        state, trajectory, advantages, targets = self._collect_rollout(state)
        key, optimize_key = jax.random.split(state.rng)
        batch = self._optimization_batch(trajectory, advantages, targets)
        policy, metrics = self._optimize_policy(state.train_state, batch, optimize_key)
        tally = lambda values: partner_placement_totals(
            trajectory.partner_indices, trajectory.ego_placements, values, self.pool_size)
        completed = tally(trajectory.dones.astype(jnp.float32))
        task_sums = tally(trajectory.completed_task_returns)
        training_sums = tally(trajectory.completed_training_returns)
        shaping_sums = training_sums - task_sums
        successes = tally((trajectory.dones & (trajectory.completed_task_returns >= self.success_return_threshold)).astype(jnp.float32))
        state = state.replace(train_state=policy, rng=key, update_count=state.update_count + 1,
                              environment_steps=state.environment_steps + self.config.steps_per_update,
                              partner_episode_counts=state.partner_episode_counts + completed,
                              partner_task_return_sums=state.partner_task_return_sums + task_sums,
                              partner_success_counts=state.partner_success_counts + successes)
        episodes = trajectory.dones.sum()
        mean, variance = value_moments(policy.value_norm, self.config.value_norm_epsilon,
                                      self.config.value_norm_variance_floor)
        metrics.update(update_count=state.update_count, environment_steps=state.environment_steps,
                       completed_episodes=episodes,
                       observation_storage_max_error=trajectory.observation_storage_error.max(),
                       completed_episode_task_return_mean=trajectory.completed_task_returns.sum() / jnp.maximum(episodes, 1),
                       completed_episode_training_return_mean=trajectory.completed_training_returns.sum() / jnp.maximum(episodes, 1),
                       completed_episode_shaping_return_mean=(trajectory.completed_training_returns.sum()
                           - trajectory.completed_task_returns.sum()) / jnp.maximum(episodes, 1),
                       task_reward_mean=trajectory.base_rewards.mean(), training_reward_mean=trajectory.rewards.mean(),
                       task_component_mean=trajectory.base_rewards.mean(), dense_reward_mean=trajectory.dense_components.mean(),
                       shaping_factor=shaping_coefficient(self.config.shaping_factor,
                           state.environment_steps - self.config.steps_per_update, self.shaping_horizon),
                       feature_counts=trajectory.features.sum(axis=(0, 1)),
                       advantage_mean=advantages.mean(), advantage_std=advantages.std(),
                       value_norm_mean=mean, value_norm_variance=variance,
                       partner_episode_counts=completed, partner_task_return_sums=task_sums,
                       partner_training_return_sums=training_sums, partner_shaping_return_sums=shaping_sums,
                       partner_success_counts=successes,
                       partner_step_counts=tally(jnp.ones_like(trajectory.base_rewards)),
                       cumulative_partner_episode_counts=state.partner_episode_counts,
                       cumulative_partner_task_return_sums=state.partner_task_return_sums,
                       cumulative_partner_success_counts=state.partner_success_counts)
        return state, metrics
