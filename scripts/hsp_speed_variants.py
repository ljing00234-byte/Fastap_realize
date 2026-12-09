"""Isolated HSP execution prototypes for the monitored speed benchmark.

These candidates do not change the frozen production implementation. A rollout
unroll groups the same sequential scan steps for code generation; it does not
change rollout length, randomness, PPO epochs, rewards, precision or weights.
Compiler fusion can nevertheless change floating-point outputs, so use exact
multi-update state/metrics comparison before considering adoption. Benchmark
states must never be promoted into the candidate population.
"""
from __future__ import annotations

import hashlib
import inspect

import jax
import jax.numpy as jnp

from hsp_gpu.agents import categorical_log_prob
from hsp_gpu.rewards import compute_rewards
from hsp_gpu.training import (
    S1Trainer, Trajectory, centralized_observations, generalized_advantages,
    role_order,
)

VARIANTS = ("original", "rollout_unroll2", "rollout_unroll4", "deferred_critic")
# Refuse a stale copied prototype when the production rollout changes.
ROLLOUT_SOURCE_SHA256 = "446f068c7970f914e54afe4c7247026650f9958210166f68a4ad3bcd5817061f"


class _RolloutUnrollTrainer(S1Trainer):
    def __init__(self, agent, environment, config, weights, *, rollout_unroll):
        if rollout_unroll not in (2, 4):
            raise ValueError("Only bounded rollout unroll factors 2 and 4 are supported")
        self.rollout_unroll = rollout_unroll
        super().__init__(agent, environment, config, weights)

    def _collect_rollout(self, state):
        config = self.config

        def step(carry, _):
            key, env_state, physical_obs, flip, task_acc, training_acc = carry
            key, action0_key, action1_key, step_key, role_key = jax.random.split(key, 5)
            obs = role_order(physical_obs, flip)
            critic_obs = centralized_observations(obs)
            outputs = tuple(self.agent.act(policy.parameters(), obs[:, role], critic_obs[:, role], act_key)
                            for role, (policy, act_key) in enumerate(zip(state.train_states, (action0_key, action1_key))))
            actions = jnp.stack([output.action for output in outputs], axis=1)
            normalized_values = jnp.stack([output.value for output in outputs], axis=1)
            values = jnp.stack([self._raw_values(output.value, policy.value_norm)
                                for output, policy in zip(outputs, state.train_states)], axis=1)
            next_obs, next_env, base_reward, done, info = jax.vmap(self.env.step)(
                jax.random.split(step_key, config.num_envs), env_state, role_order(actions, flip))
            # Reward and event ownership uses this transition's roles, not the
            # newly sampled roles of an automatically reset episode.
            features = role_order(info["features"], flip)
            dense = role_order(info["dense_reward"], flip)
            reward, parts = compute_rewards(features, base_reward, state.weights,
                                            dense, config.shaping_factor)
            task_acc = task_acc + base_reward
            training_acc = training_acc + reward
            transition = Trajectory(
                obs, critic_obs, actions, jnp.stack([output.log_prob for output in outputs], axis=1),
                normalized_values, values, reward, done, base_reward, features,
                parts["hidden_events"], parts["task"], parts["dense"],
                jnp.where(done, task_acc, 0), jnp.where(done[:, None], training_acc, 0))
            new_flips = jax.random.bernoulli(role_key, shape=flip.shape)
            if not config.random_roles:
                new_flips = jnp.zeros_like(new_flips)
            flip = jnp.where(done, new_flips, flip)
            return (key, next_env, next_obs, flip,
                    jnp.where(done, 0, task_acc), jnp.where(done[:, None], 0, training_acc)), transition

        (key, env_state, obs, flip, task_acc, training_acc), trajectory = jax.lax.scan(
            step, (state.rng, state.env_state, state.observations, state.role_flip,
                   state.episode_task_returns, state.episode_training_returns), None,
            length=config.rollout_length, unroll=self.rollout_unroll)
        following = state.replace(rng=key, env_state=env_state, observations=obs,
                                  role_flip=flip, episode_task_returns=task_acc,
                                  episode_training_returns=training_acc)
        critic_obs = centralized_observations(role_order(obs, flip))
        last_values = jnp.stack([
            self._raw_values(self.agent.value(policy.parameters(), critic_obs[:, role]), policy.value_norm)
            for role, policy in enumerate(state.train_states)], axis=1)
        advantages, targets = generalized_advantages(trajectory.rewards, trajectory.values,
                                                     trajectory.dones, last_values,
                                                     config.gamma, config.gae_lambda)
        return following, trajectory, advantages, targets


class _DeferredCriticTrainer(S1Trainer):
    """Move frozen-parameter critic inference out of the 400-step actor loop.

    This is a benchmark-only candidate. PPO, rewards, role flips, action keys,
    rollout boundaries and GAE remain the same, but batch-shaped floating-point
    inference must be checked before any scientific run uses this execution.
    """

    def _collect_rollout(self, state):
        config = self.config

        def step(carry, _):
            key, env_state, physical_obs, flip, task_acc, training_acc = carry
            key, action0_key, action1_key, step_key, role_key = jax.random.split(key, 5)
            obs = role_order(physical_obs, flip)
            critic_obs = centralized_observations(obs)
            # Critic predictions do not affect sampled actions. Keep exactly
            # the original per-role sampling keys, dtype and log-probability.
            logits = tuple(self.agent.policy(policy.parameters(), obs[:, role])
                           for role, policy in enumerate(state.train_states))
            actions = jnp.stack([
                jax.random.categorical(act_key, role_logits, axis=-1).astype(jnp.int32)
                for act_key, role_logits in zip((action0_key, action1_key), logits)
            ], axis=1)
            log_probs = jnp.stack([
                categorical_log_prob(role_logits, actions[:, role])
                for role, role_logits in enumerate(logits)
            ], axis=1)
            # Filled after the rollout with the same frozen critic parameters.
            normalized_values = jnp.zeros((config.num_envs, 2), dtype=jnp.float32)
            values = jnp.zeros_like(normalized_values)
            next_obs, next_env, base_reward, done, info = jax.vmap(self.env.step)(
                jax.random.split(step_key, config.num_envs), env_state, role_order(actions, flip))
            # Reward and event ownership uses this transition's roles, not the
            # newly sampled roles of an automatically reset episode.
            features = role_order(info["features"], flip)
            dense = role_order(info["dense_reward"], flip)
            reward, parts = compute_rewards(features, base_reward, state.weights,
                                            dense, config.shaping_factor)
            task_acc = task_acc + base_reward
            training_acc = training_acc + reward
            transition = Trajectory(
                obs, critic_obs, actions, log_probs,
                normalized_values, values, reward, done, base_reward, features,
                parts["hidden_events"], parts["task"], parts["dense"],
                jnp.where(done, task_acc, 0), jnp.where(done[:, None], training_acc, 0))
            new_flips = jax.random.bernoulli(role_key, shape=flip.shape)
            if not config.random_roles:
                new_flips = jnp.zeros_like(new_flips)
            flip = jnp.where(done, new_flips, flip)
            return (key, next_env, next_obs, flip,
                    jnp.where(done, 0, task_acc), jnp.where(done[:, None], 0, training_acc)), transition

        (key, env_state, obs, flip, task_acc, training_acc), trajectory = jax.lax.scan(
            step, (state.rng, state.env_state, state.observations, state.role_flip,
                   state.episode_task_returns, state.episode_training_returns), None,
            length=config.rollout_length)
        following = state.replace(rng=key, env_state=env_state, observations=obs,
                                  role_flip=flip, episode_task_returns=task_acc,
                                  episode_training_returns=training_acc)
        # All policies and ValueNorm states are constant throughout rollout.
        # HSPAgent supports leading [time, env] dimensions and keeps HIGHEST
        # convolution/matmul precision. Changing the batch shape can still
        # change roundoff; this candidate requires numeric/trajectory checks.
        normalized_values = jnp.stack([
            self.agent.value(policy.parameters(), trajectory.critic_observations[:, :, role])
            for role, policy in enumerate(state.train_states)
        ], axis=-1)
        values = jnp.stack([
            self._raw_values(normalized_values[:, :, role], policy.value_norm)
            for role, policy in enumerate(state.train_states)
        ], axis=-1)
        trajectory = trajectory.replace(normalized_values=normalized_values, values=values)
        critic_obs = centralized_observations(role_order(obs, flip))
        last_values = jnp.stack([
            self._raw_values(self.agent.value(policy.parameters(), critic_obs[:, role]), policy.value_norm)
            for role, policy in enumerate(state.train_states)], axis=1)
        advantages, targets = generalized_advantages(trajectory.rewards, trajectory.values,
                                                     trajectory.dones, last_values,
                                                     config.gamma, config.gae_lambda)
        return following, trajectory, advantages, targets



def build_trainer(agent, environment, config, weights, variant="original"):
    """Build an unchanged trainer or one explicit, isolated execution candidate."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown HSP execution variant: {variant}")
    if variant == "original":
        return S1Trainer(agent, environment, config, weights)
    current = inspect.getsource(S1Trainer._collect_rollout)
    if hashlib.sha256(current.encode()).hexdigest() != ROLLOUT_SOURCE_SHA256:
        raise RuntimeError("Production rollout changed; review this prototype before benchmarking")
    if variant == "deferred_critic":
        return _DeferredCriticTrainer(agent, environment, config, weights)
    factor = int(variant.removeprefix("rollout_unroll"))
    return _RolloutUnrollTrainer(agent, environment, config, weights, rollout_unroll=factor)
