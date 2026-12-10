"""Stage-one HSP PPO training, decoupled from the policy and game implementation.

This is a JAX port of the author's separated-policy MAPPO update, not a wrapper
around their PyTorch trainer. One instance trains one biased/adaptive pair.
The environment and agent are injected; neither optimizer logic nor checkpoint
I/O belongs in the agent. A call to ``update`` performs one complete GPU update
so callers can write progress/checkpoints without recompiling the whole run.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp
import optax

from .rewards import compute_rewards
from .contracts import Agent, Environment


@dataclass(frozen=True)
class PPOConfig:
    num_envs: int = 100
    rollout_length: int = 400
    update_epochs: int = 15
    num_minibatches: int = 1
    learning_rate: float = 5e-4
    critic_learning_rate: float = 5e-4
    adam_epsilon: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 1.0
    max_grad_norm: float = 10.0
    huber_delta: float = 10.0
    use_value_norm: bool = True
    use_huber_loss: bool = True
    clip_value_loss: bool = True
    random_roles: bool = True
    shaping_factor: float = 1.0
    value_norm_beta: float = 0.99999
    value_norm_epsilon: float = 1e-5
    value_norm_variance_floor: float = 1e-2

    @property
    def steps_per_update(self):
        """Joint environment transitions, not twice-counted player transitions."""
        return self.num_envs * self.rollout_length

    def validate(self):
        for name in ("num_envs", "rollout_length", "update_epochs", "num_minibatches"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.steps_per_update % self.num_minibatches:
            raise ValueError("rollout_length * num_envs must divide into complete minibatches")
        positive = ("learning_rate", "critic_learning_rate", "adam_epsilon", "clip_epsilon",
                    "max_grad_norm", "huber_delta", "value_norm_epsilon", "value_norm_variance_floor")
        for name in positive:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gamma", "gae_lambda", "value_norm_beta"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.value_norm_beta == 1:
            raise ValueError("value_norm_beta must be less than one")
        for name in ("entropy_coefficient", "value_coefficient", "shaping_factor"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@struct.dataclass
class ValueNormState:
    """Debiased exponential moments, matching HSP's ValueNorm defaults."""
    mean: Any
    mean_square: Any
    debias: Any

    @classmethod
    def empty(cls):
        return cls(*(jnp.asarray(0.0, jnp.float32) for _ in range(3)))


def value_moments(state, epsilon=1e-5, variance_floor=1e-2):
    denominator = jnp.maximum(state.debias, epsilon)
    mean = state.mean / denominator
    variance = jnp.maximum(state.mean_square / denominator - mean**2, variance_floor)
    return mean, variance


def update_value_norm(state, targets, beta=0.99999):
    """One update per PPO minibatch, including repeated PPO epochs."""
    targets = jax.lax.stop_gradient(jnp.asarray(targets, jnp.float32))
    return ValueNormState(
        beta * state.mean + (1.0 - beta) * targets.mean(),
        beta * state.mean_square + (1.0 - beta) * jnp.square(targets).mean(),
        beta * state.debias + (1.0 - beta),
    )


def normalize_values(values, state, epsilon=1e-5, variance_floor=1e-2):
    mean, variance = value_moments(state, epsilon, variance_floor)
    return (values - mean) / jnp.sqrt(variance)


def denormalize_values(values, state, epsilon=1e-5, variance_floor=1e-2):
    mean, variance = value_moments(state, epsilon, variance_floor)
    return values * jnp.sqrt(variance) + mean


def generalized_advantages(rewards, values, dones, last_value, gamma=0.99, gae_lambda=0.95):
    """GAE with genuine episode-end masks; rollout cuts still bootstrap.

    ``values`` and ``last_value`` are unnormalized task/hidden-reward values.
    ``dones[t]`` describes the transition at t, before the environment reset.
    """
    while dones.ndim < rewards.ndim:
        dones = dones[..., None]
    dones = jnp.broadcast_to(dones, rewards.shape)

    def backward(carry, data):
        next_advantage, next_value = carry
        reward, value, done = data
        continuation = 1.0 - done.astype(jnp.float32)
        delta = reward + gamma * continuation * next_value - value
        advantage = delta + gamma * gae_lambda * continuation * next_advantage
        return (advantage, value), advantage

    _, advantages = jax.lax.scan(
        backward, (jnp.zeros_like(last_value), last_value), (rewards, values, dones), reverse=True)
    return advantages, advantages + values


def role_order(array, role_flip):
    """Swap the physical-player axis into logical [biased, adaptive] order.

    The permutation is its own inverse, so this also converts logical actions
    back to physical actions. It operates on [env, 2, ...] arrays.
    """
    indices = jnp.stack([role_flip.astype(jnp.int32), 1 - role_flip.astype(jnp.int32)], axis=-1)
    return jax.vmap(lambda item, order: item[order])(array, indices)


def centralized_observations(role_observations):
    """For each role, concatenate own then teammate features on channels."""
    return jnp.concatenate([role_observations, role_observations[:, ::-1]], axis=-1)


@struct.dataclass
class PolicyTrainState:
    actor_params: Any
    critic_params: Any
    actor_opt_state: Any
    critic_opt_state: Any
    value_norm: ValueNormState

    def parameters(self):
        return {"actor": self.actor_params, "critic": self.critic_params}


@struct.dataclass
class RunnerState:
    train_states: tuple
    env_state: Any
    observations: Any
    role_flip: Any
    rng: Any
    update_count: Any
    environment_steps: Any
    episode_task_returns: Any
    episode_training_returns: Any
    weights: Any


@struct.dataclass
class Trajectory:
    observations: Any
    critic_observations: Any
    actions: Any
    log_probs: Any
    normalized_values: Any
    values: Any
    rewards: Any
    dones: Any
    base_rewards: Any
    features: Any
    hidden_events: Any
    task_components: Any
    dense_components: Any
    completed_task_returns: Any
    completed_training_returns: Any


@struct.dataclass
class TrainingBatch:
    observations: Any
    critic_observations: Any
    actions: Any
    old_log_probs: Any
    old_normalized_values: Any
    advantages: Any
    targets: Any


class S1Trainer:
    """Train one independent biased/response pair; no filesystem side effects."""

    def __init__(self, agent: Agent, env: Environment, config: PPOConfig, weights,
                 *, reward_fn=compute_rewards, reward_event_count=13):
        config.validate()
        self.agent, self.env, self.config = agent, env, config
        self.weights = jnp.asarray(weights, jnp.float32)
        if self.weights.shape != (2, reward_event_count + 1):
            raise ValueError(f"Stage-one hidden utility weights must have shape (2, {reward_event_count + 1})")
        # Only task event composition is injected. The default Overcooked
        # rewards and every PPO/GAE/ValueNorm/update operation remain unchanged.
        self.reward_fn = reward_fn
        self.actor_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=config.adam_epsilon))
        self.critic_optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.critic_learning_rate, eps=config.adam_epsilon))
        self._compiled_update = jax.jit(self._update)
        self._compiled_initialize = jax.jit(self._initialize)

    def parameters(self, state):
        """Return inference-only policy trees, without optimizer or environment."""
        return tuple(policy.parameters() for policy in state.train_states)

    def initialize(self, key):
        return self._compiled_initialize(key)

    def update(self, state):
        return self._compiled_update(state)

    def _initialize(self, key):
        key, reset_key, role_key, agent0_key, agent1_key = jax.random.split(key, 5)
        observations, env_state = jax.vmap(self.env.reset)(
            jax.random.split(reset_key, self.config.num_envs))
        policies = []
        for policy_key in (agent0_key, agent1_key):
            params = self.agent.init(policy_key)
            policies.append(PolicyTrainState(
                params["actor"], params["critic"],
                self.actor_optimizer.init(params["actor"]),
                self.critic_optimizer.init(params["critic"]), ValueNormState.empty()))
        flips = jax.random.bernoulli(role_key, shape=(self.config.num_envs,))
        if not self.config.random_roles:
            flips = jnp.zeros_like(flips)
        return RunnerState(
            tuple(policies), env_state, observations, flips, key,
            jnp.asarray(0, jnp.int32), jnp.asarray(0, jnp.int32),
            jnp.zeros((self.config.num_envs,), jnp.float32),
            jnp.zeros((self.config.num_envs, 2), jnp.float32), self.weights)

    def _raw_values(self, normalized, norm):
        if not self.config.use_value_norm:
            return normalized
        return denormalize_values(normalized, norm, self.config.value_norm_epsilon,
                                  self.config.value_norm_variance_floor)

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
            reward, parts = self.reward_fn(features, base_reward, state.weights,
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
            length=config.rollout_length, unroll=2)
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

    def _optimize_policy(self, policy, batch, key):
        config = self.config
        samples = config.steps_per_update
        minibatch_size = samples // config.num_minibatches

        def minibatch_step(current, data):
            norm = current.value_norm
            if config.use_value_norm:
                norm = update_value_norm(norm, data.targets, config.value_norm_beta)
                value_targets = normalize_values(data.targets, norm, config.value_norm_epsilon,
                                                  config.value_norm_variance_floor)
            else:
                value_targets = data.targets

            def actor_loss(actor_params):
                output = self.agent.evaluate_actions(
                    {"actor": actor_params, "critic": current.critic_params},
                    data.observations, data.critic_observations, data.actions)
                log_ratio = output.log_prob - data.old_log_probs
                ratio = jnp.exp(log_ratio)
                surrogate = jnp.minimum(ratio * data.advantages,
                                        jnp.clip(ratio, 1-config.clip_epsilon, 1+config.clip_epsilon) * data.advantages)
                pg_loss = -surrogate.mean()
                entropy = output.entropy.mean()
                return pg_loss - config.entropy_coefficient * entropy, (
                    pg_loss, entropy, ((ratio - 1) - log_ratio).mean(),
                    (jnp.abs(ratio - 1) > config.clip_epsilon).mean())

            def critic_loss(critic_params):
                predicted = self.agent.value({"actor": current.actor_params, "critic": critic_params},
                                              data.critic_observations)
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

            (_, (pg_loss, entropy, approx_kl, clip_fraction)), actor_grads = jax.value_and_grad(
                actor_loss, has_aux=True)(current.actor_params)
            (_, value_loss), critic_grads = jax.value_and_grad(critic_loss, has_aux=True)(current.critic_params)
            actor_norm, critic_norm = optax.global_norm(actor_grads), optax.global_norm(critic_grads)
            actor_updates, actor_opt_state = self.actor_optimizer.update(
                actor_grads, current.actor_opt_state, current.actor_params)
            critic_updates, critic_opt_state = self.critic_optimizer.update(
                critic_grads, current.critic_opt_state, current.critic_params)
            current = current.replace(
                actor_params=optax.apply_updates(current.actor_params, actor_updates),
                critic_params=optax.apply_updates(current.critic_params, critic_updates),
                actor_opt_state=actor_opt_state, critic_opt_state=critic_opt_state, value_norm=norm)
            return current, {"policy_loss": pg_loss, "value_loss": value_loss, "entropy": entropy,
                             "approx_kl": approx_kl, "clip_fraction": clip_fraction,
                             "actor_grad_norm": actor_norm, "critic_grad_norm": critic_norm}

        def epoch_step(carry, _):
            current, key = carry
            key, permutation_key = jax.random.split(key)
            order = jax.random.permutation(permutation_key, samples)
            minibatches = jax.tree.map(
                lambda data: data[order].reshape((config.num_minibatches, minibatch_size) + data.shape[1:]), batch)
            current, metrics = jax.lax.scan(minibatch_step, current, minibatches)
            return (current, key), metrics

        (policy, _), metrics = jax.lax.scan(epoch_step, (policy, key), None, length=config.update_epochs)
        return policy, jax.tree.map(lambda values: values.mean(), metrics)

    def _update(self, state):
        config = self.config
        state, trajectory, advantages, targets = self._collect_rollout(state)
        key, key0, key1 = jax.random.split(state.rng, 3)
        policies, policy_metrics = [], []
        for role, policy_key in enumerate((key0, key1)):
            role_advantage = advantages[:, :, role].reshape(-1)
            # Official separated MAPPO standardizes the whole role buffer once,
            # not independently inside each shuffled minibatch.
            role_advantage = (role_advantage - role_advantage.mean()) / (role_advantage.std() + 1e-5)
            flatten = lambda data: data[:, :, role].reshape((config.steps_per_update,) + data.shape[3:])
            batch = TrainingBatch(
                flatten(trajectory.observations), flatten(trajectory.critic_observations),
                flatten(trajectory.actions), flatten(trajectory.log_probs),
                flatten(trajectory.normalized_values), role_advantage, flatten(targets))
            policy, metrics = self._optimize_policy(state.train_states[role], batch, policy_key)
            policies.append(policy)
            policy_metrics.append(metrics)
        state = state.replace(train_states=tuple(policies), rng=key,
                              update_count=state.update_count + 1,
                              environment_steps=state.environment_steps + config.steps_per_update)
        episodes = trajectory.dones.sum()
        metrics = {name: jnp.stack([item[name] for item in policy_metrics]) for name in policy_metrics[0]}
        metrics.update(
            update_count=state.update_count, environment_steps=state.environment_steps,
            completed_episodes=episodes,
            completed_episode_task_return_mean=trajectory.completed_task_returns.sum() / jnp.maximum(episodes, 1),
            completed_episode_training_return_mean=trajectory.completed_training_returns.sum(axis=(0, 1)) / jnp.maximum(episodes, 1),
            task_reward_mean=trajectory.base_rewards.mean(),
            training_reward_mean=trajectory.rewards.mean(axis=(0, 1)),
            hidden_event_reward_mean=trajectory.hidden_events.mean(axis=(0, 1)),
            task_component_mean=trajectory.task_components.mean(axis=(0, 1)),
            dense_reward_mean=trajectory.dense_components.mean(axis=(0, 1)),
            feature_counts=trajectory.features.sum(axis=(0, 1)),
            advantage_mean=advantages.mean(axis=(0, 1)),
            advantage_std=advantages.std(axis=(0, 1)),
            value_norm_mean=jnp.stack([value_moments(p.value_norm, config.value_norm_epsilon,
                                                    config.value_norm_variance_floor)[0] for p in policies]),
            value_norm_variance=jnp.stack([value_moments(p.value_norm, config.value_norm_epsilon,
                                                        config.value_norm_variance_floor)[1] for p in policies]),
        )
        return state, metrics
