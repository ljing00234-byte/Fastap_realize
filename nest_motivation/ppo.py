"""Jitted PPO for one learned partner and one fixed scripted teammate.

Every rollout, GAE computation, minibatch update and evaluation rollout stays on
the selected JAX device. Python only schedules compiled updates and writes logs.
The finite 400-step cooking task treats its horizon as terminal (no bootstrap
through the automatic reset). The policy receives JaxMARL's canonical observation,
not the scripted teammate's strategy/style identifier.
"""

from dataclasses import dataclass
import math
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState


@dataclass(frozen=True)
class PPOConfig:
    steps_per_partner: int = 10_000_000
    num_envs: int = 64
    rollout_length: int = 128
    update_epochs: int = 4
    num_minibatches: int = 4
    hidden_size: int = 128
    learning_rate: float = 2.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_grad_norm: float = 0.5
    shaping_coefficient: float = 1.0
    shaping_fraction: float = 0.5
    horizon: int = 400
    eval_batch_size: int = 32

    @property
    def steps_per_update(self):
        return self.num_envs * self.rollout_length

    @property
    def num_updates(self):
        return (self.steps_per_partner + self.steps_per_update - 1) // self.steps_per_update

    def validate(self):
        for name in ("steps_per_partner", "num_envs", "rollout_length", "update_epochs",
                     "num_minibatches", "hidden_size", "horizon", "eval_batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.steps_per_update % self.num_minibatches:
            raise ValueError("num_envs * rollout_length must divide into complete minibatches")
        if self.horizon != 400:
            raise ValueError("This experiment fixes the Counter Circuit horizon to 400")
        if not 0 < self.shaping_fraction <= 1:
            raise ValueError("shaping_fraction must be in (0, 1]")
        for name in ("learning_rate", "gamma", "gae_lambda", "clip_epsilon", "entropy_coefficient",
                     "value_coefficient", "max_grad_norm", "shaping_coefficient", "shaping_fraction"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1]")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0 or self.clip_epsilon <= 0:
            raise ValueError("learning rate, gradient limit and clip epsilon must be positive")
        if min(self.entropy_coefficient, self.value_coefficient, self.shaping_coefficient) < 0:
            raise ValueError("Loss and reward-shaping coefficients cannot be negative")


class ActorCritic(nn.Module):
    hidden_size: int = 128
    action_dim: int = 6

    @nn.compact
    def __call__(self, observations):
        x = jnp.asarray(observations, jnp.float32)
        actor = x
        critic = x
        for layer in range(2):
            actor = nn.tanh(nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)),
                                     bias_init=constant(0), name=f"actor_{layer}")(actor))
            critic = nn.tanh(nn.Dense(self.hidden_size, kernel_init=orthogonal(np.sqrt(2)),
                                      bias_init=constant(0), name=f"critic_{layer}")(critic))
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01),
                          bias_init=constant(0), name="policy")(actor)
        value = nn.Dense(1, kernel_init=orthogonal(1),
                         bias_init=constant(0), name="value")(critic)
        return logits, jnp.squeeze(value, axis=-1)


class RunnerState(NamedTuple):
    train_state: TrainState
    env_state: Any
    observations: jax.Array
    script_ids: jax.Array
    episode_returns: jax.Array
    update: jax.Array
    rng: jax.Array


class Transition(NamedTuple):
    observations: jax.Array
    actions: jax.Array
    log_probs: jax.Array
    values: jax.Array
    rewards: jax.Array
    dones: jax.Array


def sample_script_ids(key, partner_id, count):
    """Specialists use one cell; shared partners use only V1, V2, V3."""
    styles = jax.random.randint(key, (count,), 0, 3)
    shared_ids = (partner_id - 16) * 4 + styles
    return jnp.where(partner_id < 16, jnp.full((count,), partner_id), shared_ids).astype(jnp.int32)


def categorical_log_prob(logits, actions):
    return jnp.take_along_axis(jax.nn.log_softmax(logits), actions[..., None], axis=-1)[..., 0]


def generalized_advantages(trajectory, last_value, gamma, gae_lambda):
    """Stop the bootstrap and eligibility trace on genuine finite-horizon ends."""
    def backward(carry, transition):
        advantage, next_value = carry
        continuation = 1.0 - transition.dones.astype(jnp.float32)
        delta = transition.rewards + gamma * continuation * next_value - transition.values
        advantage = delta + gamma * gae_lambda * continuation * advantage
        return (advantage, transition.values), advantage

    _, advantages = jax.lax.scan(backward, (jnp.zeros_like(last_value), last_value),
                                 trajectory, reverse=True)
    return advantages, advantages + trajectory.values


class PartnerTrainer:
    """Compile once, then vary the partner identifier and parameter tree dynamically."""

    def __init__(self, env, script_policy, config: PPOConfig):
        config.validate()
        self.env = env
        self.config = config
        self.network = ActorCritic(config.hidden_size, int(env.action_space("agent_0").n))
        network = self.network
        n = config.num_envs
        batch_size = config.steps_per_update
        obs_size = int(np.prod(env.observation_space("agent_0").shape))
        batch_reset = jax.vmap(env.reset)
        batch_step = jax.vmap(env.step)
        script_actions = jax.vmap(lambda state, script_id: script_policy(state, script_id, 1))

        def learning_rate(count):
            update = count // (config.num_minibatches * config.update_epochs)
            return config.learning_rate * jnp.maximum(0, 1 - update / config.num_updates)

        optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                                optax.adam(learning_rate, eps=1e-5))

        @jax.jit
        def initialize(key, partner_id):
            key, parameter_key, reset_key, script_key = jax.random.split(key, 4)
            params = network.init(parameter_key, jnp.zeros((obs_size,), jnp.float32))
            train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)
            observations, env_state = batch_reset(jax.random.split(reset_key, n))
            return RunnerState(train_state, env_state, observations["agent_0"].reshape(n, -1),
                               sample_script_ids(script_key, partner_id, n),
                               jnp.zeros(n), jnp.asarray(0, jnp.int32), key)

        @jax.jit
        def update(runner, partner_id):
            shaping = config.shaping_coefficient * jnp.maximum(
                0.0, 1 - (runner.update * batch_size) /
                (config.steps_per_partner * config.shaping_fraction))

            def rollout_step(carry, _):
                ts, state, obs, ids, episode_returns, update_count, key = carry
                key, action_key, step_key, script_key = jax.random.split(key, 4)
                logits, values = network.apply(ts.params, obs)
                actions = jax.random.categorical(action_key, logits).astype(jnp.int32)
                log_probs = categorical_log_prob(logits, actions)
                joint = {"agent_0": actions, "agent_1": script_actions(state, ids)}
                next_obs, next_state, rewards, dones, infos = batch_step(
                    jax.random.split(step_key, n), state, joint)
                done = dones["__all__"]
                sparse = rewards["agent_0"]
                # Only upstream shaping terms, summed across the cooperative team.
                shaped = infos["shaped_reward"]["agent_0"] + infos["shaped_reward"]["agent_1"]
                episode_returns = episode_returns + sparse
                statistics = {
                    "episode_return_sum": jnp.sum(jnp.where(done, episode_returns, 0)),
                    "completed_episodes": jnp.sum(done),
                    "sparse_reward_sum": jnp.sum(sparse),
                    "shaped_reward_sum": jnp.sum(shaped),
                    "ego_shaped_reward_sum": jnp.sum(infos["shaped_reward"]["agent_0"]),
                    "teammate_shaped_reward_sum": jnp.sum(infos["shaped_reward"]["agent_1"]),
                }
                next_ids = jnp.where(done, sample_script_ids(script_key, partner_id, n), ids)
                next_runner = RunnerState(ts, next_state, next_obs["agent_0"].reshape(n, -1),
                                          next_ids, jnp.where(done, 0, episode_returns),
                                          update_count, key)
                transition = Transition(obs, actions, log_probs, values, sparse + shaping * shaped, done)
                return next_runner, (transition, statistics)

            runner, (trajectory, rollout_statistics) = jax.lax.scan(
                rollout_step, runner, None, length=config.rollout_length)
            _, last_value = network.apply(runner.train_state.params, runner.observations)
            advantages, targets = generalized_advantages(trajectory, last_value,
                                                         config.gamma, config.gae_lambda)
            flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]),
                                (trajectory, advantages, targets))

            def epoch(carry, _):
                train_state, key = carry
                key, shuffle_key = jax.random.split(key)
                permutation = jax.random.permutation(shuffle_key, batch_size)
                minibatches = jax.tree.map(
                    lambda x: x[permutation].reshape((config.num_minibatches, -1) + x.shape[1:]), flat)

                def minibatch_step(train_state, data):
                    transitions, advantage, target = data

                    def loss(params):
                        logits, values = network.apply(params, transitions.observations)
                        log_prob = categorical_log_prob(logits, transitions.actions)
                        log_ratio = log_prob - transitions.log_probs
                        ratio = jnp.exp(log_ratio)
                        normalized_advantage = (advantage - jnp.mean(advantage)) / (jnp.std(advantage) + 1e-8)
                        clipped_ratio = jnp.clip(ratio, 1 - config.clip_epsilon, 1 + config.clip_epsilon)
                        actor_loss = -jnp.mean(jnp.minimum(ratio * normalized_advantage,
                                                          clipped_ratio * normalized_advantage))
                        clipped_values = transitions.values + jnp.clip(values - transitions.values,
                                                                      -config.clip_epsilon, config.clip_epsilon)
                        value_loss = 0.5 * jnp.mean(jnp.maximum((values - target) ** 2,
                                                               (clipped_values - target) ** 2))
                        log_probs = jax.nn.log_softmax(logits)
                        entropy = -jnp.mean(jnp.sum(jax.nn.softmax(logits) * log_probs, axis=-1))
                        total = actor_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy
                        return total, {"loss": total, "actor_loss": actor_loss, "value_loss": value_loss,
                                       "entropy": entropy, "approx_kl": jnp.mean((ratio - 1) - log_ratio),
                                       "clip_fraction": jnp.mean(jnp.abs(ratio - 1) > config.clip_epsilon)}

                    (_, statistics), gradients = jax.value_and_grad(loss, has_aux=True)(train_state.params)
                    statistics["grad_norm"] = optax.global_norm(gradients)
                    return train_state.apply_gradients(grads=gradients), statistics

                train_state, statistics = jax.lax.scan(minibatch_step, train_state, minibatches)
                return (train_state, key), statistics

            (train_state, key), losses = jax.lax.scan(epoch, (runner.train_state, runner.rng),
                                                    None, length=config.update_epochs)
            statistics = jax.tree.map(jnp.mean, losses)
            statistics.update(jax.tree.map(jnp.sum, rollout_statistics))
            statistics["shaping_weight"] = shaping
            statistics["learning_rate"] = learning_rate(runner.train_state.step)
            statistics["environment_steps"] = (runner.update + 1) * batch_size
            return runner._replace(train_state=train_state, rng=key, update=runner.update + 1), statistics

        @jax.jit
        def evaluate(params, script_ids, episode_keys):
            count = config.eval_batch_size
            keys = jax.vmap(lambda key: jax.random.split(key, 2))(episode_keys)
            observations, state = batch_reset(keys[:, 0])
            rngs = keys[:, 1]

            def step(carry, _):
                observations, state, rngs, returns = carry
                split_keys = jax.vmap(lambda key: jax.random.split(key, 3))(rngs)
                logits, _ = network.apply(params, observations["agent_0"].reshape(count, -1))
                learned = jax.vmap(jax.random.categorical)(split_keys[:, 1], logits).astype(jnp.int32)
                joint = {"agent_0": learned, "agent_1": script_actions(state, script_ids)}
                observations, state, rewards, _, _ = batch_step(split_keys[:, 2], state, joint)
                return (observations, state, split_keys[:, 0], returns + rewards["agent_0"]), None

            (_, _, _, returns), _ = jax.lax.scan(step, (observations, state, rngs, jnp.zeros(count)),
                                                None, length=config.horizon)
            return returns

        self.initialize = initialize
        self.update = update
        self.evaluate = evaluate

    def evaluate_cells(self, params, cells, episodes=100, seed=1_000_007):
        """Use the same episode keys across policy columns within a script row.

        Different script rows use independent keys (fold_in(script_id)). Padding
        is excluded from estimates. Shared keys provide paired random streams,
        not identical action sequences for policies with different logits.
        """
        if episodes <= 0:
            raise ValueError("episodes must be positive")
        count = self.config.eval_batch_size
        results = {}
        for cell in cells:
            values = []
            base_key = jax.random.fold_in(jax.random.PRNGKey(seed), int(cell))
            for offset in range(0, episodes, count):
                ids = jnp.full((count,), int(cell), jnp.int32)
                indices = jnp.arange(offset, offset + count, dtype=jnp.uint32)
                keys = jax.vmap(lambda index: jax.random.fold_in(base_key, index))(indices)
                batch_returns = self.evaluate(params, ids, keys)
                values.extend(np.asarray(jax.device_get(batch_returns))[: min(count, episodes - offset)].tolist())
            returns = np.asarray(values, dtype=np.float64)
            if not np.isfinite(returns).all():
                raise FloatingPointError("Nonfinite evaluation return")
            results[int(cell)] = {
                "mean": float(returns.mean()),
                "standard_error": float(returns.std(ddof=1) / np.sqrt(episodes)) if episodes > 1 else None,
                "episodes": episodes,
                "returns": values,
            }
        return results
