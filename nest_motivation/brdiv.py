"""GPU BRDiv population training on the existing two-player environment API.

The objective and single-update MAA2C estimator follow ``uoe-agents/BRDiv``
commit 8c53550e3dc83970f134a2b8a52f46dacc20369b, ``diversity_loss=values``.
Its matrix-replacement advantage has an exact linear form, so constructing a
K-by-K counterfactual critic matrix for every transition is unnecessary.

This is an environment/backend migration, not an original-environment result:
Counter Circuit observations, float32 JAX arithmetic, a configurable rollout
length, and explicitly annealed upstream reward shaping differ from the released
Circular Overcooked configuration. No scripted teammate or PPO loss is used.
"""

from dataclasses import dataclass
import math
from typing import Any, NamedTuple

import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax


UPSTREAM_REPOSITORY = "https://github.com/uoe-agents/BRDiv"
UPSTREAM_COMMIT = "8c53550e3dc83970f134a2b8a52f46dacc20369b"


@dataclass(frozen=True)
class BRDivConfig:
    total_steps: int = 20_000_000
    population_size: int = 2
    num_envs: int = 128
    rollout_length: int = 64
    hidden_size: int = 256
    learning_rate: float = 1e-4
    gamma: float = 0.99
    target_update_rate: float = 0.001
    max_grad_norm: float = 10.0
    sp_weight: float = 2.5
    xp_weight: float = 2.5
    sp_value_weight: float = 2.5
    xp_value_weight: float = 2.5
    entropy_coefficient: float = 0.008
    shaping_coefficient: float = 1.0
    shaping_fraction: float = 0.5
    horizon: int = 400

    @property
    def steps_per_update(self):
        """Actual environment transitions, counting both SP and XP tracks."""
        return self.num_envs * self.rollout_length

    @property
    def num_updates(self):
        return (self.total_steps + self.steps_per_update - 1) // self.steps_per_update

    def validate(self):
        for name in ("total_steps", "population_size", "num_envs", "rollout_length",
                     "hidden_size", "horizon"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.population_size < 2:
            raise ValueError("BRDiv requires at least two population members")
        if self.num_envs < 2 or self.num_envs % 2:
            raise ValueError("num_envs must be even, with nonempty SP and XP tracks")
        if self.horizon != 400:
            raise ValueError("The Counter Circuit experiment uses a 400-step horizon")
        names = ("learning_rate", "gamma", "target_update_rate", "max_grad_norm",
                 "sp_weight", "xp_weight", "sp_value_weight", "xp_value_weight",
                 "entropy_coefficient", "shaping_coefficient", "shaping_fraction")
        if any(not math.isfinite(getattr(self, name)) for name in names):
            raise ValueError("All scalar hyperparameters must be finite")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0:
            raise ValueError("learning_rate and max_grad_norm must be positive")
        if not 0 <= self.gamma <= 1 or not 0 < self.target_update_rate <= 1:
            raise ValueError("gamma must be in [0,1], target_update_rate in (0,1]")
        if not 0 < self.shaping_fraction <= 1:
            raise ValueError("shaping_fraction must be in (0,1]")
        if min(self.sp_weight, self.xp_weight, self.sp_value_weight,
               self.xp_value_weight, self.entropy_coefficient,
               self.shaping_coefficient) < 0:
            raise ValueError("Loss and shaping coefficients cannot be negative")
        if self.sp_value_weight == 0 or self.xp_value_weight == 0:
            raise ValueError("BRDiv requires trained critics for both SP and XP")


def brdiv_objective(matrix, sp_weight=2.5, xp_weight=2.5):
    """Positive objective: w_sp * diagonal_mean + w_xp * (diag_mean-off_mean).

    This is the negative of the released ``diversity_loss_computation`` for
    ``values``. Leading batch dimensions are retained.
    """
    k = matrix.shape[-1]
    if k < 2 or matrix.shape[-2] != k:
        raise ValueError("BRDiv requires square matrices with at least two members")
    diagonal_sum = jnp.trace(matrix, axis1=-2, axis2=-1)
    diagonal_mean = diagonal_sum / k
    off_mean = (jnp.sum(matrix, axis=(-2, -1)) - diagonal_sum) / (k * (k - 1))
    return sp_weight * diagonal_mean + xp_weight * (diagonal_mean - off_mean)


def brdiv_cell_coefficient(pair_ids, population_size, sp_weight=2.5, xp_weight=2.5):
    """Derivative of the positive BRDiv objective w.r.t. a selected matrix cell."""
    if population_size < 2:
        raise ValueError("BRDiv requires at least two population members")
    diagonal = pair_ids[..., 0] == pair_ids[..., 1]
    return jnp.where(diagonal, (sp_weight + xp_weight) / population_size,
                     -xp_weight / (population_size * (population_size - 1)))


def n_step_returns(rewards, dones, bootstrap, gamma):
    """Truncated returns with no bootstrap or return leakage across resets."""
    def backward(next_return, transition):
        reward, done = transition
        current = reward + gamma * (1.0 - done.astype(rewards.dtype)) * next_return
        return current, current

    _, returns = jax.lax.scan(backward, bootstrap, (rewards, dones), reverse=True)
    return jax.lax.stop_gradient(returns)


class Actor(nn.Module):
    hidden_size: int
    action_dim: int

    @nn.compact
    def __call__(self, observations):
        x = jnp.asarray(observations, jnp.float32)
        # The released implementation uses ReLU and orthogonal gain 1 throughout.
        for layer in range(2):
            x = nn.relu(nn.Dense(self.hidden_size, kernel_init=orthogonal(1.0),
                                 bias_init=constant(0), name=f"hidden_{layer}")(x))
        return nn.Dense(self.action_dim, kernel_init=orthogonal(1.0),
                        bias_init=constant(0), name="policy")(x)


class Critic(nn.Module):
    hidden_size: int

    @nn.compact
    def __call__(self, inputs):
        x = jnp.asarray(inputs, jnp.float32)
        for layer in range(2):
            x = nn.relu(nn.Dense(self.hidden_size, kernel_init=orthogonal(1.0),
                                 bias_init=constant(0), name=f"hidden_{layer}")(x))
        return nn.Dense(1, kernel_init=orthogonal(1.0),
                        bias_init=constant(0), name="value")(x)[..., 0]


class BRDivRunner(NamedTuple):
    actor_state: TrainState
    critic_state: TrainState
    target_critic_params: Any
    env_state: Any
    observations: jax.Array
    pair_ids: jax.Array
    episode_returns: jax.Array
    update: jax.Array
    rng: jax.Array


class BRDivTransition(NamedTuple):
    observations: jax.Array
    pair_ids: jax.Array
    actions: jax.Array
    rewards: jax.Array
    dones: jax.Array


def _per_actor_norms(tree):
    squared = [jnp.sum(jnp.square(x), axis=tuple(range(1, x.ndim)))
               for x in jax.tree.leaves(tree)]
    return jnp.sqrt(sum(squared))


def _clip_each_actor(max_norm):
    """Match upstream clipping: each independent actor gets its own norm bound."""
    def update(updates, state, params=None):
        del params
        norms = _per_actor_norms(updates)
        scale = jnp.minimum(1.0, max_norm / (norms + 1e-6))
        clipped = jax.tree.map(
            lambda x: x * scale.reshape((scale.shape[0],) + (1,) * (x.ndim - 1)),
            updates)
        return clipped, state

    return optax.GradientTransformation(lambda _: optax.EmptyState(), update)


class BRDivTrainer:
    """Jitted MAA2C training, with independent actor parameters for all 2K roles."""

    def __init__(self, env, config: BRDivConfig):
        config.validate()
        if jax.default_backend() != "gpu":
            raise RuntimeError("BRDiv training must run through the monitored GPU launcher")
        self.env = env
        self.config = config
        k, n = config.population_size, config.num_envs
        self.obs_size = d = int(np.prod(env.observation_space("agent_0").shape))
        if int(np.prod(env.observation_space("agent_1").shape)) != d:
            raise ValueError("Both player roles must use the same observation shape")
        action_dim = int(env.action_space("agent_0").n)
        if int(env.action_space("agent_1").n) != action_dim:
            raise ValueError("Both player roles must use the same action space")
        self.actor = actor = Actor(config.hidden_size, action_dim)
        self.critic = critic = Critic(config.hidden_size)
        batch_reset, batch_step = jax.vmap(env.reset), jax.vmap(env.step)
        sp_track = jnp.arange(n) < n // 2

        def stack_observations(obs):
            return jnp.stack((obs["agent_0"].reshape(n, d),
                              obs["agent_1"].reshape(n, d)), axis=1)

        def sample_pairs(key):
            first_key, offset_key = jax.random.split(key)
            first = jax.random.randint(first_key, (n,), 0, k)
            different = (first + jax.random.randint(offset_key, (n,), 1, k)) % k
            return jnp.stack((first, jnp.where(sp_track, first, different)), axis=-1)

        def actor_logits(params, observations, pair_ids):
            shape = observations.shape[:-2]
            flat = observations.reshape(-1, 2, d)
            ids = pair_ids.reshape(-1, 2)
            selected = []
            # Apply each network to the whole role batch, then select outputs.
            # Gathering full parameter trees per transition would inflate memory
            # by rollout_length*num_envs; this stays proportional to K instead.
            for role in range(2):
                role_params = jax.tree.map(lambda x: x[role * k:(role + 1) * k], params)
                logits = jax.vmap(actor.apply, in_axes=(0, None))(
                    role_params, flat[:, role, :])
                selected.append(logits[ids[:, role], jnp.arange(flat.shape[0])])
            return jnp.stack(selected, axis=1).reshape(shape + (2, action_dim))

        def critic_inputs(observations, pair_ids):
            shape = observations.shape[:-2]
            role_ids = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float32), shape + (2, 2))
            ids = jax.nn.one_hot(pair_ids, k, dtype=jnp.float32)
            # Upstream appends own population ID and role ID to each role's obs.
            return jnp.concatenate((observations, ids, role_ids), axis=-1).reshape(
                shape + (2 * (d + k + 2),))

        def critic_values(params, observations, pair_ids):
            return critic.apply(params, critic_inputs(observations, pair_ids))

        self.actor_logits = jax.jit(actor_logits)
        self.critic_values = jax.jit(critic_values)
        self.sample_pairs = jax.jit(sample_pairs)

        actor_optimizer = optax.chain(_clip_each_actor(config.max_grad_norm),
                                      optax.adam(config.learning_rate, eps=1e-8))
        critic_optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                                       optax.adam(config.learning_rate, eps=1e-8))

        @jax.jit
        def initialize(key):
            key, actor_key, critic_key, reset_key, pair_key = jax.random.split(key, 5)
            actor_params = jax.vmap(lambda rng: actor.init(rng, jnp.zeros((d,), jnp.float32)))(
                jax.random.split(actor_key, 2 * k))
            critic_params = critic.init(critic_key, jnp.zeros((2 * (d + k + 2),), jnp.float32))
            observations, env_state = batch_reset(jax.random.split(reset_key, n))
            return BRDivRunner(
                TrainState.create(apply_fn=actor.apply, params=actor_params, tx=actor_optimizer),
                TrainState.create(apply_fn=critic.apply, params=critic_params, tx=critic_optimizer),
                critic_params, env_state, stack_observations(observations), sample_pairs(pair_key),
                jnp.zeros(n, jnp.float32), jnp.asarray(0, jnp.int32), key)

        @jax.jit
        def update(runner):
            batch_size = config.steps_per_update
            shaping = config.shaping_coefficient * jnp.maximum(
                0.0, 1.0 - runner.update * batch_size /
                (config.total_steps * config.shaping_fraction))

            def rollout_step(carry, _):
                rng, state, observations, pair_ids, returns = carry
                rng, action_key, step_key, pair_key = jax.random.split(rng, 4)
                logits = actor_logits(runner.actor_state.params, observations, pair_ids)
                actions = jax.random.categorical(action_key, logits).astype(jnp.int32)
                next_obs, next_state, rewards, dones, infos = batch_step(
                    jax.random.split(step_key, n), state,
                    {"agent_0": actions[:, 0], "agent_1": actions[:, 1]})
                done = dones["__all__"]
                sparse = rewards["agent_0"].astype(jnp.float32)
                shaped = (infos["shaped_reward"]["agent_0"] +
                          infos["shaped_reward"]["agent_1"]).astype(jnp.float32)
                returns = returns + sparse
                stats = {
                    "episode_return_sum": jnp.sum(jnp.where(done, returns, 0.0)),
                    "completed_episodes": jnp.sum(done),
                    "sp_episode_return_sum": jnp.sum(jnp.where(done & sp_track, returns, 0.0)),
                    "sp_completed_episodes": jnp.sum(done & sp_track),
                    "xp_episode_return_sum": jnp.sum(jnp.where(done & ~sp_track, returns, 0.0)),
                    "xp_completed_episodes": jnp.sum(done & ~sp_track),
                    "sparse_reward_sum": jnp.sum(sparse),
                    "sp_sparse_reward_sum": jnp.sum(jnp.where(sp_track, sparse, 0.0)),
                    "xp_sparse_reward_sum": jnp.sum(jnp.where(~sp_track, sparse, 0.0)),
                    "shaped_reward_sum": jnp.sum(shaped),
                }
                transition = BRDivTransition(observations, pair_ids, actions,
                                             sparse + shaping * shaped, done)
                next_pairs = jnp.where(done[:, None], sample_pairs(pair_key), pair_ids)
                next_carry = (rng, next_state, stack_observations(next_obs), next_pairs,
                              jnp.where(done, 0.0, returns))
                return next_carry, (transition, stats)

            (rng, env_state, observations, pair_ids, episode_returns), (trajectory, rollout_stats) = (
                jax.lax.scan(rollout_step,
                             (runner.rng, runner.env_state, runner.observations,
                              runner.pair_ids, runner.episode_returns),
                             None, length=config.rollout_length))

            online_bootstrap = critic_values(runner.critic_state.params, observations, pair_ids)
            target_bootstrap = critic_values(runner.target_critic_params, observations, pair_ids)
            actor_returns = n_step_returns(trajectory.rewards, trajectory.dones,
                                           online_bootstrap, config.gamma)
            critic_returns = n_step_returns(trajectory.rewards, trajectory.dones,
                                            target_bootstrap, config.gamma)
            values = critic_values(runner.critic_state.params,
                                    trajectory.observations, trajectory.pair_ids)
            coefficients = brdiv_cell_coefficient(trajectory.pair_ids, k,
                                                  config.sp_weight, config.xp_weight)
            advantages = jax.lax.stop_gradient(coefficients * (actor_returns - values))
            diagonal = trajectory.pair_ids[..., 0] == trajectory.pair_ids[..., 1]

            def group_mean(x, mask):
                return jnp.sum(jnp.where(mask, x, 0.0)) / jnp.sum(mask)

            def actor_loss(params):
                logits = actor_logits(params, trajectory.observations, trajectory.pair_ids)
                log_probs = jax.nn.log_softmax(logits)
                chosen = jnp.take_along_axis(log_probs, trajectory.actions[..., None], axis=-1)[..., 0]
                joint_log_prob = jnp.sum(chosen, axis=-1)
                role_entropy = -jnp.sum(jax.nn.softmax(logits) * log_probs, axis=-1)
                entropy = jnp.sum(role_entropy, axis=-1)
                sp_actor = group_mean(-joint_log_prob * advantages, diagonal)
                xp_actor = group_mean(-joint_log_prob * advantages, ~diagonal)
                sp_entropy = group_mean(entropy, diagonal)
                xp_entropy = group_mean(entropy, ~diagonal)
                entropy_loss = -config.entropy_coefficient * (sp_entropy + xp_entropy)
                total = sp_actor + xp_actor + entropy_loss
                return total, {"actor_loss": total, "sp_actor_loss": sp_actor,
                               "xp_actor_loss": xp_actor, "sp_entropy": sp_entropy,
                               "xp_entropy": xp_entropy, "entropy_loss": entropy_loss}

            def critic_loss(params):
                predicted = critic_values(params, trajectory.observations, trajectory.pair_ids)
                squared = 0.5 * jnp.square(predicted - critic_returns)
                sp_value = group_mean(squared, diagonal)
                xp_value = group_mean(squared, ~diagonal)
                total = config.sp_value_weight * sp_value + config.xp_value_weight * xp_value
                return total, {"critic_loss": total, "sp_critic_loss": sp_value,
                               "xp_critic_loss": xp_value}

            (actor_total, actor_stats), actor_grads = jax.value_and_grad(actor_loss, has_aux=True)(
                runner.actor_state.params)
            (critic_total, critic_stats), critic_grads = jax.value_and_grad(critic_loss, has_aux=True)(
                runner.critic_state.params)
            actor_state = runner.actor_state.apply_gradients(grads=actor_grads)
            critic_state = runner.critic_state.apply_gradients(grads=critic_grads)
            target_params = optax.incremental_update(critic_state.params, runner.target_critic_params,
                                                     config.target_update_rate)
            stats = jax.tree.map(jnp.sum, rollout_stats)
            stats.update(actor_stats)
            stats.update(critic_stats)
            stats.update({
                "loss": actor_total + critic_total,
                "actor_grad_norm_max": jnp.max(_per_actor_norms(actor_grads)),
                "critic_grad_norm": optax.global_norm(critic_grads),
                "sp_brdiv_advantage_mean": group_mean(advantages, diagonal),
                "xp_brdiv_advantage_mean": group_mean(advantages, ~diagonal),
                "shaping_weight": shaping,
                "learning_rate": jnp.asarray(config.learning_rate),
                "environment_steps": (runner.update + 1) * batch_size,
                "sp_environment_steps": (runner.update + 1) * batch_size // 2,
                "xp_environment_steps": (runner.update + 1) * batch_size // 2,
            })
            return BRDivRunner(actor_state, critic_state, target_params, env_state,
                               observations, pair_ids, episode_returns, runner.update + 1, rng), stats

        self.initialize = initialize
        self.update = update
