"""LBF rollout/state adaptation of the existing shared-policy FCP PPO.

The inherited _optimize is used without modification. Native signed vector
observations remain float32. Unlike Counter Circuit, a 400-step rollout spans
several 100-step LBF episodes; live episode state is retained between updates.
"""
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp
import optax

from hsp_gpu.population_training import SharedPolicyPopulationTrainer, SharedBatch
from hsp_gpu.training import centralized_observations, generalized_advantages, value_moments


@struct.dataclass
class LBFPopulationState:
    policies: Any
    rngs: Any
    member_updates: Any
    update_count: Any
    environment_steps: Any
    env_states: Any
    observations: Any
    episode_returns: Any


@struct.dataclass
class LBFFCPRollout:
    observations: Any
    actions: Any
    old_log_probs: Any
    normalized_values: Any
    values: Any
    rewards: Any
    dones: Any
    task_rewards: Any
    completed_returns: Any
    completed_food: Any
    completed_success: Any
    new_food: Any
    finite: Any


class LBFFCPTrainer(SharedPolicyPopulationTrainer):
    """Reuse shared initialization/member selection/PPO; adapt only LBF rollout.

The constructor repeats the base's optimizer wiring because its episode==rollout
shape restriction is specific to Overcooked. PPO _optimize and optimizer settings
are unchanged; environment, observation storage and episode metrics differ.
"""
    def __init__(self, agent, environment, config, *, member_seeds, member_target_updates,
                 gradient_microbatch_size=2000):
        config.validate()
        cfg = environment.config
        if (cfg.num_agents != 2 or not cfg.force_coop or not cfg.normalize_reward
                or cfg.penalty != 0 or cfg.team_reward_reduction != "mean"):
            raise ValueError("FCP adaptation requires normalized two-agent forced-cooperation LBF")
        if not member_seeds or len(set(member_seeds)) != len(member_seeds) or member_target_updates < 1:
            raise ValueError("Independent member seeds and a positive per-member budget are required")
        samples = config.steps_per_update * 2
        if (type(gradient_microbatch_size) is not int or gradient_microbatch_size < 1
                or samples % config.num_minibatches
                or (samples // config.num_minibatches) % gradient_microbatch_size):
            raise ValueError("Gradient chunks must partition the unchanged full minibatch")
        self.agent, self.env, self.config = agent, environment, config
        self.method, self.member_seeds = "fcp", tuple(member_seeds)
        self.member_count, self.member_target_updates = len(member_seeds), member_target_updates
        self.alpha, self.shaping_horizon = 0., 100_000_000
        self.microbatch_size, self.gradient_scan_unroll = gradient_microbatch_size, 1
        self.order = jnp.arange(self.member_count, dtype=jnp.int32)
        self.actor_optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=config.adam_epsilon))
        self.critic_optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.critic_learning_rate, eps=config.adam_epsilon))
        self._compiled_initialize = jax.jit(self._initialize)
        self._compiled_update = jax.jit(self._update)

    def _initialize(self):
        base = super()._initialize()
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(base.rngs)
        resets = jax.vmap(lambda key: jax.random.split(key, self.config.num_envs))(keys[:, 1])
        observations, environments = jax.vmap(jax.vmap(self.env.reset))(resets)
        return LBFPopulationState(base.policies, keys[:, 0], base.member_updates, base.update_count,
            base.environment_steps, environments, observations.agents_view,
            jnp.zeros((self.member_count, self.config.num_envs), jnp.float32))

    def _collect(self, state, member, policy):
        cfg = self.config
        env_states = jax.tree.map(lambda value: value[member], state.env_states)

        def step(carry, _):
            key, observations, environments, episode_returns = carry
            key, action_key, env_key = jax.random.split(key, 3)
            output = self.agent.act(policy.parameters(), observations,
                                    centralized_observations(observations), action_key)
            result = jax.vmap(self.env.step_and_reset)(jax.random.split(env_key, cfg.num_envs),
                                                     environments, output.action)
            returns = episode_returns + result.team_reward
            rewards = jnp.broadcast_to(result.team_reward[:, None], (cfg.num_envs, 2))
            row = LBFFCPRollout(observations, output.action, output.log_prob, output.value,
                self._raw(output.value, policy.value_norm), rewards, result.done, result.team_reward,
                jnp.where(result.done, returns, 0.),
                jnp.where(result.done, result.info["num_food_eaten"], 0),
                result.terminated, jnp.sum(result.info["newly_eaten"], axis=-1),
                jnp.all(jnp.isfinite(observations)) & jnp.all(jnp.isfinite(rewards)) &
                ~jnp.any(result.info["invalid_actions"]))
            return (key, result.observation.agents_view, result.state,
                    jnp.where(result.done, 0., returns)), row

        final, trajectory = jax.lax.scan(step, (state.rngs[member], state.observations[member],
            env_states, state.episode_returns[member]), None, length=cfg.rollout_length)
        last = self._raw(self.agent.value(policy.parameters(), centralized_observations(final[1])), policy.value_norm)
        advantages, targets = generalized_advantages(trajectory.rewards, trajectory.values, trajectory.dones,
                                                      last, cfg.gamma, cfg.gae_lambda)
        return final, trajectory, advantages, targets

    def _update(self, state):
        member = self.active_member(state)
        policy = jax.tree.map(lambda value: value[member], state.policies)
        final, trajectory, advantages, targets = self._collect(state, member, policy)
        samples = self.config.steps_per_update * 2
        flatten = lambda value: value.reshape((samples,) + value.shape[3:])
        advantage = advantages.reshape(samples)
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-5)
        batch = SharedBatch(flatten(trajectory.observations), flatten(trajectory.observations[:, :, ::-1]),
            flatten(trajectory.actions), flatten(trajectory.old_log_probs), flatten(trajectory.normalized_values),
            advantage, flatten(targets))
        policy, key, metrics = self._optimize(policy, batch, final[0])
        state = state.replace(
            policies=jax.tree.map(lambda bank, value: bank.at[member].set(value), state.policies, policy),
            rngs=state.rngs.at[member].set(key), member_updates=state.member_updates.at[member].add(1),
            update_count=state.update_count + 1,
            environment_steps=state.environment_steps + self.config.steps_per_update,
            env_states=jax.tree.map(lambda bank, value: bank.at[member].set(value), state.env_states, final[2]),
            observations=state.observations.at[member].set(final[1]),
            episode_returns=state.episode_returns.at[member].set(final[3]))
        episodes = trajectory.dones.sum()
        denominator = jnp.maximum(episodes, 1)
        metrics.update(member_index=member, member_update=state.member_updates[member],
            member_environment_steps=state.member_updates[member] * self.config.steps_per_update,
            global_environment_steps=state.environment_steps, completed_episodes=episodes,
            task_return=trajectory.completed_returns.sum() / denominator,
            success_rate=trajectory.completed_success.sum() / denominator,
            mean_food_collected=trajectory.completed_food.sum() / denominator,
            collection_events=trajectory.new_food.sum(), finite_rollout=jnp.all(trajectory.finite),
            shaping_return=jnp.asarray(0., jnp.float32), population_bonus_mean=jnp.asarray(0., jnp.float32),
            observation_storage_max_error=jnp.asarray(0., jnp.float32),
            value_norm_mean=value_moments(policy.value_norm)[0],
            value_norm_variance=value_moments(policy.value_norm)[1])
        return state, metrics
