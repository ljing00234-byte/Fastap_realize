"""Empirical response to one GPU script; PPO is inherited without changes.

Only partner action generation and its episode carry differ from
FrozenPoolEgoTrainer. Logical role 0 is the script and role 1 is the ego.
The actor receives no script ID; the existing privileged critic uses the
single-partner ID 1. A response trained for a budget is not a proven optimum.
"""
from __future__ import annotations

from typing import Any
from flax import struct
import jax
import jax.numpy as jnp

from .ego_training import FrozenPoolEgoTrainer, EgoRunnerState, EgoTrajectory, episode_assignments
from .training import generalized_advantages, role_order
from .rewards import shaping_coefficient


@struct.dataclass
class ScriptResponseState(EgoRunnerState):
    script_carry: Any
    script_contract_failures: Any


class ScriptResponseTrainer(FrozenPoolEgoTrainer):
    def __init__(self, ego_agent, script_agent, env, config, **kwargs):
        self.script = script_agent
        # Structural placeholder for the inherited one-partner counters and
        # checkpoint contract. This array is never used to select an action.
        placeholder = {"script_token": jnp.zeros((1, 1), jnp.float32)}
        super().__init__(ego_agent, script_agent, env, config, placeholder, **kwargs)

    def _initialize(self, key):
        base = super()._initialize(key)
        rng, script_key = jax.random.split(base.rng)
        script_carry = jax.vmap(self.script.reset)(base.env_state, base.role_flip.astype(jnp.int32),
                                                 jax.random.split(script_key, self.config.num_envs))
        fields = {name: getattr(base, name) for name in base.__dataclass_fields__}
        fields["rng"] = rng
        return ScriptResponseState(**fields, script_carry=script_carry,
                                   script_contract_failures=jnp.int32(0))

    def _collect_rollout(self, state):
        config = self.config

        def step(carry, timestep):
            (key, env_state, physical_obs, flip, partners, actor_h, critic_h, masks,
             task_acc, training_acc, script_h, script_failures) = carry
            key, script_key, ego_key, env_key, partner_key, role_key, reset_key = jax.random.split(key, 7)
            observations = role_order(physical_obs, flip)
            critic_obs = self._critic_observation(observations, partners)
            script_actions, following_script, diagnostics = jax.vmap(self.script.act)(
                env_state, script_h, flip.astype(jnp.int32), jax.random.split(script_key, config.num_envs))
            valid = diagnostics["navigation_valid"] & diagnostics["random_tape_valid"]
            script_failures += jnp.sum(~valid, dtype=jnp.int32)
            output, next_actor_h, next_critic_h = self.agent.act(
                state.train_state.parameters(), observations[:, 1], critic_obs,
                actor_h, critic_h, ego_key, masks)
            actions = jnp.stack([script_actions, output.action], axis=1)
            next_obs, next_env, task_reward, done, info = jax.vmap(self.env.step)(
                jax.random.split(env_key, config.num_envs), env_state, role_order(actions, flip))
            coefficient = shaping_coefficient(config.shaping_factor,
                state.environment_steps+timestep*config.num_envs, self.shaping_horizon)
            dense = role_order(info["dense_reward"], flip)[:, 1]*coefficient
            features = role_order(info["features"], flip)
            reward = task_reward+dense
            task_acc, training_acc = task_acc+task_reward, training_acc+reward
            if self.compact_rollout_observations:
                stored = observations.astype(jnp.uint8)
                error = jnp.max(jnp.abs(observations-stored.astype(observations.dtype)))
                actor_obs = stored[:, 1]
                critic_storage = jnp.concatenate((stored[:, 1], stored[:, 0]), axis=-1)
            else:
                actor_obs, critic_storage, error = observations[:, 1], critic_obs, jnp.float32(0)
            transition = EgoTrajectory(actor_obs, critic_storage, actor_h, critic_h, masks,
                output.action, output.log_prob, output.value,
                self._raw_values(output.value, state.train_state.value_norm), reward,
                done, task_reward, dense, features, partners, 1-flip.astype(jnp.int32),
                jnp.where(done, task_acc, 0.), jnp.where(done, training_acc, 0.), error)
            partners, next_flip = episode_assignments(partners, flip, done, partner_key, role_key,
                                                      self.pool_size, config.random_roles)
            reset_carry = jax.vmap(self.script.reset)(next_env, next_flip.astype(jnp.int32),
                                                     jax.random.split(reset_key, config.num_envs))
            next_script = jax.tree.map(lambda fresh, old: jnp.where(
                done.reshape(done.shape+(1,)*(old.ndim-1)), fresh, old), reset_carry, following_script)
            return (key, next_env, next_obs, next_flip, partners, next_actor_h, next_critic_h,
                    (~done).astype(jnp.float32), jnp.where(done, 0., task_acc),
                    jnp.where(done, 0., training_acc), next_script, script_failures), transition

        carry, trajectory = jax.lax.scan(step,
            (state.rng, state.env_state, state.observations, state.role_flip, state.partner_indices,
             state.actor_hidden, state.critic_hidden, state.rnn_masks, state.episode_task_returns,
             state.episode_training_returns, state.script_carry, state.script_contract_failures),
            jnp.arange(config.rollout_length, dtype=jnp.int32), unroll=2)
        (key, env_state, observations, flip, partners, actor_h, critic_h, masks,
         task_acc, training_acc, script_h, failures) = carry
        following = state.replace(rng=key, env_state=env_state, observations=observations,
            role_flip=flip, partner_indices=partners, actor_hidden=actor_h, critic_hidden=critic_h,
            rnn_masks=masks, episode_task_returns=task_acc, episode_training_returns=training_acc,
            script_carry=script_h, script_contract_failures=failures)
        critic_obs = self._critic_observation(role_order(observations, flip), partners)
        last_value, _ = self.agent.value(state.train_state.parameters(), critic_obs, critic_h, masks)
        advantages, targets = generalized_advantages(trajectory.rewards, trajectory.values,
            trajectory.dones, self._raw_values(last_value, state.train_state.value_norm),
            config.gamma, config.gae_lambda)
        return following, trajectory, advantages, targets

    def _update(self, state):
        previous = state.script_contract_failures
        state, metrics = super()._update(state)
        metrics.update(script_contract_failures=state.script_contract_failures-previous,
                       cumulative_script_contract_failures=state.script_contract_failures)
        return state, metrics
