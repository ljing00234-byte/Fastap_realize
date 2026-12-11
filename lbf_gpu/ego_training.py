"""LBF observation/transition boundary for unchanged frozen-pool recurrent PPO."""
from functools import partial

import jax
import jax.numpy as jnp

from hsp_gpu.ego_training import FrozenPoolEgoTrainer
from .ego_agents import make_critic_observation
from .training import HSPEnvironmentAdapter


class LBFEgoEnvironmentAdapter(HSPEnvironmentAdapter):
    """Native task reward, no hidden utility or dense reward, explicit autoreset."""
    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state, actions):
        result = self.environment.step_and_reset(key, state, actions)
        count = jnp.sum(result.info["newly_eaten"], dtype=jnp.float32)
        info = dict(features=jnp.full((2, 1), count), dense_reward=jnp.zeros((2,), jnp.float32))
        return result.observation.agents_view, result.state, result.team_reward, result.done, info


class LBFFrozenPoolEgoTrainer(FrozenPoolEgoTrainer):
    """Only vector critic composition, task interface and success metric differ."""
    def __init__(self, ego_agent, partner_agent, environment, config, partner_actor_params, **kwargs):
        # For normalized, forced-cooperation LBF with two agents and zero penalty,
        # the native return totals 0.5 (mean reduction) or 1 (sum reduction).
        cfg = environment.config
        if not cfg.normalize_reward or not cfg.force_coop or cfg.penalty != 0 or cfg.num_agents != 2:
            raise ValueError("Ego diagnostic requires normalized two-agent cooperative LBF with zero penalty")
        full_return = .5 if cfg.team_reward_reduction == "mean" else 1.
        if "success_return_threshold" in kwargs:
            raise ValueError("LBF success threshold is derived from the native reward interface")
        super().__init__(ego_agent, partner_agent, LBFEgoEnvironmentAdapter(environment), config,
                         partner_actor_params, success_return_threshold=full_return - 1e-6, **kwargs)

    def _critic_observation(self, observations, partners):
        return make_critic_observation(observations[:, 1], observations[:, 0],
                                       self.partner_policy_ids[partners], ego_id=-1.)
