"""LBF boundary for the existing HSP Stage 1 trainer.

The learner is the same S1Trainer used by the Overcooked HSP GPU port:
independent biased/adaptive actors and centralized critics, role randomization,
rollout, GAE, PPO clipping, Huber/value clipping, ValueNorm, Adam and gradient
clipping. This module changes only the environment and reward interfaces.
No PPO implementation is copied and no alternative training loop is introduced.
"""
from functools import partial

import jax
import jax.numpy as jnp

from hsp_gpu.training import PPOConfig, S1Trainer
from .rewards import RewardConfig, collection_features, compute_rewards


class HSPEnvironmentAdapter:
    """Explicit legacy rollout interface; the clean native LBF API is untouched.

The HSP learner treats episode ends (including the LBF finite horizon) as
terminal for GAE, exactly as in its Overcooked path. There is no bootstrap
from an automatically reset board. All six discrete actions are sampled;
wall/collision actions follow native LBF dynamics, without action masking.
"""
    def __init__(self, environment):
        if environment.num_agents != 2:
            raise ValueError("HSP Stage 1 requires exactly two agents")
        self.environment = environment
        self.obs_shape = environment.obs_shape
        self.action_dim = environment.action_dim
        self.horizon = environment.horizon

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        observation, state = self.environment.reset(key)
        return observation.agents_view, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state, actions):
        result = self.environment.step_and_reset(key, state, actions)
        features = collection_features(state, result.info["final_state"],
                                       self.environment.config.grid_size)
        info = dict(features=features, dense_reward=jnp.zeros((2,), jnp.float32))
        return result.observation.agents_view, result.state, result.team_reward, result.done, info


class LBFS1Trainer(S1Trainer):
    """Inject LBF observations and utility events into the unchanged HSP learner."""
    def __init__(self, agent, environment, config: PPOConfig, reward_config=None):
        self.reward_config = reward_config or RewardConfig()
        super().__init__(agent, HSPEnvironmentAdapter(environment), config,
                         self.reward_config.weights(), reward_fn=compute_rewards,
                         reward_event_count=1)
