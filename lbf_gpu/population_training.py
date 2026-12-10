"""Collection-side event adapter for the unchanged HSP Stage 1 learner.

Every population member has the same observation, action and event dimensions.
Utility weights live in RunnerState, so a caller can reuse one compiled trainer
without changing its Python attributes or sharing learned parameters across
independently initialized candidates.
"""
from functools import partial

import jax
import jax.numpy as jnp

from hsp_gpu.training import PPOConfig, S1Trainer
from .population_rewards import SideRewardConfig, collection_side_features, compute_rewards


class HSPPopulationEnvironmentAdapter:
    """Map the clean LBF game to the established HSP rollout interface."""
    def __init__(self, environment):
        if environment.num_agents != 2:
            raise ValueError("HSP Stage 1 population training requires exactly two agents")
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
        features = collection_side_features(state, result.info["final_state"], actions)
        info = dict(features=features, dense_reward=jnp.zeros((2,), dtype=jnp.float32))
        return result.observation.agents_view, result.state, result.team_reward, result.done, info


class LBFPopulationTrainer(S1Trainer):
    """Use the existing PPO/GAE/ValueNorm path with dynamic LBF utilities."""
    def __init__(self, agent, environment, config: PPOConfig, reward_config=None):
        self.reward_config = reward_config or SideRewardConfig()
        if not isinstance(self.reward_config, SideRewardConfig):
            raise TypeError("reward_config must be a SideRewardConfig")
        super().__init__(agent, HSPPopulationEnvironmentAdapter(environment), config,
                         self.reward_config.weights(), reward_fn=compute_rewards,
                         reward_event_count=4)

    def initialize(self, key, weights=None):
        """Start a fresh pair and optionally supply this candidate's utilities.

        Parameters, optimizer state, environment state and RNG are reset by the
        base initializer. Replacing only dynamic weights does not reuse another
        candidate's trained state or change the compiled learner.
        """
        state = super().initialize(key)
        if weights is None:
            return state
        weights = jnp.asarray(weights, dtype=jnp.float32)
        if weights.shape != (2, 5):
            raise ValueError("Population weights must have shape (2, 5)")
        return state.replace(weights=weights)
