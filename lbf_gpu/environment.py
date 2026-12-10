"""Functional GPU LBF adapter over the unmodified Jumanji 1.1.0 engine.

All agents' actions are supplied by the caller. There are no policies, partner
samplers, reward shaping, optimizers, implicit role assignments or file IO here.
The default interface does not auto-reset. Use step_and_reset explicitly when
collecting continuous rollouts; it preserves the final transition for bootstrap.
"""
from __future__ import annotations

from functools import partial
from importlib.metadata import version
from typing import Any

from flax import struct
import jax
import jax.numpy as jnp
from jumanji.environments.routing.lbf.env import LevelBasedForaging
from jumanji.environments.routing.lbf.generator import RandomGenerator
from jumanji.environments.routing.lbf.observer import VectorObserver

from .config import LBFConfig


@struct.dataclass
class LBFObservation:
    agents_view: Any       # float32 [agent, 3 * (food + agent)]
    action_mask: Any       # bool [agent, 6]
    step_count: Any        # int32 scalar


@struct.dataclass
class LBFTransition:
    observation: LBFObservation
    state: Any             # Jumanji LBF State, a pytree of GPU arrays
    agent_rewards: Any     # unmodified upstream individual rewards [agent]
    team_reward: Any       # explicit mean or sum of upstream rewards, scalar
    terminated: Any        # all food collected
    truncated: Any         # time limit reached before all food is collected
    info: Any

    @property
    def done(self):
        return self.terminated | self.truncated

    @property
    def discount(self):
        """Bootstrap remains possible on truncation using final_observation."""
        return (~self.terminated).astype(jnp.float32)


class LBFEnvironment:
    """A single stateless game; batch externally with jax.vmap.

    Actions use stable physical-agent order. Valid indices are 0..5; unavailable
    moves follow the upstream collision/boundary rules. Out-of-range indices
    become NOOP and are explicitly reported in info['invalid_actions'].
    Calling step after an episode ends returns an absorbing, zero-reward state.
    """

    action_dim = 6
    action_names = ("NOOP", "UP", "DOWN", "LEFT", "RIGHT", "LOAD")

    def __init__(self, config: LBFConfig | None = None):
        self.config = LBFConfig() if config is None else config
        if not isinstance(self.config, LBFConfig):
            raise TypeError("config must be an LBFConfig")
        if version("jumanji") != "1.1.0":
            raise RuntimeError("This environment contract is pinned to jumanji==1.1.0")
        if jax.default_backend() != "gpu":
            raise RuntimeError("Use the monitored GPU launcher; CPU simulation is disabled")
        cfg = self.config
        self.num_agents, self.horizon = cfg.num_agents, cfg.horizon
        self.obs_shape = (3 * (cfg.num_agents + cfg.num_food),)
        self.state_shape = (4 * (cfg.num_agents + cfg.num_food) + 1,)
        generator = RandomGenerator(grid_size=cfg.grid_size, num_agents=cfg.num_agents,
                                    num_food=cfg.num_food, fov=cfg.fov,
                                    max_agent_level=cfg.max_agent_level, force_coop=cfg.force_coop)
        self.base = LevelBasedForaging(generator=generator, time_limit=cfg.horizon,
                                      grid_observation=False, normalize_reward=cfg.normalize_reward,
                                      penalty=cfg.penalty)
        self._observer = VectorObserver(fov=cfg.fov, grid_size=cfg.grid_size,
                                        num_agents=cfg.num_agents, num_food=cfg.num_food)

    @property
    def spec(self):
        """JSON-compatible static interface description, with no device arrays."""
        return dict(format="lbf-gpu-environment-v1", engine="Jumanji", engine_version="1.1.0",
                    config=self.config.to_dict(), num_agents=self.num_agents,
                    observation_shape=[self.num_agents, *self.obs_shape], observation_dtype="float32",
                    state_shape=list(self.state_shape), action_shape=[self.num_agents],
                    action_dtype="int32", action_dim=self.action_dim, action_names=list(self.action_names),
                    action_mask_shape=[self.num_agents, self.action_dim], coordinates="row, column",
                    global_state_order="agents [row,column,level,loading]; foods [row,column,level,eaten]; step_count",
                    default_auto_reset=False, raw_rewards="Jumanji per-agent rewards; not broadcast team scores",
                    team_reward_reduction=self.config.team_reward_reduction,
                    reward_shaping=False, roles="caller-defined; stable physical-agent order")

    @staticmethod
    def _observation(native):
        return LBFObservation(native.agents_view.astype(jnp.float32),
                              native.action_mask.astype(jnp.bool_),
                              jnp.asarray(native.step_count, jnp.int32))

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        state, timestep = self.base.reset(key)
        return self._observation(timestep.observation), state

    @partial(jax.jit, static_argnums=(0,))
    def observe(self, state):
        return self._observation(self._observer.state_to_observation(state))

    @partial(jax.jit, static_argnums=(0,))
    def action_mask(self, state):
        return self.observe(state).action_mask

    @partial(jax.jit, static_argnums=(0,))
    def global_state(self, state):
        """Privileged state for a caller's critic; never appended to agent views."""
        agents = jnp.concatenate((state.agents.position, state.agents.level[:, None],
                                  state.agents.loading[:, None]), axis=1)
        food = jnp.concatenate((state.food_items.position, state.food_items.level[:, None],
                                state.food_items.eaten[:, None]), axis=1)
        return jnp.concatenate((agents.reshape(-1), food.reshape(-1),
                                jnp.asarray(state.step_count).reshape(1))).astype(jnp.float32)

    def _flags(self, state):
        terminated = jnp.all(state.food_items.eaten)
        return terminated, (state.step_count >= self.horizon) & ~terminated

    def _result(self, before, after, native_observation, rewards, invalid, already_done):
        terminated, truncated = self._flags(after)
        team_reward = rewards.mean() if self.config.team_reward_reduction == "mean" else rewards.sum()
        info = dict(newly_eaten=after.food_items.eaten & ~before.food_items.eaten,
                    num_food_eaten=jnp.sum(after.food_items.eaten, dtype=jnp.int32),
                    percent_eaten=jnp.mean(after.food_items.eaten.astype(jnp.float32)) * 100.,
                    invalid_actions=invalid, stepped_after_done=already_done)
        return LBFTransition(self._observation(native_observation), after,
                             rewards.astype(jnp.float32), jnp.asarray(team_reward, jnp.float32),
                             terminated, truncated, info)

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state, joint_actions):
        """Return the actual transition, including a terminal state without reset.

        `key` is accepted for a uniform functional environment interface. Native
        LBF dynamics are deterministic; only reset and step_and_reset use keys.
        """
        del key
        actions = jnp.asarray(joint_actions)
        if actions.shape != (self.num_agents,):
            raise ValueError(f"joint_actions must have shape ({self.num_agents},)")
        if not jnp.issubdtype(actions.dtype, jnp.integer):
            raise TypeError("joint_actions must contain integers")
        invalid = (actions < 0) | (actions >= self.action_dim)
        actions = jnp.where(invalid, 0, actions).astype(jnp.int32)
        terminated, truncated = self._flags(state)
        already_done = terminated | truncated

        def advance(_):
            after, timestep = self.base.step(state, actions)
            return after, timestep.observation, timestep.reward

        def absorb(_):
            return state, self._observer.state_to_observation(state), jnp.zeros(self.num_agents, jnp.float32)

        after, observation, rewards = jax.lax.cond(already_done, absorb, advance, operand=None)
        return self._result(state, after, observation, rewards, invalid, already_done)

    @partial(jax.jit, static_argnums=(0,))
    def step_and_reset(self, key, state, joint_actions):
        """Explicit auto-reset; rewards/flags/info describe the completed episode.

        info['final_observation'] and info['final_state'] always hold the actual
        post-action transition, even when the public observation/state is reset.
        At truncation, bootstrap from final_observation, never the reset board.
        """
        transition_key, reset_key = jax.random.split(key)
        result = self.step(transition_key, state, joint_actions)
        observation, following = jax.lax.cond(result.done, lambda _: self.reset(reset_key),
                                             lambda _: (result.observation, result.state), operand=None)
        info = {**result.info, "final_observation": result.observation, "final_state": result.state}
        return result.replace(observation=observation, state=following, info=info)
