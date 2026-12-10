"""Independent MLP actor/critic interfaces for vector observations.

This module owns no game, reward function, optimizer, training loop or files.
The caller supplies actor inputs, centralized critic inputs and action masks.
The default architecture ports the official HSP MLPBase/MLPLayer vector-input
path: feature LayerNorm, then two Dense/ReLU/LayerNorm blocks (layer_N=1).
Weights use independent JAX initialization; this is not a PyTorch weight loader
or a claim of bitwise equivalence with the official implementation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, NamedTuple

from flax import linen as nn
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class AgentConfig:
    hidden_sizes: tuple[int, ...] = (64, 64)
    input_scale: float = 1.0
    activation: str = "relu"
    layer_norm_epsilon: float = 1e-5
    feature_normalization: bool = True

    def __post_init__(self):
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        if not self.hidden_sizes or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0
                                        for x in self.hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")
        if isinstance(self.input_scale, bool) or not math.isfinite(self.input_scale) or self.input_scale <= 0:
            raise ValueError("input_scale must be finite and positive")
        if self.activation not in ("relu", "tanh"):
            raise ValueError("activation must be relu or tanh")
        if not math.isfinite(self.layer_norm_epsilon) or self.layer_norm_epsilon <= 0:
            raise ValueError("layer_norm_epsilon must be finite and positive")
        if not isinstance(self.feature_normalization, bool):
            raise ValueError("feature_normalization must be boolean")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["hidden_sizes"] = list(self.hidden_sizes)
        return result

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AgentConfig":
        return cls(**dict(values))


class ActionOutput(NamedTuple):
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    entropy: jax.Array


class EvaluationOutput(NamedTuple):
    log_prob: jax.Array
    entropy: jax.Array
    value: jax.Array


class _MLPHead(nn.Module):
    config: AgentConfig
    outputs: int
    output_gain: float

    @nn.compact
    def __call__(self, observations):
        x = jnp.asarray(observations, dtype=jnp.float32) / self.config.input_scale
        if self.config.feature_normalization:
            x = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon, name="feature_norm")(x)
        gain = 5 / 3 if self.config.activation == "tanh" else math.sqrt(2)
        for index, width in enumerate(self.config.hidden_sizes):
            x = nn.Dense(width, kernel_init=nn.initializers.orthogonal(gain),
                         bias_init=nn.initializers.zeros, precision=jax.lax.Precision.HIGHEST,
                         name=f"dense_{index}")(x)
            x = nn.relu(x) if self.config.activation == "relu" else nn.tanh(x)
            x = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon, name=f"norm_{index}")(x)
        return nn.Dense(self.outputs, kernel_init=nn.initializers.orthogonal(self.output_gain),
                        bias_init=nn.initializers.zeros, precision=jax.lax.Precision.HIGHEST,
                        name="head")(x)


def categorical_log_prob(logits, actions):
    actions = jnp.asarray(actions, dtype=jnp.int32)
    if actions.shape != logits.shape[:-1]:
        raise ValueError(f"Action shape {actions.shape} does not match logits {logits.shape}")
    return jnp.take_along_axis(jax.nn.log_softmax(logits), actions[..., None], axis=-1)[..., 0]


def categorical_entropy(logits):
    log_probs = jax.nn.log_softmax(logits)
    # Replacing -inf before multiplication also keeps the gradient finite for
    # callers passing true -inf masks rather than the finite mask used below.
    finite_log_probs = jnp.where(jnp.isfinite(log_probs), log_probs, 0.)
    return -jnp.sum(jnp.exp(log_probs) * finite_log_probs, axis=-1)


class LBFAgent:
    """Stateless policy; all leading input dimensions are retained.

    Actor and critic parameters are independent and owned by the caller.
    An all-false mask becomes NOOP-only (action 0), so its distribution remains
    defined under JIT. Normal masks are used in both rollout and PPO replay.
    """

    def __init__(self, config: AgentConfig, observation_dim: int = 15,
                 critic_dim: int = 30, action_dim: int = 6):
        if not isinstance(config, AgentConfig):
            raise TypeError("config must be an AgentConfig")
        for name, value in (("observation_dim", observation_dim), ("critic_dim", critic_dim),
                            ("action_dim", action_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.config = config
        self.observation_dim = observation_dim
        self.critic_dim = critic_dim
        self.action_dim = action_dim
        self.actor = _MLPHead(config, action_dim, 0.01)
        self.critic = _MLPHead(config, 1, 1.0)

    def init(self, key):
        actor_key, critic_key = jax.random.split(key)
        return {"actor": self.actor.init(actor_key, jnp.zeros((1, self.observation_dim), jnp.float32))["params"],
                "critic": self.critic.init(critic_key, jnp.zeros((1, self.critic_dim), jnp.float32))["params"]}

    @staticmethod
    def _check_shape(observations, expected, label):
        if observations.ndim < 1 or observations.shape[-1] != expected:
            raise ValueError(f"{label} must end in dimension {expected}, got {observations.shape}")

    def policy(self, params, obs, available_actions=None):
        self._check_shape(obs, self.observation_dim, "Actor observations")
        logits = self.actor.apply({"params": params["actor"]}, obs)
        if available_actions is not None:
            allowed = jnp.broadcast_to(jnp.asarray(available_actions, jnp.bool_), logits.shape)
            fallback = jax.nn.one_hot(0, self.action_dim, dtype=jnp.bool_)
            allowed = jnp.where(jnp.any(allowed, axis=-1, keepdims=True), allowed, fallback)
            logits = jnp.where(allowed, logits, jnp.finfo(logits.dtype).min)
        return logits

    def value(self, params, critic_obs):
        self._check_shape(critic_obs, self.critic_dim, "Critic observations")
        return self.critic.apply({"params": params["critic"]}, critic_obs)[..., 0]

    def act(self, params, obs, critic_obs, key, deterministic=False, available_actions=None):
        logits = self.policy(params, obs, available_actions)
        sampled = jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)
        actions = jnp.where(deterministic, jnp.argmax(logits, axis=-1).astype(jnp.int32), sampled)
        return ActionOutput(actions, categorical_log_prob(logits, actions),
                            self.value(params, critic_obs), categorical_entropy(logits))

    def evaluate_actions(self, params, obs, critic_obs, actions, available_actions=None):
        logits = self.policy(params, obs, available_actions)
        return EvaluationOutput(categorical_log_prob(logits, actions), categorical_entropy(logits),
                                self.value(params, critic_obs))
