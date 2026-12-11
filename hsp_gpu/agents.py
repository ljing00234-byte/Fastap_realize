"""Pure JAX/Flax actors and centralized critics for the HSP S1 GPU port.

The architecture follows the pinned author's ``random3.sh``, ``CNNBase`` and
``R_Actor/R_Critic``: three padded convolutions, three dense/LayerNorm blocks,
and separate actor and critic parameters. This is a port, not a PyTorch weight
loader or a claim of bitwise equivalence. The S1 shell flag disables recurrence.
Convolution and dense products explicitly request HIGHEST precision: CUDA's
reduced-precision defaults can otherwise change action log probabilities when
the same observation is replayed in a differently sized PPO minibatch.

No environment, reward, optimizer, checkpoint I/O, or training-loop dependency
belongs here. Input observations are the native JaxMARL features, normally 0/1;
the author's wrapper multiplication by 255 followed by CNN division by 255 is
therefore not repeated. The centralized critic receives the concatenation of
the two players' feature channels, ordered by the caller.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, NamedTuple

from flax import linen as nn
import jax
import jax.numpy as jnp
from .deterministic_conv import deterministic_conv_general_dilated


@dataclass(frozen=True)
class AgentConfig:
    hidden_size: int = 64
    conv_features: tuple[int, ...] = (32, 64, 32)
    activation: str = "relu"
    policy_gain: float = 0.01
    layer_norm_epsilon: float = 1e-5
    observation_scale: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "conv_features", tuple(self.conv_features))
        if isinstance(self.hidden_size, bool) or not isinstance(self.hidden_size, int) or self.hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not self.conv_features or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in self.conv_features):
            raise ValueError("conv_features must contain positive integers")
        if self.activation not in ("relu", "tanh", "leaky_relu", "elu"):
            raise ValueError("Unsupported activation")
        for name in ("policy_gain", "layer_norm_epsilon", "observation_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["conv_features"] = list(self.conv_features)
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


def _activation(name: str, x: jax.Array) -> jax.Array:
    if name == "relu":
        return nn.relu(x)
    if name == "tanh":
        return nn.tanh(x)
    if name == "leaky_relu":
        return nn.leaky_relu(x, negative_slope=0.01)
    return nn.elu(x)


class _CNNHead(nn.Module):
    config: AgentConfig
    outputs: int
    output_gain: float

    @nn.compact
    def __call__(self, observations):
        x = jnp.asarray(observations, dtype=jnp.float32) / self.config.observation_scale
        leading_shape = x.shape[:-3]
        x = x.reshape((-1,) + x.shape[-3:])
        gain = 5 / 3 if self.config.activation == "tanh" else math.sqrt(2)
        if self.config.activation in ("leaky_relu", "elu"):
            gain = math.sqrt(2 / (1 + 0.01**2))
        kernel_init = nn.initializers.orthogonal(gain)
        for index, features in enumerate(self.config.conv_features):
            x = nn.Conv(features, (3, 3), strides=(1, 1), padding=((1, 1), (1, 1)),
                        kernel_init=kernel_init, bias_init=nn.initializers.zeros,
                        precision=jax.lax.Precision.HIGHEST,
                        conv_general_dilated=deterministic_conv_general_dilated,
                        name=f"conv_{index}")(x)
            x = _activation(self.config.activation, x)
        # Match the author's NCHW flatten ordering after the NHWC convolutions.
        x = jnp.transpose(x, (0, 3, 1, 2)).reshape((x.shape[0], -1))
        widths = ((2048, self.config.hidden_size) if x.shape[-1] > 20000
                  else (self.config.hidden_size,) * 3)
        for index, width in enumerate(widths):
            x = nn.Dense(width, kernel_init=kernel_init, bias_init=nn.initializers.zeros,
                         precision=jax.lax.Precision.HIGHEST,
                         name=f"dense_{index}")(x)
            x = _activation(self.config.activation, x)
            x = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon, name=f"norm_{index}")(x)
        x = nn.Dense(self.outputs, kernel_init=nn.initializers.orthogonal(self.output_gain),
                     bias_init=nn.initializers.zeros, precision=jax.lax.Precision.HIGHEST,
                     name="head")(x)
        return x.reshape(leading_shape + (self.outputs,))


def categorical_log_prob(logits, actions):
    actions = jnp.asarray(actions, dtype=jnp.int32)
    if actions.shape != logits.shape[:-1]:
        raise ValueError(f"Action shape {actions.shape} does not match logits {logits.shape}")
    # Avoid the observed incorrect gather/scatter derivative for [T, 1, A]
    # on this pinned GPU backend. This selects the identical log-softmax entry
    # with an elementwise mask; where also avoids 0 * -inf for masked actions.
    selected = jax.nn.one_hot(actions, logits.shape[-1], dtype=jnp.bool_)
    value = jnp.where(selected, jax.nn.log_softmax(logits), 0.).sum(axis=-1)
    valid = (actions >= 0) & (actions < logits.shape[-1])
    return jnp.where(valid, value, jnp.nan)


def categorical_entropy(logits):
    log_probs = jax.nn.log_softmax(logits)
    probabilities = jnp.exp(log_probs)
    return -jnp.sum(jnp.where(probabilities > 0, probabilities * log_probs, 0.0), axis=-1)


class HSPAgent:
    """Stateless policy interface; parameter ownership belongs to its caller.

    Shapes are ``(..., height, width, channels)`` for observations and twice
    those channels for critic observations. All leading dimensions are retained.
    An all-false action mask is explicitly treated as STAY-only (index 4, or the
    last action for an action space smaller than five); this avoids undefined
    distributions inside JIT. Unmasked Overcooked uses all six actions.
    """

    def __init__(self, config: AgentConfig, observation_shape, action_dim: int = 6):
        self.config = config
        self.observation_shape = tuple(observation_shape)
        if len(self.observation_shape) != 3 or any(not isinstance(x, int) or x <= 0 for x in self.observation_shape):
            raise ValueError("observation_shape must contain three positive integers")
        if isinstance(action_dim, bool) or not isinstance(action_dim, int) or action_dim < 1:
            raise ValueError("action_dim must be a positive integer")
        self.action_dim = action_dim
        self.critic_observation_shape = self.observation_shape[:-1] + (2 * self.observation_shape[-1],)
        self.actor = _CNNHead(config, action_dim, config.policy_gain)
        self.critic = _CNNHead(config, 1, 1.0)

    def init(self, key):
        actor_key, critic_key = jax.random.split(key)
        actor_observation = jnp.zeros((1,) + self.observation_shape, dtype=jnp.float32)
        critic_observation = jnp.zeros((1,) + self.critic_observation_shape, dtype=jnp.float32)
        return {"actor": self.actor.init(actor_key, actor_observation)["params"],
                "critic": self.critic.init(critic_key, critic_observation)["params"]}

    @staticmethod
    def _check_shape(observations, expected, label):
        if tuple(observations.shape[-3:]) != expected or observations.ndim < 3:
            raise ValueError(f"{label} must end in {expected}, got {observations.shape}")

    def policy(self, params, obs, available_actions=None):
        self._check_shape(obs, self.observation_shape, "Actor observations")
        logits = self.actor.apply({"params": params["actor"]}, obs)
        if available_actions is not None:
            allowed = jnp.broadcast_to(jnp.asarray(available_actions, dtype=jnp.bool_), logits.shape)
            fallback = jax.nn.one_hot(min(4, self.action_dim - 1), self.action_dim, dtype=jnp.bool_)
            allowed = jnp.where(jnp.any(allowed, axis=-1, keepdims=True), allowed, fallback)
            logits = jnp.where(allowed, logits, jnp.finfo(logits.dtype).min)
        return logits

    def value(self, params, critic_obs):
        self._check_shape(critic_obs, self.critic_observation_shape, "Critic observations")
        return self.critic.apply({"params": params["critic"]}, critic_obs)[..., 0]

    def act(self, params, obs, critic_obs, key, deterministic=False, available_actions=None):
        logits = self.policy(params, obs, available_actions)
        sample = jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)
        actions = jnp.where(deterministic, jnp.argmax(logits, axis=-1).astype(jnp.int32), sample)
        return ActionOutput(actions, categorical_log_prob(logits, actions),
                            self.value(params, critic_obs), categorical_entropy(logits))

    def evaluate_actions(self, params, obs, critic_obs, actions, available_actions=None):
        logits = self.policy(params, obs, available_actions)
        return EvaluationOutput(categorical_log_prob(logits, actions), categorical_entropy(logits),
                                self.value(params, critic_obs))
