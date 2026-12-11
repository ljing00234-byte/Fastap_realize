"""Recurrent vector-input HSP ego, independent of game and optimization.

The encoder follows the LBF S1 MLP interface; recurrence reuses the existing
PyTorch-equation GRU implementation. Actor inputs contain no partner ID.
"""
from dataclasses import dataclass
import math

from flax import linen as nn
import jax
import jax.numpy as jnp

from hsp_gpu.ego_agents import RecurrentHSPAgent, TorchGRUCell
from .agents import AgentConfig, LBFAgent


@dataclass(frozen=True)
class EgoAgentConfig(AgentConfig):
    hidden_size: int = 64

    def __post_init__(self):
        super().__post_init__()
        if type(self.hidden_size) is not int or self.hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")


def make_critic_observation(ego_obs, partner_obs, partner_ids, ego_id=-1.):
    """Own vector, ego ID, partner vector, partner ID; IDs are critic-only."""
    ego_obs, partner_obs = jnp.asarray(ego_obs), jnp.asarray(partner_obs)
    if ego_obs.ndim < 1 or ego_obs.shape != partner_obs.shape:
        raise ValueError("Matching vector observations are required")
    leading = ego_obs.shape[:-1]
    ego_ids = jnp.broadcast_to(jnp.asarray(ego_id, ego_obs.dtype), leading)[..., None]
    partner_ids = jnp.broadcast_to(jnp.asarray(partner_ids, ego_obs.dtype), leading)[..., None]
    return jnp.concatenate((ego_obs, ego_ids, partner_obs, partner_ids), axis=-1)


class _MLPFeatures(nn.Module):
    config: EgoAgentConfig

    @nn.compact
    def __call__(self, observations):
        x = jnp.asarray(observations, jnp.float32) / self.config.input_scale
        if self.config.feature_normalization:
            x = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon, name="feature_norm")(x)
        gain = 5 / 3 if self.config.activation == "tanh" else math.sqrt(2)
        for index, width in enumerate(self.config.hidden_sizes):
            x = nn.Dense(width, kernel_init=nn.initializers.orthogonal(gain),
                         bias_init=nn.initializers.zeros, precision=jax.lax.Precision.HIGHEST,
                         name=f"dense_{index}")(x)
            x = nn.relu(x) if self.config.activation == "relu" else nn.tanh(x)
            x = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon, name=f"norm_{index}")(x)
        return x


class _RecurrentVectorHead(nn.Module):
    config: EgoAgentConfig
    outputs: int
    output_gain: float

    def setup(self):
        self.encoder = _MLPFeatures(self.config)
        self.recurrent = TorchGRUCell(self.config.hidden_size, self.config.layer_norm_epsilon)
        self.output = nn.Dense(self.outputs, kernel_init=nn.initializers.orthogonal(self.output_gain),
                               bias_init=nn.initializers.zeros, precision=jax.lax.Precision.HIGHEST)

    def encode(self, observations):
        return self.encoder(observations)

    def from_features(self, features, hidden, masks):
        output, following = self.recurrent(features, hidden, masks)
        return self.output(output), following

    def __call__(self, observations, hidden, masks):
        return self.from_features(self.encode(observations), hidden, masks)


class RecurrentLBFAgent(RecurrentHSPAgent):
    """Vector adaptation of recurrent HSP actor/critic, sequences [T,B,D]."""
    architecture = "mlp_gru"

    def __init__(self, config: EgoAgentConfig, observation_dim=15, action_dim=6):
        if not isinstance(config, EgoAgentConfig):
            raise TypeError("config must be EgoAgentConfig")
        if any(type(v) is not int or v < 1 for v in (observation_dim, action_dim)):
            raise ValueError("Observation/action dimensions must be positive integers")
        self.config, self.observation_dim, self.action_dim = config, observation_dim, action_dim
        self.critic_dim = 2 * observation_dim + 2
        self.observation_shape = (observation_dim,)
        self.critic_observation_shape = (self.critic_dim,)
        self.critic_extra_channels = 2
        self.actor = _RecurrentVectorHead(config, action_dim, .01)
        self.critic = _RecurrentVectorHead(config, 1, 1.)

    def policy(self, params, obs, actor_h, masks, available_actions=None):
        LBFAgent._check_shape(obs, self.observation_dim, "Actor observations")
        logits, following = self.actor.apply({"params": params["actor"]}, obs, actor_h, masks)
        if available_actions is not None:
            allowed = jnp.broadcast_to(jnp.asarray(available_actions, jnp.bool_), logits.shape)
            fallback = jax.nn.one_hot(0, self.action_dim, dtype=jnp.bool_)
            allowed = jnp.where(jnp.any(allowed, axis=-1, keepdims=True), allowed, fallback)
            logits = jnp.where(allowed, logits, jnp.finfo(logits.dtype).min)
        return logits, following

    def value(self, params, critic_obs, critic_h, masks):
        LBFAgent._check_shape(critic_obs, self.critic_dim, "Critic observations")
        value, following = self.critic.apply({"params": params["critic"]}, critic_obs, critic_h, masks)
        return value[..., 0], following

    @staticmethod
    def _sequence(module, params, observations, initial_h, masks):
        if observations.ndim != 3 or initial_h.ndim != 2:
            raise ValueError("Sequence requires [T,B,D] observations and [B,H] carry")
        if masks.shape != observations.shape[:2] or observations.shape[1] != initial_h.shape[0]:
            raise ValueError("Sequence masks or carry batch do not match observations")
        features = module.apply({"params": params}, observations, method=module.encode)

        def step(hidden, item):
            output, following = module.apply({"params": params}, item[0], hidden, item[1],
                                              method=module.from_features)
            return following, output

        final, outputs = jax.lax.scan(step, initial_h, (features, masks))
        return outputs, final

    def actor_sequence(self, params, obs, initial_actor_h, masks):
        LBFAgent._check_shape(obs, self.observation_dim, "Actor observations")
        return self._sequence(self.actor, params["actor"], obs, initial_actor_h, masks)

    def critic_sequence(self, params, critic_obs, initial_critic_h, masks):
        LBFAgent._check_shape(critic_obs, self.critic_dim, "Critic observations")
        values, final = self._sequence(self.critic, params["critic"], critic_obs, initial_critic_h, masks)
        return values[..., 0], final
