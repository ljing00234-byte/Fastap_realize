"""Recurrent HSP S2 ego actor/critic, independent of games and optimization.

The pinned author's random3 S2 population uses rnn_policy_config.pkl: the S1
CNN feature architecture, one PyTorch-style GRU layer, LayerNorm, then separate
action/value heads. The actor never receives policy IDs. The centralized critic
receives [ego observation, ego ID, partner observation, partner ID].

This JAX port preserves the GRU reset/update/new gate equations (including the
placement of the recurrent new-gate bias). It does not load PyTorch weights or
claim identical initialization draws. Values are in the critic's normalized
scale; ValueNorm ownership remains with the training state.
"""
from __future__ import annotations

import math

from flax import linen as nn
import jax
import jax.numpy as jnp
from .deterministic_conv import deterministic_conv_general_dilated

from hsp_gpu.agents import (
    ActionOutput, AgentConfig, EvaluationOutput, HSPAgent, _activation,
    categorical_entropy, categorical_log_prob,
)


def make_critic_observation(ego_obs, partner_obs, partner_ids, ego_id=-1.0):
    """Append one spatial ID plane to each player's features, ego first.

    IDs follow the original in-environment partner inference wrapper: the
    trainable ego has ID -1 and frozen partners have their normalized pool ID.
    For a YAML-like order [ego, partner0, ..., partnerK-1], partner i has
    ID (i + 2) / (K + 1). IDs are privileged critic inputs, never actor inputs.
    """
    ego_obs, partner_obs = jnp.asarray(ego_obs), jnp.asarray(partner_obs)
    if ego_obs.ndim < 3 or ego_obs.shape != partner_obs.shape:
        raise ValueError("Both observations must have matching (..., H, W, C) shapes")
    leading = ego_obs.shape[:-3]

    def plane(value):
        value = jnp.broadcast_to(jnp.asarray(value, dtype=ego_obs.dtype), leading)
        return jnp.broadcast_to(value.reshape(leading + (1, 1, 1)), ego_obs.shape[:-1] + (1,))

    return jnp.concatenate((ego_obs, plane(ego_id), partner_obs, plane(partner_ids)), axis=-1)


class _CNNFeatures(nn.Module):
    """Author CNNBase feature extractor, without a final policy/value head."""
    config: AgentConfig

    @nn.compact
    def __call__(self, observations):
        x = jnp.asarray(observations, dtype=jnp.float32) / self.config.observation_scale
        leading = x.shape[:-3]
        x = x.reshape((-1,) + x.shape[-3:])
        gain = 5 / 3 if self.config.activation == "tanh" else math.sqrt(2)
        if self.config.activation in ("leaky_relu", "elu"):
            gain = math.sqrt(2 / (1 + 0.01 ** 2))
        initialization = nn.initializers.orthogonal(gain)
        for index, features in enumerate(self.config.conv_features):
            x = nn.Conv(features, (3, 3), strides=(1, 1), padding=((1, 1), (1, 1)),
                        kernel_init=initialization, bias_init=nn.initializers.zeros,
                        precision=jax.lax.Precision.HIGHEST,
                        conv_general_dilated=deterministic_conv_general_dilated, name=f"conv_{index}")(x)
            x = _activation(self.config.activation, x)
        x = jnp.transpose(x, (0, 3, 1, 2)).reshape((x.shape[0], -1))
        widths = ((2048, self.config.hidden_size) if x.shape[-1] > 20000
                  else (self.config.hidden_size,) * 3)
        for index, width in enumerate(widths):
            x = nn.Dense(width, kernel_init=initialization, bias_init=nn.initializers.zeros,
                         precision=jax.lax.Precision.HIGHEST, name=f"dense_{index}")(x)
            x = _activation(self.config.activation, x)
            x = nn.LayerNorm(epsilon=self.config.layer_norm_epsilon, name=f"norm_{index}")(x)
        return x.reshape(leading + (self.config.hidden_size,))


class TorchGRUCell(nn.Module):
    """One GRU layer with the author's PyTorch equations and initialization.

    Parameter matrices use PyTorch's (3 * H, input/H) layout and r/z/n order.
    Each complete matrix is initialized orthogonally; gates are not separately
    initialized. The returned carry is pre-LayerNorm, as in the author's code.
    """
    hidden_size: int
    epsilon: float = 1e-5

    @nn.compact
    def __call__(self, features, hidden, masks):
        features, hidden = jnp.asarray(features), jnp.asarray(hidden)
        if hidden.shape != features.shape[:-1] + (self.hidden_size,):
            raise ValueError("GRU hidden state does not match feature batch shape")
        masks = jnp.asarray(masks, dtype=features.dtype)
        if masks.shape == hidden.shape[:-1] + (1,):
            masks = masks[..., 0]
        masks = jnp.broadcast_to(masks, hidden.shape[:-1])
        hidden = hidden * masks[..., None]
        weight_ih = self.param("weight_ih", nn.initializers.orthogonal(1.0),
                               (3 * self.hidden_size, features.shape[-1]))
        weight_hh = self.param("weight_hh", nn.initializers.orthogonal(1.0),
                               (3 * self.hidden_size, self.hidden_size))
        bias_ih = self.param("bias_ih", nn.initializers.zeros, (3 * self.hidden_size,))
        bias_hh = self.param("bias_hh", nn.initializers.zeros, (3 * self.hidden_size,))
        input_gates = jnp.matmul(features, weight_ih.T, precision=jax.lax.Precision.HIGHEST) + bias_ih
        hidden_gates = jnp.matmul(hidden, weight_hh.T, precision=jax.lax.Precision.HIGHEST) + bias_hh
        ir, iz, inn = jnp.split(input_gates, 3, axis=-1)
        hr, hz, hn = jnp.split(hidden_gates, 3, axis=-1)
        reset = jax.nn.sigmoid(ir + hr)
        update = jax.nn.sigmoid(iz + hz)
        candidate = jnp.tanh(inn + reset * hn)
        new_hidden = (1 - update) * candidate + update * hidden
        output = nn.LayerNorm(epsilon=self.epsilon, use_fast_variance=False, name="norm")(new_hidden)
        return output, new_hidden


class _RecurrentHead(nn.Module):
    config: AgentConfig
    outputs: int
    output_gain: float

    def setup(self):
        self.encoder = _CNNFeatures(self.config)
        self.recurrent = TorchGRUCell(self.config.hidden_size, self.config.layer_norm_epsilon)
        self.output = nn.Dense(self.outputs, kernel_init=nn.initializers.orthogonal(self.output_gain),
                               bias_init=nn.initializers.zeros, precision=jax.lax.Precision.HIGHEST)

    def encode(self, observations):
        return self.encoder(observations)

    def from_features(self, features, hidden, masks):
        output, new_hidden = self.recurrent(features, hidden, masks)
        return self.output(output), new_hidden

    def __call__(self, observations, hidden, masks):
        return self.from_features(self.encode(observations), hidden, masks)


class RecurrentHSPAgent:
    """Separate recurrent actor/critic; sequence inputs use [T, B, H, W, C]."""
    architecture = "cnn_gru"
    recurrent_layers = 1

    def __init__(self, config: AgentConfig, observation_shape, action_dim=6, critic_extra_channels=2):
        self.config = config
        self.observation_shape = tuple(observation_shape)
        if (len(self.observation_shape) != 3 or any(type(v) is not int or v <= 0
                                                   for v in self.observation_shape)):
            raise ValueError("observation_shape must contain three positive integers")
        if type(action_dim) is not int or action_dim < 1:
            raise ValueError("action_dim must be a positive integer")
        if critic_extra_channels != 2:
            raise ValueError("S2 critic requires one policy-ID plane for each player")
        self.action_dim = action_dim
        self.critic_extra_channels = critic_extra_channels
        self.critic_observation_shape = self.observation_shape[:-1] + (2 * self.observation_shape[-1] + 2,)
        self.actor = _RecurrentHead(config, action_dim, config.policy_gain)
        self.critic = _RecurrentHead(config, 1, 1.0)

    def initial_carry(self, batch_shape=()):
        if isinstance(batch_shape, int):
            batch_shape = (batch_shape,)
        batch_shape = tuple(batch_shape)
        if any(type(v) is not int or v < 1 for v in batch_shape):
            raise ValueError("batch_shape must contain positive integers")
        shape = batch_shape + (self.config.hidden_size,)
        return jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.float32)

    def init(self, key):
        actor_key, critic_key = jax.random.split(key)
        actor_h, critic_h = self.initial_carry((1,))
        masks = jnp.ones((1,), jnp.float32)
        obs = jnp.zeros((1,) + self.observation_shape, jnp.float32)
        critic_obs = jnp.zeros((1,) + self.critic_observation_shape, jnp.float32)
        return {"actor": self.actor.init(actor_key, obs, actor_h, masks)["params"],
                "critic": self.critic.init(critic_key, critic_obs, critic_h, masks)["params"]}

    def policy(self, params, obs, actor_h, masks, available_actions=None):
        HSPAgent._check_shape(obs, self.observation_shape, "Actor observations")
        logits, new_h = self.actor.apply({"params": params["actor"]}, obs, actor_h, masks)
        if available_actions is not None:
            allowed = jnp.broadcast_to(jnp.asarray(available_actions, jnp.bool_), logits.shape)
            fallback = jax.nn.one_hot(min(4, self.action_dim - 1), self.action_dim, dtype=jnp.bool_)
            allowed = jnp.where(jnp.any(allowed, axis=-1, keepdims=True), allowed, fallback)
            logits = jnp.where(allowed, logits, jnp.finfo(logits.dtype).min)
        return logits, new_h

    def value(self, params, critic_obs, critic_h, masks):
        HSPAgent._check_shape(critic_obs, self.critic_observation_shape, "Critic observations")
        values, new_h = self.critic.apply({"params": params["critic"]}, critic_obs, critic_h, masks)
        return values[..., 0], new_h

    def act(self, params, obs, critic_obs, actor_h, critic_h, key, masks,
            deterministic=False, available_actions=None):
        logits, next_actor_h = self.policy(params, obs, actor_h, masks, available_actions)
        values, next_critic_h = self.value(params, critic_obs, critic_h, masks)
        sampled = jax.random.categorical(key, logits, axis=-1).astype(jnp.int32)
        actions = jnp.where(deterministic, jnp.argmax(logits, axis=-1).astype(jnp.int32), sampled)
        return (ActionOutput(actions, categorical_log_prob(logits, actions), values,
                             categorical_entropy(logits)), next_actor_h, next_critic_h)

    @staticmethod
    def _sequence(module, params, observations, initial_h, masks):
        if observations.ndim != 5 or initial_h.ndim != 2:
            raise ValueError("Sequence requires [T, B, H, W, C] observations and [B, hidden] carry")
        if tuple(masks.shape) != tuple(observations.shape[:2]):
            raise ValueError("Sequence masks must have shape [T, B]")
        if observations.shape[1] != initial_h.shape[0]:
            raise ValueError("Sequence batch size differs from recurrent carry")
        features = module.apply({"params": params}, observations, method=module.encode)

        def step(hidden, inputs):
            feature, mask = inputs
            output, next_hidden = module.apply({"params": params}, feature, hidden, mask,
                                                method=module.from_features)
            return next_hidden, output

        final_h, outputs = jax.lax.scan(step, initial_h, (features, masks))
        return outputs, final_h

    def actor_sequence(self, params, obs, initial_actor_h, masks):
        HSPAgent._check_shape(obs, self.observation_shape, "Actor observations")
        return self._sequence(self.actor, params["actor"], obs, initial_actor_h, masks)

    def critic_sequence(self, params, critic_obs, initial_critic_h, masks):
        HSPAgent._check_shape(critic_obs, self.critic_observation_shape, "Critic observations")
        values, final_h = self._sequence(self.critic, params["critic"], critic_obs, initial_critic_h, masks)
        return values[..., 0], final_h

    def evaluate_sequence(self, params, obs, critic_obs, actions, initial_h, masks):
        logits, _ = self.actor_sequence(params, obs, initial_h[0], masks)
        values, _ = self.critic_sequence(params, critic_obs, initial_h[1], masks)
        return EvaluationOutput(categorical_log_prob(logits, actions), categorical_entropy(logits), values)
