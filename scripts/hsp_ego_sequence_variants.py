"""Isolated recurrent-sequence execution candidates for the ego benchmark.

No production module, global JAX setting, parameter tree, or checkpoint is
modified. Both candidates leave rollout inference unchanged. They require
GPU forward/gradient and multi-update equivalence checks before adoption;
CPU smoke checks do not establish GPU numerical equivalence or speed.
"""
from __future__ import annotations

import hashlib
import inspect

from flax import linen as nn
import jax
import jax.numpy as jnp

from hsp_gpu.ego_agents import RecurrentHSPAgent, TorchGRUCell


SEQUENCE_VARIANTS = ("gru-unroll2", "gru-input-batch")


def _encoded_sequence(module, params, observations, initial_h, masks):
    # Keep the production input contract and the already-batched CNN encoder.
    if observations.ndim != 5 or initial_h.ndim != 2:
        raise ValueError("Sequence requires [T, B, H, W, C] observations and [B, hidden] carry")
    if tuple(masks.shape) != tuple(observations.shape[:2]):
        raise ValueError("Sequence masks must have shape [T, B]")
    if observations.shape[1] != initial_h.shape[0]:
        raise ValueError("Sequence batch size differs from recurrent carry")
    return module.apply({"params": params}, observations, method=module.encode)


class _UnrollTwoAgent(RecurrentHSPAgent):
    @staticmethod
    def _sequence(module, params, observations, initial_h, masks):
        features = _encoded_sequence(module, params, observations, initial_h, masks)

        def step(hidden, inputs):
            feature, mask = inputs
            output, next_hidden = module.apply(
                {"params": params}, feature, hidden, mask, method=module.from_features)
            return next_hidden, output

        final_h, outputs = jax.lax.scan(step, initial_h, (features, masks), unroll=2)
        return outputs, final_h


def _output_head(module, normalized_hidden):
    """Use the existing Dense module and its unchanged parameter scope."""
    return module.output(normalized_hidden)


class _InputProjectionBatchAgent(RecurrentHSPAgent):
    @staticmethod
    def _sequence(module, params, observations, initial_h, masks):
        features = _encoded_sequence(module, params, observations, initial_h, masks)
        recurrent = params["recurrent"]
        hidden_size = module.config.hidden_size
        if initial_h.shape[-1] != hidden_size:
            raise ValueError("GRU hidden state does not match feature batch shape")
        if recurrent["weight_ih"].shape != (3 * hidden_size, features.shape[-1]):
            raise ValueError("Unexpected GRU input-projection shape")
        # Only the input projection is moved out of the time scan. Flattening
        # T and B makes the changed GEMM batch dimension explicit. Autodiff
        # still traverses all ten recurrent timesteps, with no stop_gradient.
        flat_features = features.reshape((-1, features.shape[-1]))
        projected = (
            jnp.matmul(flat_features, recurrent["weight_ih"].T,
                       precision=jax.lax.Precision.HIGHEST)
            + recurrent["bias_ih"]
        ).reshape(features.shape[:-1] + (3 * hidden_size,))
        normalizer = nn.LayerNorm(
            epsilon=module.config.layer_norm_epsilon, use_fast_variance=False)

        def step(hidden, inputs):
            input_gates, mask = inputs
            mask = jnp.asarray(mask, dtype=input_gates.dtype)
            hidden = hidden * mask[..., None]
            hidden_gates = (
                jnp.matmul(hidden, recurrent["weight_hh"].T,
                           precision=jax.lax.Precision.HIGHEST)
                + recurrent["bias_hh"])
            ir, iz, inn = jnp.split(input_gates, 3, axis=-1)
            hr, hz, hn = jnp.split(hidden_gates, 3, axis=-1)
            reset = jax.nn.sigmoid(ir + hr)
            update = jax.nn.sigmoid(iz + hz)
            candidate = jnp.tanh(inn + reset * hn)
            next_hidden = (1 - update) * candidate + update * hidden
            normalized = normalizer.apply({"params": recurrent["norm"]}, next_hidden)
            output = module.apply({"params": params}, normalized, method=_output_head)
            return next_hidden, output

        final_h, outputs = jax.lax.scan(step, initial_h, (projected, masks))
        return outputs, final_h


def sequence_agent(agent, variant):
    """Return an isolated agent sharing the original actor/critic modules.

    Call this before constructing/jitting the trainer. Rollout ``act`` and
    parameter initialization remain inherited from the production agent.
    The caller owns variant selection; unknown variants fail closed.
    """
    if variant not in SEQUENCE_VARIANTS:
        raise ValueError(f"Unknown sequence variant: {variant}")
    if type(agent) is not RecurrentHSPAgent:
        raise TypeError("Sequence candidates require an unmodified RecurrentHSPAgent")
    cls = _UnrollTwoAgent if variant == "gru-unroll2" else _InputProjectionBatchAgent
    candidate = cls.__new__(cls)
    candidate.__dict__.update(agent.__dict__)
    candidate.benchmark_sequence_variant = variant
    candidate.benchmark_sequence_source_sha256 = hashlib.sha256(
        (inspect.getsource(RecurrentHSPAgent._sequence)
         + inspect.getsource(TorchGRUCell)).encode()).hexdigest()
    return candidate
