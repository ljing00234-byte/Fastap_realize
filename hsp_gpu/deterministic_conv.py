"""CNN execution variant with an explicit convolution weight-gradient reduction.

The forward primitive is unchanged. Input gradients use the original primitive's
transpose rule. Kernel gradients are the same cross-correlation sum expressed as
nine highest-precision matrix products, avoiding the observed non-repeatable
cuDNN kernel-gradient reduction. Supported only for this project's 3x3 CNN.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def _forward(lhs, rhs):
    return jax.lax.conv_general_dilated(lhs, rhs, (1, 1), ((1, 1), (1, 1)),
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'), precision=jax.lax.Precision.HIGHEST)


@jax.custom_vjp
def _conv3x3(lhs, rhs):
    return _forward(lhs, rhs)


def _forward_with_residual(lhs, rhs):
    return _forward(lhs, rhs), (lhs, rhs)


def _backward(residual, cotangent):
    lhs, rhs = residual
    # Only lhs is differentiated here: this invokes the original convolution
    # input-gradient rule, not its kernel-gradient rule or this custom VJP.
    _, input_pullback = jax.vjp(lambda value: _forward(value, rhs), lhs)
    (input_gradient,) = input_pullback(cotangent)
    batch, height, width, channels = lhs.shape
    padded = jnp.pad(lhs, ((0, 0), (1, 1), (1, 1), (0, 0)))
    output_channels = rhs.shape[-1]
    flattened_cotangent = cotangent.reshape((batch * height * width, output_channels))

    def offset_gradient(index):
        row, column = index // 3, index % 3
        patch = jax.lax.dynamic_slice(padded, (0, row, column, 0), (batch, height, width, channels))
        flattened = patch.reshape((batch * height * width, channels))
        return jnp.matmul(flattened.T, flattened_cotangent, precision=jax.lax.Precision.HIGHEST)

    # Sequential map bounds workspace instead of materializing all nine image
    # patches at once. Matrix outputs already have the original HWIO order.
    kernel_gradient = jax.lax.map(offset_gradient, jnp.arange(9, dtype=jnp.int32)).reshape(rhs.shape)
    return input_gradient, kernel_gradient


_conv3x3.defvjp(_forward_with_residual, _backward)


def deterministic_conv_general_dilated(lhs, rhs, window_strides, padding, lhs_dilation=None,
                                       rhs_dilation=None, dimension_numbers=None, feature_group_count=1,
                                       batch_group_count=1, precision=None, preferred_element_type=None):
    """Flax ``nn.Conv(conv_general_dilated=...)`` hook with a strict contract."""
    if lhs.ndim != 4 or rhs.ndim != 4 or tuple(rhs.shape[:2]) != (3, 3):
        raise ValueError('Deterministic CNN convolution requires NHWC input and a 3x3 HWIO kernel')
    expected = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, ('NHWC', 'HWIO', 'NHWC'))
    actual = jax.lax.conv_dimension_numbers(lhs.shape, rhs.shape, dimension_numbers)
    normalized_padding = ((1, 1), (1, 1)) if padding == 'SAME' else tuple(tuple(pair) for pair in padding)
    highest = jax.lax.Precision.HIGHEST
    if (tuple(window_strides) != (1, 1) or normalized_padding != ((1, 1), (1, 1))
            or lhs_dilation not in (None, (1, 1)) or rhs_dilation not in (None, (1, 1))
            or actual != expected or feature_group_count != 1 or batch_group_count != 1
            or precision not in (highest, (highest, highest)) or preferred_element_type is not None
            or lhs.dtype != jnp.float32 or rhs.dtype != jnp.float32 or lhs.shape[-1] != rhs.shape[-2]):
        raise ValueError('Unsupported convolution contract; no silent numerical fallback is allowed')
    return _conv3x3(lhs, rhs)
