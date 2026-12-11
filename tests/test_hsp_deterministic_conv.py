"""Monitored-GPU parity and repeatability checks for the CNN backward hook."""
import json
import unittest

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.deterministic_conv import deterministic_conv_general_dilated


def convolution(lhs, rhs, candidate):
    function = deterministic_conv_general_dilated if candidate else jax.lax.conv_general_dilated
    return function(lhs, rhs, (1, 1), ((1, 1), (1, 1)),
                    dimension_numbers=('NHWC', 'HWIO', 'NHWC'), precision=jax.lax.Precision.HIGHEST)


class DeterministicConvolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != 'gpu':
            raise RuntimeError('Convolution numerical tests require monitored GPU 2')

    def test_production_shapes_forward_gradient_parity_and_repeatability(self):
        records = []
        for index, (inputs, outputs) in enumerate(((26, 32), (32, 64), (64, 32), (54, 32))):
            keys = jax.random.split(jax.random.PRNGKey(220 + index), 3)
            x = jax.random.normal(keys[0], (320, 5, 8, inputs))
            kernel = jax.random.normal(keys[1], (3, 3, inputs, outputs)) * .1
            weight = jax.random.normal(keys[2], (320, 5, 8, outputs))

            def make_loss(candidate):
                def loss(lhs, rhs, cotangent_weight):
                    output = convolution(lhs, rhs, candidate)
                    return (output*cotangent_weight).mean(), output
                return jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))

            reference, candidate = make_loss(False), make_loss(True)
            expected = reference(x, kernel, weight)
            actual = candidate(x, kernel, weight)
            jax.block_until_ready((expected, actual))
            np.testing.assert_array_equal(expected[0][1], actual[0][1])
            np.testing.assert_allclose(expected[1][0], actual[1][0], rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(expected[1][1], actual[1][1], rtol=1e-6, atol=1e-6)
            baseline = jax.device_get(actual)
            repeated_exact = []
            for _ in range(10):
                repeated = candidate(x, kernel, weight)
                jax.block_until_ready(repeated)
                repeated_exact.append(all(np.array_equal(a, b)
                    for a, b in zip(jax.tree.leaves(baseline), jax.tree.leaves(jax.device_get(repeated)), strict=True)))
            records.append(dict(channels=[inputs, outputs], forward_exact=True,
                input_gradient_max_abs=float(np.max(np.abs(np.asarray(expected[1][0])-np.asarray(actual[1][0])))),
                kernel_gradient_max_abs=float(np.max(np.abs(np.asarray(expected[1][1])-np.asarray(actual[1][1])))),
                ten_repeats_exact=repeated_exact))
            self.assertTrue(all(repeated_exact), records[-1])
        print('HSP_CONV_BACKWARD_PARITY=' + json.dumps(records), flush=True)

    def test_flax_parameter_names_initialization_and_forward_are_unchanged(self):
        kwargs = dict(features=32, kernel_size=(3, 3), strides=(1, 1), padding=((1, 1), (1, 1)),
                      precision=jax.lax.Precision.HIGHEST, kernel_init=nn.initializers.orthogonal(1.))
        reference = nn.Conv(**kwargs)
        candidate = nn.Conv(**kwargs, conv_general_dilated=deterministic_conv_general_dilated)
        x = jnp.arange(2*5*8*26, dtype=jnp.float32).reshape(2, 5, 8, 26) % 3
        key = jax.random.PRNGKey(229)
        left, right = reference.init(key, x), candidate.init(key, x)
        self.assertEqual(jax.tree.structure(left), jax.tree.structure(right))
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(reference.apply(left, x), candidate.apply(right, x))


if __name__ == '__main__':
    unittest.main()
