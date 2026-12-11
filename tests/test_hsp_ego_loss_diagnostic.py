"""Analytic PPO gradient regression for singleton recurrent batch dimensions."""
import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.agents import categorical_log_prob, categorical_entropy


class LogitGradientDiagnostic(unittest.TestCase):
    def test_invalid_actions_fail_closed_and_masked_actions_stay_finite(self):
        if jax.default_backend() != 'gpu':
            raise RuntimeError('Requires monitored GPU 2')
        logits = jnp.array([[0., -jnp.inf, -1.], [0., -jnp.inf, -1.],
                            [0., -jnp.inf, -1.]], jnp.float32)
        values = jax.jit(categorical_log_prob)(logits, jnp.array([0, -1, 3]))
        self.assertTrue(np.isfinite(np.asarray(values)[0]))
        self.assertTrue(np.isnan(np.asarray(values)[1:]).all())

    def test_interior_ppo_matches_analytic_score_gradient(self):
        if jax.default_backend() != 'gpu':
            raise RuntimeError('Requires monitored GPU 2')
        records = []
        failures = []
        for size in (1, 2, 32):
            random = np.random.default_rng(37)
            logits = jnp.asarray(random.normal(0, .01, (10, size, 6)), jnp.float32)
            actions = jnp.asarray(random.integers(0, 6, (10, size)), jnp.int32)
            advantages = jnp.asarray(random.normal(0, 1, (10, size)), jnp.float32)
            old_log_probs = jax.jit(categorical_log_prob)(logits, actions)
            original = jax.jit(lambda value, index: jnp.take_along_axis(
                jax.nn.log_softmax(value), index[..., None], axis=-1)[..., 0])(logits, actions)
            # Separate fusion graphs can move the log-softmax result by one
            # float32 ulp. Selection of the same materialized entries is exact.
            np.testing.assert_allclose(old_log_probs, original, rtol=1e-6, atol=1e-6)
            materialized = jax.jit(jax.nn.log_softmax)(logits)
            gathered = jax.jit(lambda value, index: jnp.take_along_axis(
                value, index[..., None], axis=-1)[..., 0])(materialized, actions)
            selected = jax.jit(lambda value, index: jnp.where(
                jax.nn.one_hot(index, 6, dtype=jnp.bool_), value, 0.).sum(-1))(materialized, actions)
            np.testing.assert_array_equal(gathered, selected)

            def loss(value, data, kind):
                act, adv, old = data
                if kind == 'one_hot_ppo':
                    logp = jnp.where(jax.nn.one_hot(act, 6, dtype=jnp.bool_),
                                     jax.nn.log_softmax(value), 0.).sum(-1)
                else:
                    logp = categorical_log_prob(value, act)
                ratio = jnp.exp(logp-old)
                if kind == 'score':
                    surrogate = logp*adv
                elif kind == 'unclipped':
                    surrogate = ratio*adv
                else:
                    surrogate = jnp.minimum(ratio*adv, jnp.clip(ratio, .8, 1.2)*adv)
                return -surrogate.mean() - .01*categorical_entropy(value).mean()

            # Ratio is exactly one at the supplied policy. The clip interval is
            # strict interior, so minimum cannot change the score derivative.
            logits64 = np.asarray(logits).astype(float)
            exp = np.exp(logits64-logits64.max(-1, keepdims=True))
            probability = exp/exp.sum(-1, keepdims=True)
            logp = np.log(probability)
            entropy = -(probability*logp).sum(-1, keepdims=True)
            onehot = np.eye(6)[np.asarray(actions)]
            analytic = (-np.asarray(advantages)[..., None]*(onehot-probability)
                        + .01*probability*(logp+entropy))/(10*size)
            record = dict(batch=size, selection_exact=True,
                          fused_forward_max_abs=float(np.max(np.abs(np.asarray(old_log_probs)-np.asarray(original)))))
            for kind in ('score', 'unclipped', 'ppo', 'one_hot_ppo'):
                function = jax.jit(jax.value_and_grad(lambda value, data: loss(value, data, kind)))
                scalar, gradient = function(logits, (actions, advantages, old_log_probs))
                jax.block_until_ready((scalar, gradient))
                delta = np.abs(np.asarray(gradient)-analytic)
                record[kind] = dict(loss=float(scalar), max_abs=float(delta.max()),
                    matches=bool(np.allclose(gradient, analytic, rtol=1e-5, atol=1e-6)))
                if not record[kind]['matches']:
                    failures.append(dict(batch=size, kind=kind, **record[kind]))
            records.append(record)
        print('HSP_LOGIT_GRADIENT_DIAGNOSTIC='+json.dumps(records), flush=True)
        self.assertFalse(failures, failures)
