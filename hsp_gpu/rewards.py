"""HSP S1 hidden utilities, independent of the policy and environment engine.

Event order and the random3 sampling distribution follow the pinned author's
Overcooked_Env.py and scripts/hsp/s1/random3.sh. JAX sampling matches the
distribution, not NumPy's original random stream.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


EVENT_NAMES = (
    "put_onion_on_X", "put_dish_on_X", "put_soup_on_X",
    "pickup_onion_from_X", "pickup_onion_from_O", "pickup_dish_from_X",
    "pickup_dish_from_D", "pickup_soup_from_X", "USEFUL_DISH_PICKUP",
    "SOUP_PICKUP", "PLACEMENT_IN_POT", "delivery", "stay",
)
WEIGHT_NAMES = EVENT_NAMES + ("shared_task_reward",)


def sample_hidden_weights(key):
    """Return [biased role, cooperative role] x 14 fixed S1 utility weights."""
    keys = jax.random.split(key, 6)
    indices = (4, 6, 9, 10, 11, 13)
    choices = ((-10., 0., 10.), (0., 10.), (-10., 0., 10.),
               (-10., 0., 10.), (-10., 0.), (0., 1.))
    biased = jnp.zeros((14,), dtype=jnp.float32)
    for rng, index, values in zip(keys, indices, choices):
        options = jnp.asarray(values, dtype=jnp.float32)
        biased = biased.at[index].set(options[jax.random.randint(rng, (), 0, len(values))])
    cooperative = jnp.zeros((14,), dtype=jnp.float32).at[-1].set(1.)
    return jnp.stack((biased, cooperative))


def dense_rewards(features):
    """Author's ordinary shaping: useful plate=3, pot soup=5, ingredient=3."""
    features = jnp.asarray(features, dtype=jnp.float32)
    return 3. * features[..., 8] + 5. * features[..., 9] + 3. * features[..., 10]


def shaping_coefficient(initial_factor, timestep, horizon):
    """The official zero horizon keeps shaping constant; it does not disable it."""
    horizon = jnp.asarray(horizon)
    annealed = initial_factor * jnp.clip(1. - timestep / jnp.maximum(horizon, 1), 0., 1.)
    return jnp.where(horizon == 0, initial_factor, annealed)


def compute_rewards(features, base_reward, weights, dense_reward, shaping_factor=1.):
    """Compose per-role training returns without losing the true task metric.

    features: [..., 2, 13], base_reward: [...], weights: [2,14] (or
    broadcast-compatible batch of weights), dense_reward: [...,2]. The caller
    maps physical players to policy roles before calling this function.
    """
    features, base_reward, weights, dense_reward = (
        jnp.asarray(value, dtype=jnp.float32)
        for value in (features, base_reward, weights, dense_reward))
    if features.shape[-2:] != (2, 13) or weights.shape[-2:] != (2, 14):
        raise ValueError("Expected two roles with 13 events and 14 utility weights")
    if dense_reward.shape != features.shape[:-1] or base_reward.shape != features.shape[:-2]:
        raise ValueError("Reward shapes do not match event batch dimensions")
    hidden_events = jnp.sum(features * weights[..., :-1], axis=-1)
    task = base_reward[..., None] * weights[..., -1]
    dense = dense_reward * jnp.asarray(shaping_factor)[..., None]
    components = {"hidden_events": hidden_events, "task": task, "dense": dense}
    return hidden_events + task + dense, components
