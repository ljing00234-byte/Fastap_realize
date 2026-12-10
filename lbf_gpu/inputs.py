"""Pure role ordering and feature composition, separate from model and game.

Logical role 0 is the biased candidate; logical role 1 is its adaptive partner.
Physical positions are exchanged only by the caller's per-episode role_flip.
"""
from __future__ import annotations

import jax.numpy as jnp


def role_order(array, role_flip):
    """Swap physical/logical role order for arrays shaped [batch, 2, ...].

    The same operation is its inverse; it can also convert logical actions to
    physical actions. role_flip has shape [batch] and does not mutate the array.
    """
    array = jnp.asarray(array)
    role_flip = jnp.asarray(role_flip, dtype=jnp.bool_)
    if array.ndim < 2 or array.shape[1] != 2:
        raise ValueError("Role arrays must have shape [batch, 2, ...]")
    if role_flip.shape != (array.shape[0],):
        raise ValueError("role_flip must have shape [batch]")
    return jnp.where(role_flip.reshape((array.shape[0],) + (1,) * (array.ndim - 1)),
                     array[:, ::-1], array)


def policy_inputs(observation, role_flip, *, horizon=100, grid_size=7):
    """Compose actor inputs, own-first centralized critic inputs and masks.

    observation is any object exposing agents_view [batch, 2, D], action_mask
    [batch, 2, A] and step_count [batch]. No environment implementation is
    imported. Critic inputs are own view followed by partner view, matching the
    existing HSP own-first centralized critic convention. Actor inputs are left
    unchanged. horizon/grid_size are accepted for caller compatibility only.
    """
    del horizon, grid_size
    views = jnp.asarray(observation.agents_view, dtype=jnp.float32)
    masks = jnp.asarray(observation.action_mask, dtype=jnp.bool_)
    if views.ndim != 3 or masks.ndim != 3 or masks.shape[:2] != views.shape[:2]:
        raise ValueError("Batched views and masks must have matching [batch, 2] leading dimensions")
    views = role_order(views, role_flip)
    masks = role_order(masks, role_flip)
    critic = jnp.concatenate((views, views[:, ::-1]), axis=-1)
    return views, critic, masks
