"""LBF event interface for HSP S1; no policy, optimizer, or environment mutation.

The first candidate has a small preference for collecting the initially
leftmost food (ties: row, then native ID). Both policies retain task reward.
This is a task-specific utility definition, not an official HSP LBF setting.
There is no additional distance/LOAD reward or potential-based shaping.
"""
from dataclasses import asdict, dataclass
import math

import jax.numpy as jnp

EVENT_NAMES = ("collect_initial_leftmost_food",)


@dataclass(frozen=True)
class RewardConfig:
    biased_leftmost_weight: float = 0.05
    biased_task_weight: float = 1.0
    adaptive_task_weight: float = 1.0

    def __post_init__(self):
        if any(not math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Reward weights must be finite")

    def to_dict(self):
        return asdict(self)

    def weights(self):
        return jnp.asarray([[self.biased_leftmost_weight, self.biased_task_weight],
                            [0., self.adaptive_task_weight]], jnp.float32)


def collection_features(before, after, grid_size):
    """One collective event, exposed to each physical role; never repeat credit."""
    order = before.food_items.position[:, 1] * grid_size + before.food_items.position[:, 0]
    target = jnp.argmin(order)
    newly_eaten = after.food_items.eaten & ~before.food_items.eaten
    event = newly_eaten[target].astype(jnp.float32)
    return jnp.full((2, 1), event, jnp.float32)


def compute_rewards(features, base_reward, weights, dense_reward, shaping_factor=1.):
    """The original HSP linear utility formula, with LBF event names/dimensions."""
    features, base_reward, weights, dense_reward = (
        jnp.asarray(value, jnp.float32) for value in (features, base_reward, weights, dense_reward))
    if features.shape[-2:] != (2, 1) or weights.shape[-2:] != (2, 2):
        raise ValueError("LBF S1 expects two roles and one hidden collection event")
    if dense_reward.shape != features.shape[:-1] or base_reward.shape != features.shape[:-2]:
        raise ValueError("Reward shapes do not match the event batch dimensions")
    hidden = jnp.sum(features * weights[..., :-1], axis=-1)
    task = base_reward[..., None] * weights[..., -1]
    dense = dense_reward * jnp.asarray(shaping_factor)[..., None]
    return hidden + task + dense, dict(hidden_events=hidden, task=task, dense=dense)
