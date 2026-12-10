"""Task-specific collection-side utilities for the LBF HSP population.

Events belong to physical agents and occur only when a food becomes eaten.
The HSP learner maps these events to logical roles before composing rewards.
These spatial preferences concern execution behavior; distinct weights do not
by themselves establish distinct learned policies or decision strategies.
"""
from dataclasses import asdict, dataclass
import math
from numbers import Real

import jax.numpy as jnp


SIDES = ("north", "south", "west", "east")
EVENT_NAMES = tuple(f"collect_from_{side}" for side in SIDES)
# Row/column offsets of the collecting agent relative to the food.
SIDE_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class SideRewardConfig:
    preferred_side: str = "north"
    hidden_weight: float = 0.05
    biased_task_weight: float = 1.0
    adaptive_task_weight: float = 1.0

    def __post_init__(self):
        if self.preferred_side not in SIDES:
            raise ValueError(f"preferred_side must be one of {SIDES}")
        for name in ("hidden_weight", "biased_task_weight", "adaptive_task_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")

    def to_dict(self):
        return asdict(self)

    def weights(self):
        """Logical [biased, adaptive] roles × [four events, task reward]."""
        weights = jnp.zeros((2, len(EVENT_NAMES) + 1), dtype=jnp.float32)
        weights = weights.at[0, SIDES.index(self.preferred_side)].set(self.hidden_weight)
        weights = weights.at[0, -1].set(self.biased_task_weight)
        return weights.at[1, -1].set(self.adaptive_task_weight)


def collection_side_features(before, after, actions):
    """Return physical-agent event counts shaped [2, 4], without side effects.

Only a new successful collection, a LOAD action and the corresponding cardinal
    adjacency receive credit. An event is counted once per newly collected food;
    simultaneous food collections therefore remain separate events. A repeated
    LOAD on eaten food gives no credit. The caller must supply the real final
    state before any auto-reset, with actions in physical-agent order.
    """
    actions = jnp.asarray(actions)
    if actions.shape != (2,) or after.agents.position.shape != (2, 2):
        raise ValueError("Collection-side events require two physical agents")
    if not jnp.issubdtype(actions.dtype, jnp.integer):
        raise TypeError("Collection actions must contain integers")
    if before.food_items.eaten.shape != after.food_items.eaten.shape:
        raise ValueError("Before/after food arrays must have matching shape")
    newly_eaten = after.food_items.eaten & ~before.food_items.eaten
    offsets = after.agents.position[:, None, :] - after.food_items.position[None, :, :]
    side = jnp.all(offsets[:, :, None, :] == jnp.asarray(SIDE_OFFSETS)[None, None, :, :], axis=-1)
    events = side & newly_eaten[None, :, None] & (actions == 5)[:, None, None]
    return events.astype(jnp.float32).sum(axis=1)


def compute_rewards(features, base_reward, weights, dense_reward, shaping_factor=1.):
    """Original HSP linear utility formula with four LBF collection-side events."""
    features, base_reward, weights, dense_reward = (
        jnp.asarray(value, dtype=jnp.float32)
        for value in (features, base_reward, weights, dense_reward))
    if features.shape[-2:] != (2, 4) or weights.shape[-2:] != (2, 5):
        raise ValueError("Population utility expects two roles and four collection-side events")
    batch_shape = features.shape[:-2]
    if base_reward.shape != batch_shape or dense_reward.shape != features.shape[:-1]:
        raise ValueError("Reward shapes do not match event batch dimensions")
    if jnp.broadcast_shapes(weights.shape[:-2], batch_shape) != batch_shape:
        raise ValueError("Weights cannot introduce extra event batch dimensions")
    factor = jnp.asarray(shaping_factor, dtype=jnp.float32)
    if jnp.broadcast_shapes(factor.shape, batch_shape) != batch_shape:
        raise ValueError("Shaping factor cannot introduce extra event batch dimensions")
    hidden = jnp.sum(features * weights[..., :-1], axis=-1)
    task = base_reward[..., None] * weights[..., -1]
    dense = dense_reward * factor[..., None]
    return hidden + task + dense, dict(hidden_events=hidden, task=task, dense=dense)
