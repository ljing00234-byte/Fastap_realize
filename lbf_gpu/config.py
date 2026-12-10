"""Static LBF configuration; importing this module does not initialize JAX."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class LBFConfig:
    grid_size: int = 7
    num_agents: int = 2
    num_food: int = 3
    fov: int = 7
    max_agent_level: int = 2
    force_coop: bool = True
    horizon: int = 100
    normalize_reward: bool = True
    penalty: float = 0.0
    team_reward_reduction: str = "mean"

    def __post_init__(self):
        for name in ("grid_size", "num_agents", "num_food", "fov", "max_agent_level", "horizon"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.grid_size < 5 or not 1 <= self.fov <= self.grid_size:
            raise ValueError("Jumanji LBF requires grid_size >= 5 and 1 <= fov <= grid_size")
        if self.max_agent_level < 2:
            raise ValueError("Jumanji 1.1.0 RandomGenerator requires max_agent_level >= 2")
        # Preserve the upstream generator's conservative placement precondition.
        if (self.grid_size - 2) ** 2 - self.num_agents <= self.num_food * 5:
            raise ValueError("Too many agents/foods for Jumanji's safe random-placement constraint")
        for name in ("force_coop", "normalize_reward"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a bool")
        if (type(self.penalty) not in (int, float) or not math.isfinite(self.penalty)
                or self.penalty < 0):
            raise ValueError("penalty must be a finite nonnegative number")
        if self.team_reward_reduction not in ("mean", "sum"):
            raise ValueError("team_reward_reduction must be 'mean' or 'sum'")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise TypeError("LBF configuration must be an object")
        return cls(**value)
