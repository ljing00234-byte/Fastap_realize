"""Algorithm-independent GPU LBF; numerical imports are deferred until needed."""
from .config import LBFConfig

__all__ = ["LBFConfig", "LBFEnvironment", "LBFObservation", "LBFTransition"]


def __getattr__(name):
    if name in __all__[1:]:
        from . import environment
        return getattr(environment, name)
    raise AttributeError(name)
