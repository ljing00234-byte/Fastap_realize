"""Host-only backend execution settings; call before initializing JAX.

Deterministic execution supports repeatable updates and checkpoint replay.
It does not establish why a previously trained policy deteriorated. This module
imports no GPU framework and changes no algorithm or optimizer setting.
"""
from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
import os
import shlex


DETERMINISTIC_FLAG = "--xla_gpu_deterministic_ops"


def _existing_values(flags):
    """Read assignments without rewriting unrelated flags or quoted values."""
    tokens = shlex.split(flags)
    values = []
    for index, token in enumerate(tokens):
        if token == "--noxla_gpu_deterministic_ops":
            values.append(False)
            continue
        if token.startswith(DETERMINISTIC_FLAG + "="):
            value = token.split("=", 1)[1]
        elif token == DETERMINISTIC_FLAG:
            if index + 1 == len(tokens) or tokens[index + 1].startswith("--"):
                values.append(True)
                continue
            value = tokens[index + 1]
        else:
            continue
        value = value.casefold()
        if value in ("true", "1", "yes", "on"):
            values.append(True)
        elif value in ("false", "0", "no", "off"):
            values.append(False)
        else:
            raise ValueError(f"Invalid existing {DETERMINISTIC_FLAG} value: {value!r}")
    return values


def configure_execution(configuration: Mapping) -> str:
    """Set requested XLA flags before backend initialization; return actual flags.

    ``execution.deterministic_kernels`` must be a boolean. When true, enable
    XLA's deterministic-ops mode (which also disables GPU autotuning in the
    pinned backend). An existing explicit false value is a conflict and is
    rejected before modifying the environment. False/absent leaves XLA_FLAGS
    byte-for-byte unchanged, including any caller-provided deterministic flag.

    The returned string should be recorded in execution provenance. Callers
    own the requirement to invoke this function before initializing JAX; no
    backend is imported or inspected here.
    """
    execution = configuration.get("execution", {})
    if not isinstance(execution, Mapping):
        raise ValueError("execution must be an object")
    requested = execution.get("deterministic_kernels", False)
    if type(requested) is not bool:
        raise ValueError("execution.deterministic_kernels must be boolean")
    flags = os.environ.get("XLA_FLAGS", "")
    if not requested:
        return flags
    values = _existing_values(flags)
    if False in values:
        raise ValueError("execution.deterministic_kernels=true conflicts with an explicit false "
                         f"{DETERMINISTIC_FLAG} in XLA_FLAGS")
    if not values:
        separator = " " if flags and not flags[-1].isspace() else ""
        flags += separator + DETERMINISTIC_FLAG + "=true"
        os.environ["XLA_FLAGS"] = flags
    return flags


def execution_provenance(configuration: Mapping, actual_flags: str) -> dict:
    """Record backend settings and installed versions without importing JAX."""
    packages = {}
    for name in ("jax", "jaxlib", "jax-cuda12-plugin", "nvidia-cudnn-cu12", "nvidia-cublas-cu12"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(configuration=configuration.get("execution", {}), xla_flags=actual_flags,
                cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), packages=packages,
                interpretation="Execution provenance; flags alone do not establish numerical replay equivalence.")
