"""Explicit disk boundary for resumable LBF S1 state and standalone agents.

This module does not import the environment or trainer. Numerical dependencies
are loaded only when serializing or restoring an explicitly requested object.
"""
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile


FORMAT = "lbf-hsp-s1-v1"


def _json_value(value):
    """Normalize dataclasses and tuples identically before and after JSON I/O."""
    if is_dataclass(value):
        value = asdict(value)
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def fingerprint(config):
    encoded = json.dumps(_json_value(config), sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def tree_digest(tree):
    """Digest structure, shape, dtype and values, independent of device storage."""
    import jax
    import numpy as np

    digest = hashlib.sha256()
    leaves, structure = jax.tree.flatten(tree)
    digest.update(str(structure).encode())
    for leaf in leaves:
        value = np.asarray(jax.device_get(leaf))
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Always allocate the temporary file beside the destination, never in a
    # system-default temporary directory. Unique names avoid writer collisions.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write(path, payload, metadata):
    # Serialize metadata before touching either destination, so invalid JSON
    # cannot leave a new payload paired with an old metadata file.
    encoded = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()
    _atomic(path, payload)
    # Interrupted two-file updates fail closed on the payload checksum.
    _atomic(Path(str(path) + ".json"), encoded)


def _read(path, expected_format):
    path = Path(path)
    metadata = json.loads(Path(str(path) + ".json").read_text())
    if metadata.get("format") != expected_format:
        raise ValueError("Unsupported LBF checkpoint/export format")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata.get("payload_sha256"):
        raise ValueError("LBF checkpoint/export checksum mismatch")
    return payload, metadata


def _restore(template, payload):
    """Validate the supplied schema and restore all dynamic leaves on GPU."""
    import jax
    import numpy as np
    from flax import serialization

    restored = serialization.from_bytes(template, payload)
    reference_leaves, reference_structure = jax.tree.flatten(template)
    leaves, structure = jax.tree.flatten(restored)
    if structure != reference_structure:
        raise ValueError("LBF checkpoint tree structure mismatch")
    for expected, actual in zip(reference_leaves, leaves, strict=True):
        if np.shape(expected) != np.shape(actual) or np.asarray(expected).dtype != np.asarray(actual).dtype:
            raise ValueError("LBF checkpoint array shape/dtype mismatch")
    devices = jax.devices("gpu")
    if not devices:
        raise RuntimeError("LBF checkpoint restore requires the authorized GPU")
    return jax.tree.map(lambda value: jax.device_put(value, devices[0]), restored)


def save_checkpoint(path, state, config):
    """Save the complete training state, including optimizer, RNG and counters."""
    import jax
    from flax import serialization

    host_state = jax.device_get(state)
    # Jumanji State is a chex dataclass: it is a JAX pytree but does not have a
    # Flax serialization registration. Serialize numeric leaves and reconstruct
    # from an explicit, checked template instead of changing the native state.
    leaves, structure = jax.tree.flatten(host_state)
    payload = serialization.to_bytes(leaves)
    normalized_config = _json_value(config)
    metadata = {
        "format": FORMAT,
        "config": normalized_config,
        "config_sha256": fingerprint(normalized_config),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "state_encoding": "pytree-leaves-v1",
        "tree_structure": str(structure),
        "update_count": int(host_state.update_count),
        "environment_steps": int(host_state.environment_steps),
    }
    _write(path, payload, metadata)
    return metadata


def load_checkpoint(path, template, config):
    """Load only a checksum-valid state with the requested effective config."""
    import jax
    payload, metadata = _read(path, FORMAT)
    expected_fingerprint = fingerprint(config)
    if (metadata.get("config_sha256") != expected_fingerprint
            or fingerprint(metadata.get("config")) != expected_fingerprint):
        raise ValueError("LBF checkpoint configuration mismatch")
    leaves, structure = jax.tree.flatten(template)
    if metadata.get("state_encoding") != "pytree-leaves-v1" or metadata.get("tree_structure") != str(structure):
        raise ValueError("LBF checkpoint tree structure/encoding mismatch")
    state = jax.tree.unflatten(structure, _restore(leaves, payload))
    if (int(state.update_count) != metadata.get("update_count")
            or int(state.environment_steps) != metadata.get("environment_steps")):
        raise ValueError("LBF checkpoint counter metadata mismatch")
    return state


def export_agent(path, params, agent, *, role, provenance, value_normalization=None):
    """Export one actor/critic pair without optimizer or rollout state."""
    import jax
    from flax import serialization

    if set(params) != {"actor", "critic"}:
        raise ValueError("Standalone LBF exports require only actor and critic parameters")
    payload = serialization.to_bytes(jax.device_get(params))
    normalization = _json_value(value_normalization if value_normalization is not None
                                else {"enabled": False})
    metadata = {
        "format": FORMAT + "-agent",
        "agent_config": _json_value(asdict(agent.config)),
        "observation_dim": agent.observation_dim,
        "critic_dim": agent.critic_dim,
        "action_dim": agent.action_dim,
        "role": _json_value(role),
        "provenance": _json_value(provenance),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "contains_optimizer": False,
        "value_output": "normalized" if normalization["enabled"] else "training_return",
        "value_normalization": normalization,
    }
    _write(path, payload, metadata)
    return metadata


def load_agent(path):
    """Restore independent inference without importing a trainer or environment."""
    import jax
    from .agents import AgentConfig, LBFAgent

    payload, metadata = _read(path, FORMAT + "-agent")
    if metadata.get("contains_optimizer") is not False:
        raise ValueError("Invalid standalone LBF agent metadata")
    settings = dict(metadata["agent_config"])
    settings["hidden_sizes"] = tuple(settings["hidden_sizes"])
    agent = LBFAgent(AgentConfig(**settings),
                     observation_dim=int(metadata["observation_dim"]),
                     critic_dim=int(metadata["critic_dim"]),
                     action_dim=int(metadata["action_dim"]))
    params = _restore(agent.init(jax.random.PRNGKey(0)), payload)
    return agent, params, metadata
