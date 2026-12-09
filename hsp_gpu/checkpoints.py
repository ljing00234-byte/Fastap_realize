"""Explicit disk boundary: resumable training state and inference-only exports."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from . import IMPLEMENTATION_VERSION, HSP_SOURCE_COMMIT


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def tree_digest(tree):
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


def _atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def save_checkpoint(path, state, config):
    """Save parameters, optimizer/norm state, environment state, RNG and counters."""
    import jax
    from flax import serialization
    payload = serialization.to_bytes(jax.device_get(state))
    metadata = {
        "format": IMPLEMENTATION_VERSION, "upstream_commit": HSP_SOURCE_COMMIT,
        "config": config, "config_sha256": fingerprint(config),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "update_count": int(state.update_count), "environment_steps": int(state.environment_steps),
    }
    # The metadata follows the state. An interrupted two-file write fails closed
    # on the payload checksum; it cannot silently resume incompatible state.
    _atomic(Path(path), payload)
    _atomic(Path(str(path) + ".json"), (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
    return metadata


def load_checkpoint(path, template, config):
    import jax
    import jax.numpy as jnp
    from flax import serialization
    path = Path(path)
    metadata = json.loads(Path(str(path) + ".json").read_text())
    payload = path.read_bytes()
    if metadata["format"] != IMPLEMENTATION_VERSION or metadata["upstream_commit"] != HSP_SOURCE_COMMIT:
        raise ValueError("Checkpoint implementation/source version mismatch")
    if metadata["config_sha256"] != fingerprint(config):
        raise ValueError("Checkpoint configuration mismatch")
    if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    restored = serialization.from_bytes(template, payload)
    return jax.tree.map(jnp.asarray, restored)


def export_agent(path, params, agent, *, role, weights, provenance, value_normalization):
    """Export a policy without optimizer, rollout state or a trainer dependency."""
    import jax
    from flax import serialization
    path = Path(path)
    payload = serialization.to_bytes(jax.device_get(params))
    metadata = {
        "format": IMPLEMENTATION_VERSION + "-agent", "agent_config": asdict(agent.config),
        "observation_shape": list(agent.observation_shape), "action_dim": agent.action_dim,
        "role": role, "hidden_weights": jax.device_get(weights).tolist(),
        "payload_sha256": hashlib.sha256(payload).hexdigest(), "provenance": provenance,
        "contains_optimizer": False,
        "value_output": "normalized" if value_normalization["enabled"] else "training_return",
        "value_normalization": value_normalization,
    }
    _atomic(path, payload)
    _atomic(Path(str(path) + ".json"), (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
    return metadata


def load_agent(path):
    """Instantiate an agent for inference; importing training is unnecessary."""
    import jax
    import jax.numpy as jnp
    from flax import serialization
    from .agents import AgentConfig, HSPAgent
    path = Path(path)
    metadata = json.loads(Path(str(path) + ".json").read_text())
    if metadata["format"] != IMPLEMENTATION_VERSION + "-agent":
        raise ValueError("Unsupported agent export")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("Agent export checksum mismatch")
    settings = dict(metadata["agent_config"])
    if "conv_features" in settings:
        settings["conv_features"] = tuple(settings["conv_features"])
    agent = HSPAgent(AgentConfig(**settings), tuple(metadata["observation_shape"]), metadata["action_dim"])
    params = serialization.from_bytes(agent.init(jax.random.PRNGKey(0)), payload)
    return agent, jax.tree.map(jnp.asarray, params), metadata


def agent_training_value(values, metadata):
    """Convert an exported critic value to its training-reward scale, not task score."""
    import jax.numpy as jnp
    norm = metadata["value_normalization"]
    if not norm["enabled"]:
        return values
    return values * jnp.sqrt(jnp.asarray(norm["variance"])) + jnp.asarray(norm["mean"])
