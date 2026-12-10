"""Disk boundary for recurrent ego states and standalone inference exports."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from . import HSP_SOURCE_COMMIT
from .checkpoints import _atomic, fingerprint

FORMAT = "hsp-gpu-ego-rnn-v1"


def save_checkpoint(path, state, configuration):
    import jax
    from flax import serialization
    path = Path(path)
    payload = serialization.to_bytes(jax.device_get(state))
    metadata = dict(format=FORMAT, upstream_commit=HSP_SOURCE_COMMIT,
                    configuration=configuration, configuration_sha256=fingerprint(configuration),
                    payload_sha256=hashlib.sha256(payload).hexdigest(),
                    update_count=int(state.update_count), environment_steps=int(state.environment_steps))
    _atomic(path, payload)
    _atomic(Path(str(path) + ".json"), (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
    return metadata


def load_checkpoint(path, template, configuration):
    import jax
    import jax.numpy as jnp
    from flax import serialization
    path = Path(path)
    metadata = json.loads(Path(str(path) + ".json").read_text())
    payload = path.read_bytes()
    if metadata["format"] != FORMAT or metadata["upstream_commit"] != HSP_SOURCE_COMMIT:
        raise ValueError("Unsupported recurrent ego checkpoint")
    if metadata["configuration_sha256"] != fingerprint(configuration):
        raise ValueError("Ego checkpoint configuration, sources, or partner pool changed")
    if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("Ego checkpoint payload checksum mismatch")
    state = jax.tree.map(jnp.asarray, serialization.from_bytes(template, payload))
    if int(state.update_count) != metadata["update_count"] or int(state.environment_steps) != metadata["environment_steps"]:
        raise ValueError("Ego checkpoint counters mismatch")
    return state


def export_agent(path, params, agent, *, provenance, value_normalization):
    import jax
    from flax import serialization
    path = Path(path)
    payload = serialization.to_bytes(jax.device_get(params))
    metadata = dict(format=FORMAT + "-agent", architecture="cnn_gru", recurrent_layers=1,
                    agent_config=asdict(agent.config), observation_shape=list(agent.observation_shape),
                    action_dim=agent.action_dim, critic_extra_channels=2, logical_role=1,
                    payload_sha256=hashlib.sha256(payload).hexdigest(), provenance=provenance,
                    contains_optimizer=False, value_normalization=value_normalization,
                    value_output="normalized" if value_normalization["enabled"] else "training_return",
                    inference_note="Reset actor carry at episode boundaries. The actor does not observe partner policy IDs.")
    _atomic(path, payload)
    _atomic(Path(str(path) + ".json"), (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode())
    return metadata


def load_agent(path):
    import jax
    import jax.numpy as jnp
    from flax import serialization
    from .agents import AgentConfig
    from .ego_agents import RecurrentHSPAgent
    path = Path(path)
    metadata = json.loads(Path(str(path) + ".json").read_text())
    payload = path.read_bytes()
    if metadata["format"] != FORMAT + "-agent" or hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
        raise ValueError("Invalid recurrent ego export")
    agent = RecurrentHSPAgent(AgentConfig.from_dict(metadata["agent_config"]),
                              metadata["observation_shape"], metadata["action_dim"],
                              critic_extra_channels=metadata["critic_extra_channels"])
    parameters = serialization.from_bytes(agent.init(jax.random.PRNGKey(0)), payload)
    return agent, jax.tree.map(jnp.asarray, parameters), metadata
