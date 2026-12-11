"""Disk boundary for LBF recurrent ego states and actor/critic exports."""
from dataclasses import asdict
import hashlib
from pathlib import Path

from .checkpoints import _json_value, _read, _restore, _write, fingerprint

FORMAT = "lbf-hsp-ego-rnn-v1"


def save_checkpoint(path, state, configuration):
    """Retain native Jumanji state, optimizer, carry, frozen pool and RNG."""
    import jax
    from flax import serialization
    host = jax.device_get(state)
    leaves, structure = jax.tree.flatten(host)
    payload = serialization.to_bytes(leaves)
    configuration = _json_value(configuration)
    metadata = dict(format=FORMAT, configuration=configuration,
                    configuration_sha256=fingerprint(configuration),
                    payload_sha256=hashlib.sha256(payload).hexdigest(),
                    state_encoding="pytree-leaves-v1", tree_structure=str(structure),
                    update_count=int(host.update_count), environment_steps=int(host.environment_steps))
    _write(path, payload, metadata)
    return metadata


def load_checkpoint(path, template, configuration):
    import jax
    payload, metadata = _read(path, FORMAT)
    expected = fingerprint(configuration)
    if (metadata.get("configuration_sha256") != expected
            or fingerprint(metadata.get("configuration")) != expected):
        raise ValueError("LBF ego checkpoint configuration or provenance changed")
    leaves, structure = jax.tree.flatten(template)
    if metadata.get("state_encoding") != "pytree-leaves-v1" or metadata.get("tree_structure") != str(structure):
        raise ValueError("LBF ego checkpoint tree structure/encoding mismatch")
    state = jax.tree.unflatten(structure, _restore(leaves, payload))
    if (int(state.update_count) != metadata.get("update_count")
            or int(state.environment_steps) != metadata.get("environment_steps")):
        raise ValueError("LBF ego checkpoint counter mismatch")
    return state


def export_agent(path, params, agent, *, provenance, value_normalization):
    import jax
    from flax import serialization
    if set(params) != {"actor", "critic"} or agent.architecture != "mlp_gru":
        raise ValueError("Expected only LBF recurrent actor and critic parameters")
    normalization = _json_value(value_normalization)
    payload = serialization.to_bytes(jax.device_get(params))
    metadata = dict(format=FORMAT + "-agent", architecture="mlp_gru", recurrent_layers=1,
                    agent_config=_json_value(asdict(agent.config)),
                    observation_dim=agent.observation_dim, critic_dim=agent.critic_dim,
                    action_dim=agent.action_dim, logical_role=1, critic_policy_id_fields=2,
                    payload_sha256=hashlib.sha256(payload).hexdigest(),
                    provenance=_json_value(provenance), contains_optimizer=False,
                    value_normalization=normalization,
                    value_output="normalized" if normalization["enabled"] else "training_return",
                    inference_note="Reset actor carry per episode; actor input contains no policy IDs.")
    _write(path, payload, metadata)
    return metadata


def load_agent(path):
    import jax
    from .ego_agents import EgoAgentConfig, RecurrentLBFAgent
    payload, metadata = _read(path, FORMAT + "-agent")
    if (metadata.get("architecture") != "mlp_gru" or metadata.get("recurrent_layers") != 1
            or metadata.get("contains_optimizer") is not False
            or metadata.get("logical_role") != 1 or metadata.get("critic_policy_id_fields") != 2):
        raise ValueError("Unsupported LBF recurrent ego export metadata")
    agent = RecurrentLBFAgent(EgoAgentConfig(**metadata["agent_config"]),
                               observation_dim=metadata["observation_dim"],
                               action_dim=metadata["action_dim"])
    if metadata.get("critic_dim") != agent.critic_dim:
        raise ValueError("LBF recurrent critic dimension mismatch")
    parameters = _restore(agent.init(jax.random.PRNGKey(0)), payload)
    return agent, parameters, metadata
