"""Checkpoint integrity and independent inference, under the GPU launcher."""
import ast
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import tempfile
import unittest

from flax import struct
import jax
import jax.numpy as jnp

from lbf_gpu import checkpoints
from lbf_gpu.agents import AgentConfig, LBFAgent


@struct.dataclass
class ExampleState:
    params: object
    update_count: object
    environment_steps: object


@dataclass(frozen=True)
class ExampleConfig:
    seed: int = 7
    widths: tuple = (8, 8)


class LBFGPUCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run LBF checkpoint tests through the monitored GPU launcher")
        cls.temp_root = Path(__file__).resolve().parents[1] / "tmp" / "lbf_checkpoint_tests"
        cls.temp_root.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=self.temp_root)
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "model.msgpack"
        self.state = ExampleState(
            {"weights": jnp.arange(8, dtype=jnp.float32).reshape(2, 4)},
            jnp.int32(3), jnp.int32(1200))
        self.config = ExampleConfig()

    def test_roundtrip_dataclass_config_and_gpu_placement(self):
        metadata = checkpoints.save_checkpoint(self.path, self.state, self.config)
        template = self.state.replace(params={"weights": jnp.zeros((2, 4))},
                                      update_count=jnp.int32(0), environment_steps=jnp.int32(0))
        restored = checkpoints.load_checkpoint(self.path, template, self.config)
        self.assertEqual(checkpoints.tree_digest(restored), checkpoints.tree_digest(self.state))
        self.assertEqual(metadata["update_count"], 3)
        self.assertEqual(metadata["environment_steps"], 1200)
        for leaf in jax.tree.leaves(restored):
            self.assertEqual({device.platform for device in leaf.devices()}, {"gpu"})
        self.assertEqual(checkpoints.fingerprint(self.config),
                         checkpoints.fingerprint({"seed": 7, "widths": [8, 8]}))

    def test_payload_corruption_is_rejected(self):
        checkpoints.save_checkpoint(self.path, self.state, self.config)
        self.path.write_bytes(self.path.read_bytes() + b"corruption")
        with self.assertRaisesRegex(ValueError, "checksum"):
            checkpoints.load_checkpoint(self.path, self.state, self.config)

    def test_configuration_and_metadata_changes_are_rejected(self):
        checkpoints.save_checkpoint(self.path, self.state, self.config)
        with self.assertRaisesRegex(ValueError, "configuration"):
            checkpoints.load_checkpoint(self.path, self.state, ExampleConfig(seed=8))
        metadata_path = Path(str(self.path) + ".json")
        metadata = json.loads(metadata_path.read_text())
        metadata["config"]["seed"] = 9
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "configuration"):
            checkpoints.load_checkpoint(self.path, self.state, self.config)

    def test_array_schema_and_format_mismatches_are_rejected(self):
        checkpoints.save_checkpoint(self.path, self.state, self.config)
        bad_template = self.state.replace(params={"weights": jnp.zeros((4, 2))})
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            checkpoints.load_checkpoint(self.path, bad_template, self.config)
        metadata_path = Path(str(self.path) + ".json")
        metadata = json.loads(metadata_path.read_text())
        metadata["format"] = "unrelated-training-state"
        metadata_path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "format"):
            checkpoints.load_checkpoint(self.path, self.state, self.config)

    def test_standalone_agent_roundtrip(self):
        agent = LBFAgent(AgentConfig(hidden_sizes=(8, 8)),
                         observation_dim=15, critic_dim=30, action_dim=6)
        params = agent.init(jax.random.PRNGKey(23))
        metadata = checkpoints.export_agent(
            self.path, params, agent, role=0,
            provenance={"method": "HSP S1 LBF adaptation", "environment_steps": 1200},
            value_normalization={"enabled": True, "mean": 0.2, "var": 0.3})
        restored_agent, restored_params, restored_metadata = checkpoints.load_agent(self.path)
        self.assertEqual(restored_agent.config, agent.config)
        self.assertEqual(checkpoints.tree_digest(restored_params), checkpoints.tree_digest(params))
        self.assertEqual(restored_metadata, metadata)
        self.assertFalse(metadata["contains_optimizer"])
        self.assertEqual(set(restored_params), {"actor", "critic"})
        self.assertEqual(restored_agent.observation_dim, 15)
        self.assertEqual(restored_agent.critic_dim, 30)
        self.assertEqual(metadata["value_output"], "normalized")
        self.assertEqual(metadata["value_normalization"],
                         {"enabled": True, "mean": 0.2, "var": 0.3})
        obs = jnp.arange(30, dtype=jnp.float32).reshape(2, 15)
        critic_obs = jnp.arange(60, dtype=jnp.float32).reshape(2, 30)
        mask = jnp.asarray([[True, False, True, False, True, True], [True] * 6])
        expected = (agent.policy(params, obs, mask), agent.value(params, critic_obs))
        actual = (restored_agent.policy(restored_params, obs, mask),
                  restored_agent.value(restored_params, critic_obs))
        self.assertEqual(checkpoints.tree_digest(expected), checkpoints.tree_digest(actual))
        with self.assertRaisesRegex(ValueError, "only actor and critic"):
            checkpoints.export_agent(self.path, {**params, "optimizer": {}}, agent,
                                     role=0, provenance={})
        self.path.write_bytes(self.path.read_bytes() + b"corruption")
        with self.assertRaisesRegex(ValueError, "checksum"):
            checkpoints.load_agent(self.path)

    def test_serialization_module_does_not_import_trainer_or_environment(self):
        tree = ast.parse(inspect.getsource(checkpoints))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        self.assertFalse(any("training" in name or "environment" in name
                             or "hsp_gpu" in name for name in imported))


if __name__ == "__main__":
    unittest.main()
