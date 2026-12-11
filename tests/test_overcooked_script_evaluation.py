"""Tiny GPU integration check, not a behavioral or convergence evaluation."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.agents import AgentConfig
from hsp_gpu.ego_agents import RecurrentHSPAgent
from hsp_gpu.environment import HSPEnvironment
from hsp_gpu.official_scripts import GPUOfficialScript
from hsp_gpu.script_evaluation import ScriptEgoEvaluator


class ScriptEgoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run this integration check through the monitored GPU launcher")
        cls.env = HSPEnvironment(horizon=8)
        cls.ego = RecurrentHSPAgent(AgentConfig(hidden_size=8, conv_features=(4, 8, 4)), cls.env.obs_shape)
        cls.params = cls.ego.init(jax.random.PRNGKey(18501))
        cls.script = GPUOfficialScript("place_onion_and_deliver_soup")
        cls.evaluator = ScriptEgoEvaluator(cls.ego, cls.script, cls.env)

    def test_script_carry_and_recurrent_ego_batch_keep_physical_seats_and_reset(self):
        keys = jax.random.split(jax.random.PRNGKey(18502), 2)
        seats = jnp.asarray([False, True])
        data, trace = self.evaluator.batch(self.params["actor"], None, keys, seats)
        jax.block_until_ready((data, trace))
        self.assertEqual(data["task_return"].shape, (2,))
        self.assertEqual(trace["actions"].shape, (2, 8, 2))
        np.testing.assert_array_equal(data["complete_episode"], [True, True])
        np.testing.assert_array_equal(data["finite"], [True, True])
        np.testing.assert_array_equal(data["action_counts"].sum(axis=-1), np.full((2, 2), 8))
        np.testing.assert_array_equal(trace["positions"][:, 0, 0], [[3, 3], [3, 1]])
        np.testing.assert_array_equal(trace["positions"][:, 0, 1], [[3, 1], [3, 3]])
        for leaf in jax.tree.leaves((data, trace)):
            self.assertTrue(all(device.platform == "gpu" for device in leaf.devices()))
        replay, replay_trace = self.evaluator.batch(self.params["actor"], None, keys, seats)
        jax.block_until_ready((replay, replay_trace))
        np.testing.assert_array_equal(replay_trace["actions"], trace["actions"])
        np.testing.assert_array_equal(replay["events"], data["events"])


if __name__ == "__main__":
    unittest.main()
