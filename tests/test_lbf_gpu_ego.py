"""Monitored GPU checks for the LBF recurrent-ego adaptation boundary."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.ego_training import FrozenPoolEgoTrainer
from hsp_gpu.training import PPOConfig
from lbf_gpu import LBFConfig, LBFEnvironment
from lbf_gpu.agents import AgentConfig, LBFAgent
from lbf_gpu.checkpoints import tree_digest
from lbf_gpu.ego_agents import EgoAgentConfig, RecurrentLBFAgent, make_critic_observation
from lbf_gpu.ego_training import LBFFrozenPoolEgoTrainer
from lbf_gpu.ego_evaluation import build_ego_evaluator
from lbf_gpu.ego_checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent
from lbf_gpu.evaluation import build_evaluator


class LBFEgoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("LBF ego checks require monitored physical GPU 2")

    def agents(self):
        return (RecurrentLBFAgent(EgoAgentConfig(hidden_sizes=(8, 8), hidden_size=8)),
                LBFAgent(AgentConfig(hidden_sizes=(8, 8))))

    def trainer(self):
        ego, partner = self.agents()
        env = LBFEnvironment(LBFConfig(horizon=4))
        pool = jax.tree.map(lambda *v: jnp.stack(v),
                            *(partner.init(jax.random.PRNGKey(80+i))["actor"] for i in range(2)))
        cfg = PPOConfig(num_envs=2, rollout_length=4, update_epochs=1)
        return LBFFrozenPoolEgoTrainer(ego, partner, env, cfg, pool,
                                       recurrent_chunk_length=2), cfg

    def test_vector_sequence_matches_steps_and_resets_carry(self):
        ego, _ = self.agents()
        params = ego.init(jax.random.PRNGKey(3))
        obs = jax.random.normal(jax.random.PRNGKey(4), (4, 2, 15))
        masks = jnp.array([[0., 0.], [1., 1.], [0., 1.], [1., 1.]])
        carry = ego.initial_carry((2,))[0]
        expected = []
        for i in range(4):
            logits, carry = ego.policy(params, obs[i], carry, masks[i])
            expected.append(logits)
        actual, final = ego.actor_sequence(params, obs, ego.initial_carry((2,))[0], masks)
        np.testing.assert_allclose(actual, jnp.stack(expected), atol=1e-6)
        np.testing.assert_allclose(final, carry, atol=1e-6)
        reset, _ = ego.policy(params, obs[2, :1], jnp.zeros((1, 8)), jnp.ones(1))
        np.testing.assert_allclose(actual[2, :1], reset, atol=1e-6)
        critic = make_critic_observation(obs, -obs, jnp.full((4, 2), .75))
        self.assertEqual(critic.shape, (4, 2, 32))
        np.testing.assert_array_equal(critic[..., 15], -1.)
        np.testing.assert_array_equal(critic[..., -1], .75)

    def test_frozen_pool_and_checkpoint_preserve_exact_continuation(self):
        trainer, config = self.trainer()
        before = trainer.initialize(jax.random.PRNGKey(6))
        after, metrics = trainer.update(before)
        jax.block_until_ready(after)
        self.assertEqual(tree_digest(before.partner_actor_params), tree_digest(after.partner_actor_params))
        self.assertNotEqual(tree_digest(before.train_state.actor_params), tree_digest(after.train_state.actor_params))
        self.assertTrue(np.isfinite(np.asarray(metrics["policy_loss"])))
        self.assertEqual(float(metrics["dense_reward_mean"]), 0.)
        self.assertEqual(int(after.environment_steps), 8)
        self.assertAlmostEqual(trainer.success_return_threshold, .5-1e-6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"state.msgpack"
            save_checkpoint(path, after, asdict(config))
            restored = load_checkpoint(path, after, asdict(config))
            self.assertEqual(tree_digest(after), tree_digest(restored))
            next_a, metrics_a = trainer.update(after)
            next_b, metrics_b = trainer.update(restored)
            self.assertEqual(tree_digest((next_a, metrics_a)), tree_digest((next_b, metrics_b)))
            export = Path(directory)/"ego.msgpack"
            export_agent(export, trainer.parameters(after), trainer.agent,
                         provenance={"test": True}, value_normalization={"enabled": True})
            loaded, params, metadata = load_agent(export)
            self.assertEqual(metadata["architecture"], "mlp_gru")
            self.assertEqual(loaded.critic_dim, 32)
            self.assertEqual(tree_digest(params), tree_digest(trainer.parameters(after)))

    def test_success_threshold_only_changes_reporting_not_learning(self):
        from tests.test_hsp_ego_training import TinyAgent, TinyRecurrentAgent
        from tests.test_hsp_training import TinyEnvironment
        partner = TinyAgent()
        pool = jax.tree.map(lambda x: x[None], partner.init(jax.random.PRNGKey(8))["actor"])
        cfg = PPOConfig(num_envs=2, rollout_length=6, update_epochs=1)
        args = (TinyRecurrentAgent(), partner, TinyEnvironment(), cfg, pool)
        default = FrozenPoolEgoTrainer(*args, recurrent_chunk_length=2)
        adapted = FrozenPoolEgoTrainer(*args, recurrent_chunk_length=2, success_return_threshold=-1.)
        self.assertEqual(default.success_return_threshold, 20.)
        reference, refmetrics = default.update(default.initialize(jax.random.PRNGKey(9)))
        actual, metrics = adapted.update(adapted.initialize(jax.random.PRNGKey(9)))
        self.assertEqual(tree_digest(reference.train_state), tree_digest(actual.train_state))
        np.testing.assert_array_equal(metrics["partner_success_counts"], metrics["partner_episode_counts"])
        self.assertEqual(float(refmetrics["partner_success_counts"].sum()), 0.)
        with self.assertRaises(ValueError):
            FrozenPoolEgoTrainer(*args, recurrent_chunk_length=2, success_return_threshold=float("nan"))

    def test_evaluator_matches_existing_pair_streams_without_second_episode(self):
        env = LBFEnvironment(LBFConfig(horizon=4))
        _, partner = self.agents()
        params = [partner.init(jax.random.PRNGKey(30+i)) for i in range(2)]

        class FeedForwardAsRecurrent:
            observation_dim, action_dim = 15, 6

            @staticmethod
            def initial_carry(shape):
                return jnp.zeros(tuple(shape)+(1,)), jnp.zeros(tuple(shape)+(1,))

            @staticmethod
            def policy(parameters, obs, carry, masks):
                return partner.policy(parameters, obs), carry+1

        evaluate = build_ego_evaluator(env, FeedForwardAsRecurrent(), partner, episodes_per_role=2)
        result = evaluate(params[1], params[0], 101)
        reference = build_evaluator(env, partner, episodes_per_role=2, include_controls=False)(params, 101)
        self.assertEqual(result["summary"]["n_episodes"], 4)
        for actual, expected in zip(result["episodes"], reference["conditions"]["trained_pair"]["episodes"], strict=True):
            for field in ("board_id", "initial_agent_positions", "food_positions", "team_return",
                          "native_agent_returns", "food_collected", "completed", "episode_length"):
                self.assertEqual(actual[field], expected[field])
            self.assertLessEqual(actual["episode_length"], 4)
        self.assertTrue(result["all_arrays_on_gpu"])


if __name__ == "__main__":
    unittest.main()
