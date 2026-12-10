"""HSP algorithm-preservation and LBF reward-boundary regression checks."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.training import PPOConfig, S1Trainer, generalized_advantages
from lbf_gpu import LBFConfig, LBFEnvironment
from lbf_gpu.agents import AgentConfig, LBFAgent
from lbf_gpu.rewards import RewardConfig, collection_features, compute_rewards
from lbf_gpu.training import HSPEnvironmentAdapter, LBFS1Trainer
from lbf_gpu.checkpoints import save_checkpoint, load_checkpoint, tree_digest


class LBFTrainingTests(unittest.TestCase):
    def test_saved_ppo_settings_only_change_environment_batch(self):
        root = Path(__file__).resolve().parents[1]
        settings = json.loads((root / "configs/lbf_hsp_first_teammate.json").read_text())
        actual = asdict(PPOConfig(**settings["ppo"]))
        expected = asdict(PPOConfig())
        self.assertEqual({k for k in actual if actual[k] != expected[k]}, {"num_envs"})

    def test_event_once_and_only_biased_role_has_hidden_utility(self):
        env = LBFEnvironment(LBFConfig())
        _, before = env.reset(jax.random.PRNGKey(3))
        target = int(jnp.argmin(before.food_items.position[:, 1] * 7 + before.food_items.position[:, 0]))
        after = before.replace(food_items=before.food_items.replace(eaten=before.food_items.eaten.at[target].set(True)))
        features = collection_features(before, after, 7)
        reward, parts = compute_rewards(features, jnp.float32(1/6), RewardConfig().weights(), jnp.zeros(2))
        np.testing.assert_allclose(reward, [1/6 + .05, 1/6], rtol=1e-6)
        np.testing.assert_allclose(parts["hidden_events"], [.05, 0])
        np.testing.assert_array_equal(collection_features(after, after, 7), jnp.zeros((2, 1)))

    def test_final_collection_event_survives_auto_reset(self):
        env = LBFEnvironment(LBFConfig())
        adapter = HSPEnvironmentAdapter(env)
        _, state = env.reset(jax.random.PRNGKey(5))
        state = state.replace(
            agents=state.agents.replace(position=jnp.array([[3, 2], [3, 4]]), level=jnp.array([1, 1])),
            food_items=state.food_items.replace(position=jnp.array([[3, 3], [1, 5], [5, 5]]),
                                               level=jnp.array([2, 2, 2]), eaten=jnp.array([False, True, True])))
        _, following, reward, done, info = adapter.step(jax.random.PRNGKey(6), state, jnp.array([5, 5]))
        self.assertTrue(bool(done))
        self.assertEqual(int(following.step_count), 0)
        np.testing.assert_array_equal(info["features"], jnp.ones((2, 1)))
        self.assertGreater(float(reward), 0)

    def test_hsp_episode_boundary_does_not_bootstrap_reset(self):
        reward = jnp.array([[[2.]], [[3.]]])
        values = jnp.array([[[1.]], [[50.]]])
        done = jnp.array([[True], [True]])
        _, targets = generalized_advantages(reward, values, done, jnp.array([[999.]]), .99, .95)
        np.testing.assert_array_equal(targets, reward)

    def test_injected_reward_matches_legacy_hsp_update(self):
        # Padding LBF events into the old 13-event interface must produce the
        # same rollout, optimizer state and parameter update. This tests the
        # numerical core, not merely implementation-shaped assertions.
        env = LBFEnvironment(LBFConfig())
        adapter = HSPEnvironmentAdapter(env)

        class PaddedAdapter:
            obs_shape, action_dim, horizon = adapter.obs_shape, adapter.action_dim, adapter.horizon
            reset = adapter.reset

            def step(self, key, state, actions):
                obs, following, reward, done, info = adapter.step(key, state, actions)
                info = {**info, "features": jnp.pad(info["features"], ((0, 0), (0, 12)))}
                return obs, following, reward, done, info

        config = PPOConfig(num_envs=2, rollout_length=4, update_epochs=2)
        agent = LBFAgent(AgentConfig(hidden_sizes=(8, 8)))
        adapted = LBFS1Trainer(agent, env, config)
        weights = jnp.zeros((2, 14)).at[0, 0].set(.05).at[:, -1].set(1.)
        legacy = S1Trainer(agent, PaddedAdapter(), config, weights)
        initial = adapted.initialize(jax.random.PRNGKey(17))
        before = initial.train_states
        actual, metrics = adapted.update(initial)
        expected, reference_metrics = legacy.update(legacy.initialize(jax.random.PRNGKey(17)))
        for a, b in zip(jax.tree.leaves(actual.train_states), jax.tree.leaves(expected.train_states), strict=True):
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
            self.assertTrue(np.isfinite(np.asarray(a)).all())
        for role in (0, 1):
            self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(
                jax.tree.leaves(before[role].actor_params), jax.tree.leaves(actual.train_states[role].actor_params), strict=True)))
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "training_reward_mean"):
            np.testing.assert_allclose(metrics[key], reference_metrics[key], rtol=2e-5, atol=2e-6)
        # A real rollout contains the native chex/Jumanji State, not only Flax
        # dataclasses. Exact resume must retain it along with RNG and Adam.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native_state.msgpack"
            save_checkpoint(path, actual, asdict(config))
            restored = load_checkpoint(path, actual, asdict(config))
            self.assertEqual(tree_digest(restored), tree_digest(actual))
            continued, _ = adapted.update(actual)
            replayed, _ = adapted.update(restored)
            self.assertEqual(tree_digest(continued), tree_digest(replayed))


if __name__ == "__main__":
    unittest.main()
