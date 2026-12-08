"""PPO numerical checks; device work runs only inside the project GPU monitor.

Normal unmonitored pytest runs skip the GPU tests without importing JAX. The
parent launcher can invoke these checks in a reserved worker after it sets the
GPU UUID and JAX allocator budget. This module never enables CUDA itself.
"""

import os
from typing import NamedTuple

import pytest


@pytest.fixture
def monitored_gpu():
    expected = os.environ.get("FASTAP_MONITORED_GPU_UUID", "")
    if not expected.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        pytest.skip("GPU numerics require the shared physical GPU 2 monitor")
    jax = pytest.importorskip("jax")
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        pytest.fail("A monitored GPU worker must not silently use a CPU backend")
    return jax


def test_gae_does_not_leak_a_reset_episode_or_bootstrap_at_terminal(monitored_gpu):
    import jax.numpy as jnp
    import numpy as np
    from nest_motivation.ppo import Transition, generalized_advantages

    # Environment 0 ends at t=0 and then starts an unrelated high-return episode.
    # Environment 1 ends at the last rollout step, so its last_value is ignored.
    rewards = jnp.array([[2.0, 1.0], [100.0, 3.0]])
    values = jnp.array([[1.0, 0.5], [7.0, 0.25]])
    dones = jnp.array([[True, False], [False, True]])
    trajectory = Transition(jnp.zeros((2, 2, 1)), jnp.zeros((2, 2), jnp.int32),
                            jnp.zeros((2, 2)), values, rewards, dones)
    gamma, lam = 0.9, 0.8
    advantage, target = generalized_advantages(trajectory, jnp.array([19.0, 9999.0]), gamma, lam)
    expected = np.array([[1.0, 1.0 + gamma * 0.25 - 0.5 + gamma * lam * (3.0 - 0.25)],
                         [100.0 + gamma * 19.0 - 7.0, 3.0 - 0.25]])
    np.testing.assert_allclose(np.asarray(advantage), expected, atol=1e-5)
    np.testing.assert_allclose(np.asarray(target), expected + np.asarray(values), atol=1e-5)
    modified = trajectory._replace(rewards=rewards.at[1, 0].set(1_000_000.0))
    changed, _ = generalized_advantages(modified, jnp.array([0.0, -9999.0]), gamma, lam)
    assert float(changed[0, 0]) == float(advantage[0, 0])
    assert float(changed[1, 1]) == float(advantage[1, 1])


@pytest.mark.parametrize("partner_id", [16, 17, 18, 19])
def test_shared_partner_sampling_excludes_heldout_style(monitored_gpu, partner_id):
    import numpy as np
    from nest_motivation.ppo import sample_script_ids

    jax = monitored_gpu
    samples = np.asarray(jax.jit(lambda key: sample_script_ids(key, partner_id, 4096))(
        jax.random.PRNGKey(37)))
    allowed = {(partner_id - 16) * 4 + style for style in range(3)}
    assert set(samples.tolist()) == allowed
    assert not np.any(samples % 4 == 3)


@pytest.mark.parametrize("partner_id", [0, 3, 12, 15])
def test_specialist_keeps_its_assigned_cell_including_diagnostic_holdouts(monitored_gpu, partner_id):
    import numpy as np
    from nest_motivation.ppo import sample_script_ids

    actual = np.asarray(sample_script_ids(monitored_gpu.random.PRNGKey(22), partner_id, 64))
    np.testing.assert_array_equal(actual, np.full(64, partner_id))


def test_checkpoint_restores_optimizer_rng_environment_and_next_update(monitored_gpu):
    """Compare the next update of an uninterrupted run with a restored run."""
    import jax.numpy as jnp
    import numpy as np
    from flax import serialization
    from nest_motivation.ppo import PPOConfig, PartnerTrainer

    jax = monitored_gpu

    class ToyState(NamedTuple):
        step: object
        target: object

    class Space:
        n = 6
        shape = (3,)

    class ToyEnv:
        def action_space(self, _):
            return Space()

        def observation_space(self, _):
            return Space()

        def obs(self, state):
            x = jnp.array([state.step / 400.0, state.target / 5.0, 1.0], jnp.float32)
            return {"agent_0": x, "agent_1": x}

        def reset(self, key):
            state = ToyState(jnp.int32(0), jax.random.randint(key, (), 0, 6))
            return self.obs(state), state

        def step(self, key, state, actions):
            # A small stochastic environment tests full-runner restoration without
            # relying on Overcooked script validity or any expensive rollout.
            done = state.step + 1 >= 400
            reward = (actions["agent_0"] == state.target).astype(jnp.float32)
            state = ToyState(jnp.where(done, 0, state.step + 1),
                             jnp.where(done, jax.random.randint(key, (), 0, 6), state.target))
            return (self.obs(state), state, {"agent_0": reward, "agent_1": reward},
                    {"__all__": done}, {"shaped_reward": {"agent_0": jnp.float32(0), "agent_1": jnp.float32(0)}})

    config = PPOConfig(steps_per_partner=64, num_envs=2, rollout_length=4,
                       update_epochs=1, num_minibatches=1, hidden_size=8, eval_batch_size=2)
    trainer = PartnerTrainer(ToyEnv(), lambda state, script_id, agent_index: script_id % 6, config)
    initial = trainer.initialize(jax.random.PRNGKey(55), np.int32(16))
    after_first, _ = trainer.update(initial, np.int32(16))
    jax.block_until_ready(after_first)
    payload = serialization.to_bytes(jax.device_get(after_first))
    restored = jax.device_put(serialization.from_bytes(initial, payload))
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(after_first)):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    uninterrupted, original_stats = trainer.update(after_first, np.int32(16))
    resumed, resumed_stats = trainer.update(restored, np.int32(16))
    jax.block_until_ready((uninterrupted, resumed))
    assert int(resumed.update) == 2
    assert int(resumed.train_state.step) == 2
    for actual, expected in zip(jax.tree.leaves((resumed, resumed_stats)),
                                jax.tree.leaves((uninterrupted, original_stats))):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)
    assert any(not np.array_equal(np.asarray(a), np.asarray(b))
               for a, b in zip(jax.tree.leaves(initial.train_state.params),
                               jax.tree.leaves(resumed.train_state.params)))


def test_normalization_keeps_invalid_rows_missing_and_ratios_above_one():
    # No JAX import/device setup is needed to exercise the result convention.
    import ast
    import math
    from pathlib import Path

    tree = ast.parse((Path(__file__).resolve().parents[1] / "nest_motivation/experiment1.py").read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "normalize")
    namespace = {"math": math}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "normalize", "exec"), namespace)
    raw = [[None] * 20 for _ in range(16)]
    raw[0][0], raw[0][16] = 20.0, 30.0
    raw[1][1], raw[1][17] = 0.0, 5.0
    actual, valid = namespace["normalize"](raw)
    assert actual[0][0] == 1.0 and actual[0][16] == 1.5
    assert actual[0][1] is None
    assert actual[1] == [None] * 20 and actual[2] == [None] * 20
    assert valid[:3] == [True, False, False]
