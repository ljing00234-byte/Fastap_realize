"""BRDiv numerical checks, run only inside the shared GPU reservation.

The objective oracle below follows the two explicit matrix-gap sums in the
authors' implementation. It does not use the algebraic cell coefficients under
test. Ordinary pytest discovery must not initialize a JAX device.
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


def _matrix_oracle(matrix, sp_weight, xp_weight):
    """Independent scalar translation of the official row and column sums."""
    size = len(matrix)
    diagonal = sum(float(matrix[i][i]) for i in range(size)) / size
    row_gap = sum(float(matrix[i][i] - matrix[i][j])
                  for i in range(size) for j in range(size) if i != j)
    column_gap = sum(float(matrix[i][i] - matrix[j][i])
                     for i in range(size) for j in range(size) if i != j)
    return sp_weight * diagonal + xp_weight * (row_gap + column_gap) / (2 * size * (size - 1))


@pytest.mark.parametrize("size", [2, 3])
def test_objective_and_replacement_advantages_match_explicit_matrix_oracle(monitored_gpu, size):
    import jax.numpy as jnp
    import numpy as np
    from nest_motivation.brdiv import brdiv_cell_coefficient, brdiv_objective

    # Unequal diagonals and asymmetric cross-play values detect transposition,
    # averaging, and sign errors that a symmetric all-ones matrix cannot catch.
    matrix = np.array([[10.0, 2.0], [3.0, 8.0]]) if size == 2 else np.array(
        [[7.0, -2.0, 4.0], [1.5, 11.0, 0.5], [3.0, 8.0, 6.0]])
    sp_weight, xp_weight = 2.5, 2.5
    actual = float(brdiv_objective(jnp.asarray(matrix), sp_weight, xp_weight))
    expected = _matrix_oracle(matrix, sp_weight, xp_weight)
    assert actual == pytest.approx(expected, abs=1e-5)
    if size == 2:
        assert actual == pytest.approx(38.75)

    # Replacing one critic entry by an n-step return is the original BRDiv
    # advantage construction. Check every ordered pair, including both XPs.
    delta = 0.125
    for i in range(size):
        for j in range(size):
            changed = matrix.copy()
            changed[i, j] += delta
            matrix_difference = _matrix_oracle(changed, sp_weight, xp_weight) - expected
            coefficient = float(brdiv_cell_coefficient(
                jnp.array([i, j], dtype=jnp.int32), size, sp_weight, xp_weight))
            assert coefficient * delta == pytest.approx(matrix_difference, abs=1e-7)
            assert coefficient > 0 if i == j else coefficient < 0

    # A population permutation cannot change the metric, and a constant matrix
    # has no diversity bonus even when the XP weight is nonzero.
    permutation = np.arange(size)[::-1]
    permuted = matrix[permutation][:, permutation]
    assert float(brdiv_objective(jnp.asarray(permuted), sp_weight, xp_weight)) == pytest.approx(actual)
    assert float(brdiv_objective(jnp.asarray(matrix.T), sp_weight, xp_weight)) == pytest.approx(actual)
    assert float(brdiv_objective(jnp.full((size, size), 7.0), sp_weight, 19.0)) == pytest.approx(17.5)


def test_n_step_return_cuts_terminal_and_keeps_online_target_bootstraps_distinct(monitored_gpu):
    import jax.numpy as jnp
    import numpy as np
    from nest_motivation.brdiv import n_step_returns

    rewards = jnp.array([[2.0, 1.0], [100.0, 3.0]])
    dones = jnp.array([[True, False], [False, True]])
    online = n_step_returns(rewards, dones, jnp.array([19.0, 9000.0]), 0.9)
    target = n_step_returns(rewards, dones, jnp.array([29.0, -9000.0]), 0.9)
    np.testing.assert_allclose(np.asarray(online), [[2.0, 3.7], [117.1, 3.0]], atol=1e-5)
    np.testing.assert_allclose(np.asarray(target), [[2.0, 3.7], [126.1, 3.0]], atol=1e-5)
    changed = n_step_returns(rewards.at[1, 0].set(1_000_000.0), dones,
                            jnp.array([-5000.0, 12345.0]), 0.9)
    assert float(changed[0, 0]) == float(online[0, 0])
    assert float(changed[1, 1]) == float(online[1, 1])


def test_population_requires_actual_self_and_cross_play(monitored_gpu):
    from nest_motivation.brdiv import BRDivConfig

    with pytest.raises(ValueError):
        BRDivConfig(population_size=1).validate()


def test_checkpoint_restores_both_roles_critic_target_rng_and_next_update(monitored_gpu):
    import jax.numpy as jnp
    import numpy as np
    from flax import serialization
    from nest_motivation.brdiv import BRDivConfig, BRDivTrainer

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
            observation = jnp.array([state.step / 3.0, state.target / 5.0, 1.0], jnp.float32)
            return {"agent_0": observation, "agent_1": observation}

        def reset(self, key):
            state = ToyState(jnp.int32(0), jax.random.randint(key, (), 0, 6))
            return self.obs(state), state

        def step(self, key, state, actions):
            done = state.step + 1 >= 3
            # Both policies affect the team reward, but the critic must always
            # learn ordinary (positive) rewards even on cross-play episodes.
            reward = (1.0 + (actions["agent_0"] == state.target).astype(jnp.float32)
                      + (actions["agent_1"] == state.target).astype(jnp.float32))
            state = ToyState(jnp.where(done, 0, state.step + 1),
                             jnp.where(done, jax.random.randint(key, (), 0, 6), state.target))
            return (self.obs(state), state, {"agent_0": reward, "agent_1": reward},
                    {"__all__": done},
                    {"shaped_reward": {"agent_0": jnp.float32(0), "agent_1": jnp.float32(0)}})

    config = BRDivConfig(total_steps=64, population_size=2, num_envs=4,
                        rollout_length=4, hidden_size=8, shaping_coefficient=0.0)
    trainer = BRDivTrainer(ToyEnv(), config)
    initial = trainer.initialize(jax.random.PRNGKey(55))

    # Neither actor may observe the other actor's population identity. Changing
    # that identity while fixing observations must leave its logits unchanged.
    ids = jnp.zeros_like(initial.pair_ids)
    base_logits = trainer.actor_logits(initial.actor_state.params, initial.observations, ids)
    role1_changed = trainer.actor_logits(initial.actor_state.params, initial.observations,
                                        ids.at[:, 1].set(1))
    role0_changed = trainer.actor_logits(initial.actor_state.params, initial.observations,
                                        ids.at[:, 0].set(1))
    np.testing.assert_array_equal(np.asarray(base_logits[:, 0]), np.asarray(role1_changed[:, 0]))
    np.testing.assert_array_equal(np.asarray(base_logits[:, 1]), np.asarray(role0_changed[:, 1]))

    after_first, _ = trainer.update(initial)
    jax.block_until_ready(after_first)
    for actual, online, old_target in zip(jax.tree.leaves(after_first.target_critic_params),
                                          jax.tree.leaves(after_first.critic_state.params),
                                          jax.tree.leaves(initial.target_critic_params)):
        expected = config.target_update_rate * np.asarray(online) + (1 - config.target_update_rate) * np.asarray(old_target)
        np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-6, atol=1e-7)
    payload = serialization.to_bytes(jax.device_get(after_first))
    restored = jax.device_put(serialization.from_bytes(initial, payload))
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(after_first)):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    uninterrupted, original_stats = trainer.update(after_first)
    resumed, resumed_stats = trainer.update(restored)
    jax.block_until_ready((uninterrupted, resumed))
    assert int(resumed.update) == 2
    assert int(resumed.actor_state.step) == 2
    assert int(resumed.critic_state.step) == 2
    for actual, expected in zip(jax.tree.leaves((resumed, resumed_stats)),
                                jax.tree.leaves((uninterrupted, original_stats))):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)
    for state_name in ("actor_state", "critic_state"):
        assert any(not np.array_equal(np.asarray(a), np.asarray(b))
                   for a, b in zip(jax.tree.leaves(getattr(initial, state_name).params),
                                   jax.tree.leaves(getattr(resumed, state_name).params)))
    assert any(not np.array_equal(np.asarray(a), np.asarray(b))
               for a, b in zip(jax.tree.leaves(initial.target_critic_params),
                               jax.tree.leaves(resumed.target_critic_params)))
