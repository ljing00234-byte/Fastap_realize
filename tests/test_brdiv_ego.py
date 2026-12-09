"""Frozen-pool ego invariants; numerical work requires the shared GPU monitor."""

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


def make_toy_trainer(jax, rollout_length=1, eval_batch_size=3):
    import jax.numpy as jnp
    from nest_motivation.brdiv import Actor
    from nest_motivation.brdiv_ego import FrozenPoolTrainer
    from nest_motivation.ppo import PPOConfig

    class State(NamedTuple):
        step: object
        target: object

    class Space:
        n = 6
        shape = (3,)

    class Environment:
        def action_space(self, _):
            return Space()

        def observation_space(self, _):
            return Space()

        def obs(self, state):
            # Distinct canonical observations make accidental role swapping visible.
            return {"agent_0": jnp.array([state.step / 3, state.target / 5, 1.0]),
                    "agent_1": jnp.array([state.step / 3, state.target / 5, -1.0])}

        def reset(self, key):
            state = State(jnp.int32(0), jax.random.randint(key, (), 0, 6))
            return self.obs(state), state

        def step(self, key, state, actions):
            done = state.step + 1 >= 3
            reward = (1.0 + (actions["agent_0"] == state.target).astype(jnp.float32)
                      + (actions["agent_1"] == state.target).astype(jnp.float32))
            following = State(jnp.where(done, 0, state.step + 1),
                              jnp.where(done, jax.random.randint(key, (), 0, 6), state.target))
            return (self.obs(following), following,
                    {"agent_0": reward, "agent_1": reward}, {"__all__": done},
                    {"shaped_reward": {"agent_0": jnp.float32(0), "agent_1": jnp.float32(0)}})

    actor = Actor(8, 6)
    frozen = jax.vmap(lambda key: actor.init(key, jnp.zeros(3)))(
        jax.random.split(jax.random.PRNGKey(29), 8))
    # Tag all eight member outputs separately; no learned coincidence can hide a
    # wrong member index. Six-action vectors remain unique for members 6 and 7.
    frozen = jax.tree.map(jnp.zeros_like, frozen)
    frozen["params"]["policy"]["bias"] = jnp.arange(8)[:, None] * 10 + jnp.arange(6)[None, :]
    config = PPOConfig(steps_per_partner=1024, num_envs=8, rollout_length=rollout_length,
                       update_epochs=1, num_minibatches=1, hidden_size=8,
                       shaping_coefficient=0.0, eval_batch_size=eval_batch_size)
    return FrozenPoolTrainer(Environment(), actor, frozen, config)


def test_teammates_are_sampled_uniformly_only_at_episode_boundaries(monitored_gpu):
    import jax.numpy as jnp
    import numpy as np
    from nest_motivation.brdiv_ego import sample_member_ids, resample_finished_members

    jax = monitored_gpu
    count = 16384
    old = jnp.arange(count, dtype=jnp.int32) % 8
    done = jnp.arange(count) % 2 == 0
    key = jax.random.PRNGKey(91)
    candidate = np.asarray(sample_member_ids(key, count, 8))
    actual = np.asarray(resample_finished_members(key, old, done, 8))
    np.testing.assert_array_equal(actual[1::2], np.asarray(old)[1::2])
    np.testing.assert_array_equal(actual[::2], candidate[::2])
    counts = np.bincount(candidate, minlength=8)
    # A generous, deterministic check catches unintended subset/weighted sampling.
    assert np.all(np.abs(counts - count / 8) < 0.15 * count / 8)


def test_all_eight_role1_actors_route_correctly_without_ego_identity_leak(monitored_gpu):
    import jax.numpy as jnp
    import numpy as np

    trainer = make_toy_trainer(monitored_gpu)
    initial = trainer.initialize(monitored_gpu.random.PRNGKey(5))
    ids = jnp.array([7, 0, 6, 1, 5, 2, 4, 3], jnp.int32)
    logits = np.asarray(trainer.teammate_logits(initial.observations[:, 1], ids))
    np.testing.assert_array_equal(logits, np.asarray(ids)[:, None] * 10 + np.arange(6)[None, :])
    assert initial.train_state.params["params"]["actor_0"]["kernel"].shape[0] == 3
    assert initial.train_state.params["params"]["critic_0"]["kernel"].shape[0] == 3

    fixed = initial.observations[0]
    ego_outputs = []
    for member in range(8):
        pair = jnp.array([member + 100, member], jnp.int32)
        actual = np.asarray(trainer.actor_logits(initial.train_state.params, fixed, pair))
        ego_outputs.append(actual[0])
        np.testing.assert_array_equal(actual[1], member * 10 + np.arange(6))
    np.testing.assert_array_equal(np.asarray(ego_outputs), np.repeat([ego_outputs[0]], 8, axis=0))
    changed_partner_obs = fixed.at[1].set(jnp.array([999.0, -999.0, 10.0]))
    changed = trainer.actor_logits(initial.train_state.params, changed_partner_obs, jnp.array([-1, 7]))
    np.testing.assert_array_equal(np.asarray(changed[0]), ego_outputs[0])


def test_rollout_holds_members_until_done_and_updates_only_ego(monitored_gpu):
    import jax.numpy as jnp
    import numpy as np

    jax = monitored_gpu
    trainer = make_toy_trainer(jax)
    initial = trainer.initialize(jax.random.PRNGKey(7))._replace(member_ids=jnp.arange(8, dtype=jnp.int32))
    frozen_before = jax.tree.map(lambda x: np.asarray(x).copy(), trainer.teammate_params)
    current = initial
    for _ in range(2):
        current, stats = trainer.update(current)
        jax.block_until_ready(current)
        np.testing.assert_array_equal(np.asarray(current.member_ids), np.arange(8))
        assert int(stats["completed_episodes"]) == 0
        np.testing.assert_array_equal(np.asarray(stats["member_environment_steps"]), np.ones(8))
    # The next transition finishes all eight toy episodes. Its data and reward
    # must be charged to the OLD teammate, then IDs may change for reset states.
    member_key = jax.random.split(current.rng, 5)[4]
    expected_ids = jax.random.randint(member_key, (8,), 0, 8, dtype=jnp.int32)
    current, stats = trainer.update(current)
    jax.block_until_ready(current)
    np.testing.assert_array_equal(np.asarray(current.member_ids), np.asarray(expected_ids))
    np.testing.assert_array_equal(np.asarray(stats["member_completed_episodes"]), np.ones(8))
    assert int(stats["completed_episodes"]) == 8
    assert float(stats["member_episode_return_sums"].sum()) == pytest.approx(float(stats["episode_return_sum"]))
    assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(
        jax.tree.leaves(initial.train_state.params), jax.tree.leaves(current.train_state.params)))
    for before, after in zip(jax.tree.leaves(frozen_before), jax.tree.leaves(trainer.teammate_params)):
        np.testing.assert_array_equal(before, np.asarray(after))
    assert current.train_state.params.keys() == initial.train_state.params.keys()


def test_checkpoint_restores_rng_members_environment_optimizer_and_next_update(monitored_gpu):
    import numpy as np
    from flax import serialization

    jax = monitored_gpu
    trainer = make_toy_trainer(jax, rollout_length=4)
    initial = trainer.initialize(jax.random.PRNGKey(45))
    first, _ = trainer.update(initial)
    jax.block_until_ready(first)
    payload = serialization.to_bytes(jax.device_get(first))
    restored = jax.device_put(serialization.from_bytes(initial, payload))
    uninterrupted, original_stats = trainer.update(first)
    resumed, restored_stats = trainer.update(restored)
    jax.block_until_ready((uninterrupted, resumed))
    for actual, expected in zip(jax.tree.leaves((resumed, restored_stats)),
                                jax.tree.leaves((uninterrupted, original_stats))):
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)
    assert int(resumed.update) == 2
    assert int(resumed.train_state.step) == 2


def test_evaluation_excludes_padding_and_pairs_episode_keys_across_members(monitored_gpu):
    import numpy as np

    trainer = make_toy_trainer(monitored_gpu, eval_batch_size=3)
    initial = trainer.initialize(monitored_gpu.random.PRNGKey(1))
    calls = []

    def measured_stub(params, keys, pair, controllers):
        calls.append((np.asarray(keys), np.asarray(pair), np.asarray(controllers)))
        return {"return": np.array([0.0, 20.0, 100.0]),
                "events": np.zeros((3, 2, 7)), "actions": np.zeros((3, 2, 6)),
                "entropy": np.zeros((3, 2)), "shaped_return": np.zeros((3, 2))}

    trainer._evaluate = measured_stub
    result = trainer.evaluate_cells(initial.train_state.params, [0, 7], episodes=5,
                                    seed=1234, ego_mode="stay")
    assert result[0]["returns"] == [0.0, 20.0, 100.0, 0.0, 20.0]
    assert result[0]["mean"] == 28.0
    assert result[0]["positive_episode_fraction"] == 0.6
    assert result[0]["episodes"] == 5
    np.testing.assert_array_equal(calls[0][0], calls[2][0])
    np.testing.assert_array_equal(calls[1][0], calls[3][0])
    for _, pair, controllers in calls:
        np.testing.assert_array_equal(controllers, [1, 0])
        assert pair[0] == -1 and pair[1] in (0, 7)
