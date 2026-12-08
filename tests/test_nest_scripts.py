"""Behavioral regression tests for the scripted Counter Circuit partners.

These tests allocate JAX device arrays and only run inside the shared GPU 2
monitor. A normal project-wide test discovery skips them instead of silently
initializing an unbudgeted GPU context.
"""

import os

import pytest


@pytest.fixture
def monitored_jax():
    uuid = os.environ.get("FASTAP_MONITORED_GPU_UUID", "")
    if not uuid.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        pytest.skip("Run through the project's monitored GPU 2 launcher")
    jax = pytest.importorskip("jax")
    pytest.importorskip("jaxmarl")
    assert jax.default_backend() == "gpu"
    return jax


def test_opposing_pot_requests_do_not_form_retreat_cycle(monitored_jax):
    """Replay the real S3V3 deadlock and require a delivered soup.

    A plate carrier occupies the interaction square of an unfinished pot; an
    onion carrier occupies the square of a ready pot. Both need the other's
    square. The original symmetric fallback alternated two positions forever.
    """
    jax = monitored_jax
    import jax.numpy as jnp

    from jaxmarl.environments.overcooked.common import DIR_TO_VEC, OBJECT_INDEX_TO_VEC
    from jaxmarl.environments.overcooked.layouts import overcooked_layouts
    from jaxmarl.environments.overcooked.overcooked import Overcooked

    from nest_motivation.scripts import (
        EMPTY,
        ONION,
        PLATE,
        build_cooperator_policy,
        build_script_policy,
    )

    env = Overcooked(layout=overcooked_layouts["counter_circuit"], max_steps=400)
    script = build_script_policy(env)
    cooperator = build_cooperator_policy(env)
    _, original = env.reset(jax.random.PRNGKey(17))
    padding = (original.maze_map.shape[0] - env.height) // 2
    board = original.maze_map
    for agent in range(2):
        x, y = original.agent_pos[agent]
        board = board.at[y + padding, x + padding].set(OBJECT_INDEX_TO_VEC[EMPTY])
    positions = jnp.asarray([[4, 1], [3, 1]], dtype=jnp.uint32)
    for agent in range(2):
        x, y = positions[agent]
        board = board.at[y + padding, x + padding].set(jnp.asarray([10, 2 * agent, 0], dtype=jnp.uint8))
    board = board.at[padding, padding + 3, 2].set(22)  # one onion in the left pot
    board = board.at[padding, padding + 4, 2].set(0)   # ready soup in the right pot
    state = original.replace(
        agent_pos=positions,
        agent_inv=jnp.asarray([ONION, PLATE]),
        agent_dir_idx=jnp.asarray([0, 0]),
        agent_dir=DIR_TO_VEC[jnp.asarray([0, 0])],
        maze_map=board,
    )

    @jax.jit
    def replay(initial):
        def step(carry, t):
            current, score = carry
            a0, a1 = cooperator(current, 10, 0), script(current, 10, 1)
            _, following, rewards, _, _ = env.step_env(
                jax.random.fold_in(jax.random.PRNGKey(11), t),
                current,
                {"agent_0": a0, "agent_1": a1},
            )
            return (following, score + rewards["agent_0"]), following.agent_pos

        return jax.lax.scan(step, (initial, jnp.float32(0)), jnp.arange(40))

    (final, score), _ = replay(state)
    assert float(score) >= 20.0, "The pair must break the collision cycle and deliver the ready soup"
    assert int(final.step) == 40
