"""GPU rollout validation for all sixteen controlled Overcooked teammates."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time


def validate_grid(run_dir, episodes=8, seed=7001):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jaxmarl.environments.overcooked import Overcooked
    from jaxmarl.environments.overcooked.layouts import overcooked_layouts
    from nest_motivation.scripts import (
        build_cooperator_policy, build_script_policy, grid_metadata, ROLE_EVENT_NAMES,
        EMPTY, ONION, ONION_PILE, PLATE, DISH, POT, WALL, GOAL, INTERACT,
    )

    if jax.default_backend() != "gpu":
        raise RuntimeError("Script validation must run on the monitored GPU")
    if episodes < 1:
        raise ValueError("episodes must be positive")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    env = Overcooked(layout=overcooked_layouts["counter_circuit"], max_steps=400, random_reset=False)
    script = build_script_policy(env)
    cooperator = build_cooperator_policy(env)
    source = Path(__file__).with_name("scripts.py")
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    script_ids = jnp.repeat(jnp.arange(16, dtype=jnp.int32), episodes)
    episode_keys = jax.random.split(jax.random.PRNGKey(seed), episodes)
    # Paired starts/orientations across all script variants.
    keys = jnp.tile(episode_keys, (16, 1))

    def one_episode(key, script_id):
        key, reset_key = jax.random.split(key)
        _, state = env.reset(reset_key)

        def step(carry, _):
            rng, state = carry
            rng, step_key = jax.random.split(rng)
            a0 = cooperator(state, script_id, 0)
            a1 = script(state, script_id, 1)
            _, following, reward, _, _ = env.step_env(step_key, state, {"agent_0": a0, "agent_1": a1})
            before, after = state.agent_inv[1], following.agent_inv[1]
            front = state.agent_pos[1].astype(jnp.int32) + state.agent_dir[1].astype(jnp.int32)
            padding = (state.maze_map.shape[0] - env.height) // 2
            front_object = state.maze_map[front[1] + padding, front[0] + padding, 0]
            events = jnp.asarray([
                (before == EMPTY) & (after == ONION) & (front_object == ONION_PILE),
                (before == EMPTY) & (after == ONION) & (front_object == ONION),
                (before == ONION) & (after == EMPTY) & (front_object == POT),
                (before == ONION) & (after == EMPTY) & (front_object == WALL),
                (before == EMPTY) & (after == PLATE),
                (before == PLATE) & (after == DISH),
                (before == DISH) & (after == EMPTY) & (front_object == GOAL),
            ], dtype=jnp.int32) * (a1 == INTERACT)
            record = (reward["agent_0"], state.agent_pos, state.agent_inv,
                      jnp.stack((a0, a1)), state.agent_dir_idx, events)
            return (rng, following), record

        _, records = jax.lax.scan(step, (key, state), None, length=400)
        return records

    started = time.monotonic()
    records = jax.jit(jax.vmap(one_episode))(keys, script_ids)
    jax.block_until_ready(records)
    elapsed = time.monotonic() - started
    rewards, positions, inventories, actions, directions, events = map(np.asarray, records)
    returns = rewards.sum(axis=1).reshape(16, episodes)
    event_counts = events.sum(axis=1).reshape(16, episodes, len(ROLE_EVENT_NAMES))
    permissions_valid = bool(
        (event_counts[:4, :, [2, 4, 5, 6]] == 0).all()
        and (event_counts[4:8, :, 0] == 0).all()
        and (event_counts[12:16, :, :4] == 0).all())
    passed = bool((returns > 0).all()) and permissions_valid
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_digest:
        raise RuntimeError("Script source changed during validation; repeat on a fixed version")
    metadata = grid_metadata()
    report = {
        "schema_version": 1,
        "status": "passed" if passed else "needs_script_revision",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": "Overcooked/counter_circuit", "horizon": 400,
        "reset": "fixed layout agent positions; randomized orientations; empty inventories and pots",
        "seed": seed, "episodes_per_script": episodes,
        "backend": jax.default_backend(), "device": str(jax.devices()[0]),
        "script_source_sha256": source_digest,
        "wall_seconds_including_compilation": elapsed,
        "environment_steps": int(16 * episodes * 400),
        "passed_script_count": int(np.count_nonzero((returns > 0).all(axis=1))),
        "grid": metadata,
        "episode_returns": returns.tolist(),
        "mean_returns": returns.mean(axis=1).tolist(),
        "successful_episodes": (returns > 0).sum(axis=1).tolist(),
        "role_permissions_valid": permissions_valid,
        "role_event_names": list(ROLE_EVENT_NAMES),
        "role_event_counts": event_counts.tolist(),
        "interpretation": "Positive return with a hand-coded complementary partner verifies task feasibility only; it does not establish response-equivalence classes or PPO convergence.",
    }
    (run_dir / "grid_validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    np.savez_compressed(run_dir / "grid_validation_trajectories.npz", rewards=rewards,
                        positions=positions, inventories=inventories, actions=actions,
                        directions=directions, returns=returns, role_events=events)
    print(json.dumps({k: report[k] for k in ("status", "passed_script_count", "mean_returns", "wall_seconds_including_compilation")}), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7001)
    args = parser.parse_args(argv)
    result = validate_grid(args.run_dir, args.episodes, args.seed)
    if result["status"] != "passed":
        raise SystemExit("Some scripted pairs cannot complete the task; revise them before PPO training.")


if __name__ == "__main__":
    main()
