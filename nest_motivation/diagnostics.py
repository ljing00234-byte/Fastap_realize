"""Read-only, GPU rollout diagnostics for saved NEST partner policies.

Only the partner's training cells are evaluated. These behavioral measurements
identify candidate failure modes; they do not establish optimality or convergence.
Launch through the project's monitored physical GPU 2 entry point.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from .experiment1 import (ROOT, atomic_json, implementation_digests, make_environment,
                          partner_label, require_monitored_gpu, script_digest,
                          training_cells, utc_now)
from .ppo import ActorCritic
from .scripts import (DISH, EMPTY, GOAL, INTERACT, ONION, ONION_PILE, PLATE,
                      POT, ROLE_EVENT_NAMES, STAY, build_script_policy)


def build_diagnostic_rollout(env, network, script_policy):
    """Batch episodes on the GPU and retain small per-episode accumulators."""
    def one_episode(params, key, script_id, controller):
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key)
        totals = {
            "sparse_return": jnp.float32(0),
            "shaped_returns": jnp.zeros(2),
            "action_counts": jnp.zeros((2, 6)),
            "learner_entropy_sum": jnp.float32(0),
            "movement_attempts": jnp.zeros(2),
            "movement_without_displacement": jnp.zeros(2),
            "interactions": jnp.zeros(2),
            "interactions_without_inventory_change": jnp.zeros(2),
            "event_counts": jnp.zeros((2, len(ROLE_EVENT_NAMES))),
            "position_counts": jnp.zeros((2, env.width * env.height)),
            "inventory_counts": jnp.zeros((2, 10)),
        }

        def step(carry, _):
            rng, observations, before, sums = carry
            rng, action_key, step_key = jax.random.split(rng, 3)
            logits, _ = network.apply(params, observations["agent_0"].reshape(-1))
            learned_action = jax.random.categorical(action_key, logits).astype(jnp.int32)
            random_action = jax.random.randint(action_key, (), 0, 6)
            learned = jnp.where(controller == 0, learned_action,
                                jnp.where(controller == 1, STAY, random_action))
            scripted = script_policy(before, script_id, 1)
            actions = jnp.stack((learned, scripted))
            following_obs, following, rewards, _, info = env.step_env(
                step_key, before, {"agent_0": learned, "agent_1": scripted})
            # step_env keeps the terminal state, avoiding reset artifacts at t=400.
            unchanged_pos = jnp.all(before.agent_pos == following.agent_pos, axis=-1)
            unchanged_inv = before.agent_inv == following.agent_inv
            movement = actions < 4
            interacts = actions == INTERACT
            front = before.agent_pos.astype(jnp.int32) + before.agent_dir.astype(jnp.int32)
            border = (before.maze_map.shape[0] - env.height) // 2
            obj = before.maze_map[front[:, 1] + border, front[:, 0] + border, 0]
            held, held_next = before.agent_inv, following.agent_inv
            # Agent 0 interacts before agent 1. A counter can acquire or lose
            # its onion between those interactions, so classify successful
            # inventory transfers by excluding the immutable source/pot tiles.
            # Requiring the pre-step map to show ONION/WALL would miss a
            # same-step handoff even though the observed inventory changed.
            events = jnp.stack((
                (held == EMPTY) & (held_next == ONION) & (obj == ONION_PILE),
                (held == EMPTY) & (held_next == ONION) & (obj != ONION_PILE),
                (held == ONION) & (held_next == EMPTY) & (obj == POT),
                (held == ONION) & (held_next == EMPTY) & (obj != POT),
                (held == EMPTY) & (held_next == PLATE),
                (held == PLATE) & (held_next == DISH),
                (held == DISH) & (held_next == EMPTY) & (obj == GOAL),
            ), axis=-1) * interacts[:, None]
            probabilities = jax.nn.softmax(logits)
            position = before.agent_pos[:, 1] * env.width + before.agent_pos[:, 0]
            increment = {
                "sparse_return": rewards["agent_0"],
                "shaped_returns": jnp.stack((info["shaped_reward"]["agent_0"],
                                              info["shaped_reward"]["agent_1"])),
                "action_counts": jax.nn.one_hot(actions, 6),
                "learner_entropy_sum": jnp.where(
                    controller == 0, -jnp.sum(probabilities * jax.nn.log_softmax(logits)),
                    jnp.where(controller == 1, 0.0, jnp.log(6.0))),
                "movement_attempts": movement,
                "movement_without_displacement": movement & unchanged_pos,
                "interactions": interacts,
                "interactions_without_inventory_change": interacts & unchanged_inv,
                "event_counts": events,
                "position_counts": jax.nn.one_hot(position, env.width * env.height),
                "inventory_counts": jax.nn.one_hot(before.agent_inv, 10),
            }
            sums = jax.tree.map(lambda total, value: total + value, sums, increment)
            return (rng, following_obs, following, sums), None

        (_, _, _, result), _ = jax.lax.scan(step, (key, obs, state, totals), None, length=400)
        return result

    return jax.jit(jax.vmap(one_episode, in_axes=(None, 0, None, None)))


def summarize(records, controller="learned"):
    records = {key: np.asarray(value) for key, value in records.items()}
    returns = records["sparse_return"]
    output = {
        "episodes": len(returns), "episode_returns": returns.tolist(),
        "mean_sparse_return": float(returns.mean()),
        "positive_episode_fraction": float((returns > 0).mean()),
        "mean_policy_entropy_nats": float(records["learner_entropy_sum"].mean() / 400),
        "agents": {},
    }
    for agent in range(2):
        sums = {key: value[:, agent].sum(axis=0) for key, value in records.items()
                if key not in ("sparse_return", "learner_entropy_sum")}
        movement, interactions = float(sums["movement_attempts"]), float(sums["interactions"])
        counts = sums["action_counts"]
        positions = sums["position_counts"]
        output["agents"][f"agent_{agent}"] = {
            "controller": controller if agent == 0 else "scripted",
            "action_counts": counts.astype(int).tolist(),
            "action_fractions": (counts / counts.sum()).tolist(),
            "mean_upstream_shaped_return": float(sums["shaped_returns"] / len(returns)),
            "movement_attempts": int(movement),
            "movement_without_displacement_fraction": (
                float(sums["movement_without_displacement"] / movement) if movement else None),
            "interactions": int(interactions),
            "interactions_without_inventory_change_fraction": (
                float(sums["interactions_without_inventory_change"] / interactions) if interactions else None),
            "mean_role_events": dict(zip(ROLE_EVENT_NAMES,
                                          (sums["event_counts"] / len(returns)).tolist())),
            "position_occupancy_fractions": (positions / positions.sum()).tolist(),
            "inventory_occupancy_fractions": (sums["inventory_counts"] / counts.sum()).tolist(),
        }
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--partners", default="1,2,3,13,15,16")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4_000_007)
    parser.add_argument("--skip-baselines", action="store_true",
                        help="omit the default all-cell stay and uniform-random controls")
    args = parser.parse_args(argv)
    source, output = args.source_run.resolve(), args.output_dir.resolve()
    if ROOT / "outputs" not in source.parents or ROOT / "outputs" not in output.parents:
        raise ValueError("Source and diagnostic outputs must be within project outputs/")
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    ids = [int(value) for value in args.partners.split(",")]
    if not ids or any(value not in range(20) for value in ids):
        raise ValueError("partners must contain ids 0..19")
    gpu_uuid = require_monitored_gpu()
    config_path = source / "config.json"
    source_config = json.loads(config_path.read_text())
    if source_config["identity"]["script_sha256"] != script_digest():
        raise ValueError("Current scripted teammates differ from the saved experiment")
    env = make_environment()
    network = ActorCritic(source_config["identity"]["ppo"]["hidden_size"], 6)
    obs_size = int(np.prod(env.observation_space("agent_0").shape))
    template = network.init(jax.random.PRNGKey(0), jnp.zeros(obs_size))
    rollout = build_diagnostic_rollout(env, network, build_script_policy(env))
    report = {
        "schema_version": 1, "created_at": utc_now(), "status": "running",
        "source_run": str(source), "source_config": source_config,
        "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "current_implementation_sha256": implementation_digests(),
        "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu_uuid": gpu_uuid, "backend": jax.default_backend(), "horizon": 400,
        "evaluation_seed": args.seed, "episodes_per_training_cell": args.episodes,
        "action_order": ["up", "down", "right", "left", "stay", "interact"],
        "inventory_indices": {"empty": EMPTY, "onion": ONION, "plate": PLATE, "soup": DISH},
        "position_index": "y * 8 + x",
        "interpretation": (
            "Training cells only, with stochastic learned actions. No-displacement moves "
            "include intentional turns and wall/collision contact; unchanged-inventory "
            "interactions are descriptive, not automatically invalid. Upstream shaping "
            "is measured without an annealing coefficient and is not task return. "
            "These data do not certify convergence or best responses. Separate stay and "
            "uniform-random baselines cover all 16 cells, without training or checkpoint "
            "selection, to measure task return obtainable from the script alone."),
        "partners": {}, "baselines": {},
    }
    started = time.monotonic()
    for partner in ids:
        label = partner_label(partner)
        policy_path = source / "partners" / label / "policy.msgpack"
        blob = policy_path.read_bytes()
        params = jax.device_put(serialization.from_bytes(template, blob))
        result = {"policy_sha256": hashlib.sha256(blob).hexdigest(), "cells": {}}
        for cell in training_cells(partner):
            key = jax.random.fold_in(jax.random.PRNGKey(args.seed), cell)
            keys = jax.vmap(lambda index: jax.random.fold_in(key, index))(
                jnp.arange(args.episodes, dtype=jnp.uint32))
            measurements = jax.device_get(rollout(params, keys, jnp.int32(cell), jnp.int32(0)))
            result["cells"][str(cell)] = summarize(measurements)
        report["partners"][label] = result
        atomic_json(output / "behavior_diagnostics.json", report)
        print(json.dumps({"diagnosed": label, "cells": {
            cell: {key: value[key] for key in ("mean_sparse_return", "mean_policy_entropy_nats")}
            for cell, value in result["cells"].items()}}), flush=True)
    if not args.skip_baselines:
        # Dynamic controller selection reuses the learned rollout compilation.
        # The unused network parameters do not affect either baseline's actions.
        for controller_id, name in ((1, "stay"), (2, "uniform_random")):
            baseline = {"controller_id": controller_id, "cells": {}}
            for cell in range(16):
                key = jax.random.fold_in(jax.random.PRNGKey(args.seed), cell)
                keys = jax.vmap(lambda index: jax.random.fold_in(key, index))(
                    jnp.arange(args.episodes, dtype=jnp.uint32))
                measurements = jax.device_get(rollout(template, keys, jnp.int32(cell),
                                                      jnp.int32(controller_id)))
                baseline["cells"][str(cell)] = summarize(measurements, name)
            report["baselines"][name] = baseline
            atomic_json(output / "behavior_diagnostics.json", report)
            print(json.dumps({"baseline": name, "mean_sparse_returns": {
                cell: value["mean_sparse_return"] for cell, value in baseline["cells"].items()}}),
                  flush=True)
    report.update(status="complete", wall_seconds=time.monotonic() - started)
    atomic_json(output / "behavior_diagnostics.json", report)
    return report


if __name__ == "__main__":
    main()
