"""Read-only behavioral checks of the frozen official BRDiv population on GPU.

This is not training or a convergence test. Paired, stationary-agent controls
measure task completion and contribution; an empty-object reset checks that
success does not only consume initially prepared soup. The transition function,
observations, masks and stochastic policy actions remain upstream's.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from .pipeline import PROJECT_ROOT, check_upstream, _json, load_frozen_pool


def restore_fields(path, fields):
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    cp = ocp.PyTreeCheckpointer()
    try:
        metadata = cp.metadata(str(path))
        item = {key: jax.tree.map(lambda x: np.empty(x.shape, x.dtype) if hasattr(x, "shape") else x,
                                  metadata[key]) for key in fields}
        args = {key: jax.tree.map(lambda x: ocp.ArrayRestoreArgs(restore_type=np.ndarray)
                                  if hasattr(x, "shape") else ocp.RestoreArgs(), metadata[key]) for key in fields}
        return cp.restore(str(path), item=item, transforms={key: ocp.Transform() for key in fields}, restore_args=args)
    finally:
        cp.close()


def make_rollout(env, policy, episodes, horizon):
    import jax
    import jax.numpy as jnp
    from jaxmarl.environments.overcooked.common import OBJECT_TO_INDEX

    @jax.jit
    def batch(rng, conf, br, stationary):
        def episode(key):
            key, reset_key = jax.random.split(key)
            obs, state = env.reset(reset_key)
            initial = state.env_state.env_state

            def step(carry, _):
                key, obs, state = carry
                key, k0, k1, ks = jax.random.split(key, 4)
                masks = env.get_avail_actions(state)
                actions = []
                for i, (params, act_key) in enumerate(((conf, k0), (br, k1))):
                    agent = env.agents[i]
                    act, _h = policy.get_action(params, obs[agent].reshape(1, 1, -1),
                        jnp.zeros((1, 1), bool), masks[agent], None, act_key, test_mode=False)
                    actions.append(jnp.where(stationary == i, 4, act.squeeze()))
                before = state.env_state.env_state
                next_obs, next_state, reward, done, info = env.step(ks, state, dict(zip(env.agents, actions)))
                after = next_state.env_state.env_state
                # The last step auto-resets the physical state. Exclude it only
                # from transition-derived behavior counts, never from returns.
                live = ~done["__all__"]
                prior, current = before.agent_inv, after.agent_inv
                empty = OBJECT_TO_INDEX["empty"]
                onion, plate, dish = [OBJECT_TO_INDEX[k] for k in ("onion", "plate", "dish")]
                forward = before.agent_pos + before.agent_dir
                pad = (before.maze_map.shape[0] - before.wall_map.shape[0]) // 2
                target = before.maze_map[forward[:, 1] + pad, forward[:, 0] + pad, 0]
                interacting = jnp.asarray(actions) == 5
                events = jnp.stack([
                    (prior == empty) & (current == onion),
                    (prior == onion) & (current == empty) & (target == OBJECT_TO_INDEX["pot"]) & interacting,
                    (prior == empty) & (current == plate),
                    (prior == plate) & (current == dish),
                    (prior == dish) & (current == empty) & (target == OBJECT_TO_INDEX["goal"]) & interacting,
                    (prior != empty) & (current == empty) & (target != OBJECT_TO_INDEX["pot"]) & (target != OBJECT_TO_INDEX["goal"]) & interacting,
                ], axis=-1) & live
                record = {"actions": jnp.asarray(actions), "positions": before.agent_pos,
                          "directions": before.agent_dir_idx, "inventory": prior,
                          "base_reward": info["base_reward"], "base_return": info["base_return"],
                          "shaped_reward": info["shaped_reward"], "events": events,
                          "moved": jnp.any(before.agent_pos != after.agent_pos, axis=-1) & live,
                          "done": done["__all__"], "finite_obs": jnp.all(jnp.isfinite(jnp.stack(list(obs.values()))))}
                return (key, next_obs, next_state), record

            _, records = jax.lax.scan(step, (key, obs, state), None, length=horizon)
            return records, {"inventory": initial.agent_inv, "maze_map": initial.maze_map,
                             "positions": initial.agent_pos, "pot_positions": initial.pot_pos}
        return jax.vmap(episode)(jax.random.split(rng, episodes + 1)[1:])
    return batch


def summarize(records):
    import numpy as np
    returns = records["base_return"][:, -1, 0]
    if not np.allclose(records["base_return"][:, -1], records["base_reward"].sum(axis=1)):
        raise AssertionError("Cumulative base return disagrees with step rewards")
    if not np.allclose(records["base_return"][:, :, 0], records["base_return"][:, :, 1]):
        raise AssertionError("Unexpected nonshared task reward")
    if not np.isfinite(returns).all() or not records["finite_obs"].all():
        raise AssertionError("Nonfinite observations or returns")
    if not records["done"][:, -1].all() or records["done"][:, :-1].any():
        raise AssertionError("Unexpected episode horizon")
    if not ((records["actions"] >= 0) & (records["actions"] < 6)).all():
        raise AssertionError("Invalid action")
    names = ["onion_pickup", "onion_in_pot", "plate_pickup", "soup_pickup", "delivery", "counter_drop"]
    counts = records["events"].sum(axis=1)
    return {"mean_base_return": float(returns.mean()),
            "standard_error": float(returns.std(ddof=1) / np.sqrt(len(returns))),
            "positive_return_episodes": int((returns > 0).sum()), "episodes": len(returns),
            "min_base_return": float(returns.min()), "max_base_return": float(returns.max()),
            "mean_deliveries": float(returns.mean() / 20), "base_returns": returns.tolist(),
            "events_mean_per_episode": {name: counts[:, :, i].mean(axis=0).tolist() for i, name in enumerate(names)},
            "action_counts": [np.bincount(records["actions"][:, :, i].flatten(), minlength=6).tolist() for i in range(2)],
            "move_fraction": records["moved"].mean(axis=(0, 1)).tolist(),
            "all_observations_returns_actions_valid": True}


def check_empty_initial(initial):
    """Check saved official object IDs without requiring a JAX device."""
    import numpy as np
    inventory, maze = initial["inventory"], initial["maze_map"]
    # Pinned upstream OBJECT_TO_INDEX: empty=1, onion=3, plate=5, pot=8, dish=9.
    objects = maze[..., 0]
    pots = objects == 8
    if not np.all(inventory == 1) or not pots.any() or not np.all(maze[..., -1][pots] == 23):
        raise AssertionError("Empty-object reset contains nonempty inventory or a nonempty pot")
    if np.isin(objects, [3, 5, 9]).any():
        raise AssertionError("Empty-object reset contains a pickup item on a counter")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--evaluation-seed", type=int, default=20261209)
    args = parser.parse_args(argv)
    check_upstream()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from agents.mlp_actor_critic_agent import ActorWithConditionalCriticPolicy, MLPActorCriticPolicy
    from common.run_episodes import run_episodes
    from envs import make_env
    from envs.log_wrapper import LogWrapper
    if jax.default_backend() != "gpu":
        raise RuntimeError("Functionality evaluation requires monitored GPU 2")
    source, dest = args.source.resolve(), args.run_dir.resolve()
    if not source.is_relative_to(PROJECT_ROOT / "outputs") or not dest.is_relative_to(PROJECT_ROOT / "outputs"):
        raise ValueError("Sources and outputs must remain in project outputs/")
    if args.episodes < 2 or args.episodes > 128:
        raise ValueError("Use 2..128 evaluation episodes per condition")
    if (dest / "functionality.json").exists():
        raise ValueError("Choose a fresh evaluation directory")
    status = json.loads((source / "status.json").read_text())
    plan = json.loads((source / "config.json").read_text())
    if status["status"] != "complete" or status["purpose"] != "official_budget_training" or plan["stage"] != "brdiv":
        raise ValueError("Requires a completed formal BRDiv population")
    dest.mkdir(parents=True, exist_ok=True)
    _json(dest / "status.json", {"status": "running", "purpose": "frozen_population_functionality_check"})
    started = time.monotonic()
    paths = [source / "pool/params.msgpack", source / "pool/native_confederates.msgpack"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    restored = restore_fields(source / "saved_train_run", ["final_params_conf", "final_params_br"])
    params = {k: jax.tree.map(lambda x: jnp.asarray(x[0]), v) for k, v in restored.items()}
    k = plan["population_size"]
    for tree in params.values():
        if any(x.shape[0] != k or not np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(tree)):
            raise ValueError("Invalid native population parameters")
    adapted, manifest = load_frozen_pool(source)
    policy = ActorWithConditionalCriticPolicy(action_dim=manifest["action_dim"], obs_dim=manifest["obs_dim"], pop_size=k)
    export_policy = MLPActorCriticPolicy(action_dim=manifest["action_dim"], obs_dim=manifest["obs_dim"])
    report = {"purpose": "frozen_population_functionality_check", "source": str(source.relative_to(PROJECT_ROOT)),
              "upstream_commit": plan["upstream_commit"], "training_seed": manifest["seed"],
              "evaluation_seed": args.evaluation_seed, "episodes_per_condition": args.episodes,
              "population_size": k, "horizon": 400, "stochastic_actions": True,
              "convergence_verified": False, "parameters_updated": False,
              "roles": ["confederate", "trained_best_response"],
              "event_count_note": "Transition events exclude the auto-resetting last step; base returns include all 400 steps.",
              "conditions": {}, "native_export_episode_equivalence": [], "official_rollout_equivalence": []}
    rng = jax.random.PRNGKey(args.evaluation_seed)
    for reset in ("official_random_objects", "empty_objects_random_positions"):
        kwargs = copy.deepcopy(plan["config"]["algorithm"]["ENV_KWARGS"])
        if reset == "empty_objects_random_positions":
            kwargs["random_obj_state"] = False
        env = LogWrapper(make_env("overcooked-v1", kwargs))
        rollout = make_rollout(env, policy, args.episodes, 400)
        rows = []
        for i in range(k):
            conf = jax.tree.map(lambda x: x[i], params["final_params_conf"])
            br = jax.tree.map(lambda x: x[i], params["final_params_br"])
            row = {"member": i}
            for variant, stationary in (("paired", -1), ("conf_stays", 0), ("br_stays", 1)):
                records, initial = jax.device_get(rollout(rng, conf, br, jnp.int32(stationary)))
                if reset == "empty_objects_random_positions":
                    check_empty_initial(initial)
                row[variant] = summarize(records)
                if variant == "paired":
                    np.savez_compressed(dest / f"trace_{reset}_member{i}.npz", **records,
                                        **{"initial_" + key: val for key, val in initial.items()})
                    # Check the tracing evaluator against upstream's reference
                    # runner and the actual exported actor on identical keys.
                    native = run_episodes(rng, env, conf, policy, br, policy, 400, args.episodes)
                    exported = run_episodes(rng, env, jax.tree.map(lambda x: x[i], adapted), export_policy,
                                            br, policy, 400, args.episodes)
                    reference = np.asarray(native["base_return"])
                    trace_equal = np.array_equal(reference, records["base_return"][:, -1])
                    export_equal = np.array_equal(reference, np.asarray(exported["base_return"]))
                    if not trace_equal or not export_equal:
                        raise AssertionError("Native, exported and tracing episode returns disagree")
                    report["official_rollout_equivalence"].append([reset, i, trace_equal])
                    report["native_export_episode_equivalence"].append([reset, i, export_equal])
            rows.append(row)
            report["conditions"][reset] = rows
            _json(dest / "progress.json", report)
            print(json.dumps({"reset": reset, "member": i, "paired_return": row["paired"]["mean_base_return"],
                              "positive": row["paired"]["positive_return_episodes"],
                              "conf_stays_return": row["conf_stays"]["mean_base_return"],
                              "br_stays_return": row["br_stays"]["mean_base_return"]}), flush=True)
    if any(hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest for p, digest in hashes.items()):
        raise AssertionError("Frozen source weights changed during evaluation")
    report.update(source_weight_checksums_unchanged=True, source_sha256=hashes,
                  total_seconds=time.monotonic() - started, status="complete")
    _json(dest / "functionality.json", report)
    _json(dest / "status.json", {"status": "complete", "purpose": report["purpose"], "total_seconds": report["total_seconds"]})
    print(json.dumps({"event": "functionality_check_complete", "seconds": report["total_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
