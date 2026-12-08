"""Train and inspect learned BRDiv populations in the existing GPU Overcooked.

This is an environment/backend migration of the author's values/MAA2C objective,
not a reproduction of the original Circular Overcooked results. No scripted
teammate supplies training actions. Frozen candidate partners are not certified
best responses. Outputs are separate from the scripted motivation experiments.
"""

import argparse
from dataclasses import asdict, fields
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from .brdiv import BRDivConfig, BRDivTrainer
from .experiment1 import ROOT, atomic_bytes, atomic_json, make_environment, require_monitored_gpu, utc_now
from .scripts import EMPTY, ONION, ONION_PILE, PLATE, DISH, POT, GOAL, STAY, INTERACT, ROLE_EVENT_NAMES

UPSTREAM = "8c53550e3dc83970f134a2b8a52f46dacc20369b"


def sources():
    base = Path(__file__).parent
    return {name: hashlib.sha256((base / name).read_bytes()).hexdigest()
            for name in ("brdiv.py", "brdiv_experiment.py", "experiment1.py", "scripts.py")}


def build_evaluator(env, trainer, horizon):
    def episode(params, key, pair, controllers, trace=False):
        key, reset_key = jax.random.split(key)
        obs, state = env.reset(reset_key)
        totals = {"return": jnp.float32(0), "events": jnp.zeros((2, len(ROLE_EVENT_NAMES))),
                  "actions": jnp.zeros((2, 6)), "entropy": jnp.zeros(2),
                  "shaped_return": jnp.zeros(2)}

        def step(carry, index):
            rng, obs, before, sums = carry
            rng, action_key, random_key, step_key = jax.random.split(rng, 4)
            inputs = jnp.stack((obs["agent_0"].reshape(-1), obs["agent_1"].reshape(-1)))
            logits = trainer.actor_logits(params, inputs, pair)
            learned = jax.random.categorical(action_key, logits).astype(jnp.int32)
            random_actions = jax.random.randint(random_key, (2,), 0, 6)
            acts = jnp.where(controllers == 1, STAY, jnp.where(controllers == 2, random_actions, learned))
            next_obs, following, rewards, _, info = env.step_env(
                step_key, before, {"agent_0": acts[0], "agent_1": acts[1]})
            front = before.agent_pos.astype(jnp.int32) + before.agent_dir.astype(jnp.int32)
            border = (before.maze_map.shape[0] - env.height) // 2
            obj = before.maze_map[front[:, 1] + border, front[:, 0] + border, 0]
            held, after = before.agent_inv, following.agent_inv
            events = jnp.stack((
                (held == EMPTY) & (after == ONION) & (obj == ONION_PILE),
                (held == EMPTY) & (after == ONION) & (obj != ONION_PILE),
                (held == ONION) & (after == EMPTY) & (obj == POT),
                (held == ONION) & (after == EMPTY) & (obj != POT),
                (held == EMPTY) & (after == PLATE),
                (held == PLATE) & (after == DISH),
                (held == DISH) & (after == EMPTY) & (obj == GOAL),
            ), axis=-1) * (acts == INTERACT)[:, None]
            sparse = rewards["agent_0"]
            increment = {"return": sparse, "events": events,
                         "actions": jax.nn.one_hot(acts, 6),
                         "entropy": -jnp.sum(jax.nn.softmax(logits) * jax.nn.log_softmax(logits), axis=-1),
                         "shaped_return": jnp.stack((info["shaped_reward"]["agent_0"],
                                                      info["shaped_reward"]["agent_1"]))}
            sums = jax.tree.map(lambda a, b: a + b, sums, increment)
            record = None
            if trace:
                crop = following.maze_map[border:border + env.height, border:border + env.width]
                record = {"step": index + 1, "grid": crop[..., 0], "pot_status": crop[..., 2],
                          "agent_pos": following.agent_pos, "agent_dir_idx": following.agent_dir_idx,
                          "agent_inv": following.agent_inv, "actions": acts, "reward": sparse,
                          "cumulative_return": sums["return"]}
            return (rng, next_obs, following, sums), record

        (_, _, _, result), frames = jax.lax.scan(step, (key, obs, state, totals), jnp.arange(horizon))
        return (result, frames) if trace else result

    return (jax.jit(jax.vmap(episode, in_axes=(None, 0, None, None))),
            jax.jit(lambda p, k, pair: episode(p, k, pair, jnp.zeros(2, jnp.int32), trace=True)))


def evaluation_keys(seed, episodes):
    """Episode identities are stable when extending a 32-episode check to 100."""
    return jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(
        jnp.arange(episodes, dtype=jnp.uint32))


def evaluate_population(evaluator, params, config, episodes, seed, include_baselines=True,
                        baseline_episodes=None):
    k = config.population_size
    # Shared episode starts and random streams across all ordered pairs.
    keys = evaluation_keys(seed, episodes)
    returns = np.zeros((k, k, episodes))
    behavior = []
    for i in range(k):
        for j in range(k):
            result = evaluator(params, keys, jnp.array([i, j]), jnp.zeros(2, jnp.int32))
            result = jax.device_get(result)
            returns[i, j] = result["return"]
            agents = [{"event_counts": dict(zip(ROLE_EVENT_NAMES, result["events"][:, a].mean(0).tolist())),
                       "action_fractions": (result["actions"][:, a].mean(0) / config.horizon).tolist(),
                       "mean_entropy": float(result["entropy"][:, a].mean() / config.horizon),
                       "mean_shaped_return": float(result["shaped_return"][:, a].mean())}
                      for a in range(2)]
            behavior.append({"pair": [i, j], "agents": agents})
    baseline = {}
    stay_controls = []
    if include_baselines:
        baseline_count = episodes if baseline_episodes is None else baseline_episodes
        if baseline_count <= 0:
            raise ValueError("baseline_episodes must be positive")
        baseline_keys = evaluation_keys(seed, baseline_count)
        for label, controllers in (("random", [2, 2]), ("stay", [1, 1])):
            result = evaluator(params, baseline_keys, jnp.array([0, 0]), jnp.array(controllers))
            samples = np.asarray(result["return"])
            baseline[label + "_mean_return"] = float(samples.mean())
            baseline[label + "_episode_returns"] = samples.tolist()
        for member in range(k):
            controls = {"member": member, "pair": [member, member],
                        "episodes": baseline_count, "eval_seed": seed}
            for role, controllers in ((0, [1, 0]), (1, [0, 1])):
                result = evaluator(params, baseline_keys, jnp.array([member, member]),
                                   jnp.array(controllers))
                samples = np.asarray(result["return"])
                controls[f"role_{role}_stays"] = {
                    "controllers": controllers, "mean_return": float(samples.mean()),
                    "positive_episode_fraction": float((samples > 0).mean()),
                    "episode_returns": samples.tolist()}
                if member == 0:
                    label = f"member0_agent{role}_stays"
                    baseline[label + "_mean_return"] = float(samples.mean())
                    baseline[label + "_episode_returns"] = samples.tolist()
            stay_controls.append(controls)
    means = returns.mean(-1)
    positive = (returns > 0).mean(-1)
    working = [i for i in range(k) if means[i, i] >= 20 and positive[i, i] >= 0.8]
    population_status = ("all_members_functional" if len(working) == k else
                         "partially_functional" if working else "no_functional_members")
    return {"schema_version": 2, "created_at": utc_now(), "environment": "Overcooked/counter_circuit",
            "method": "BRDiv values objective / MAA2C, JAX environment migration",
            "population_size": k, "horizon": config.horizon, "eval_seed": seed,
            "episodes_per_pair": episodes, "eval_policy": "stochastic", "mean_returns": means.tolist(),
            "episode_returns": returns.tolist(), "positive_episode_fraction": positive.tolist(),
            "pair_behavior": behavior, "baseline": baseline, "functional_members": working,
            "functional_member_count": len(working), "population_status": population_status,
            "selfplay_stay_controls": stay_controls,
            "baseline_episodes": (episodes if baseline_episodes is None else baseline_episodes)
                                 if include_baselines else 0,
            "episode_key_protocol": "fold_in(PRNGKey(eval_seed), episode_index); common starts/random streams across all ordered pairs and STAY controls",
            "status": "functional_cooperation_observed" if working else "no_reliable_delivery_yet",
            "functional_check": "Self-pair mean >=20 sparse points and >=80% episodes with a delivery. This is a functionality check, not a convergence or best-response certificate.",
            "note": "Rows select role-0 actors; columns select role-1 actors. Both policies are learned. Low cross-play alone does not establish a motivation or a baseline defect. All ordered pairs are evaluated; no symmetry is assumed."}


def _assert_equal_trees(expected, actual, label):
    if jax.tree.structure(expected) != jax.tree.structure(actual):
        raise ValueError(f"{label}: parameter tree structure changed on reload")
    for before, after in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        before, after = np.asarray(before), np.asarray(after)
        if before.dtype != after.dtype or before.shape != after.shape or not np.array_equal(before, after):
            raise ValueError(f"{label}: parameter values changed on reload")


def export_population_members(run_dir, actor_params, config, evaluation, env, identity):
    """Export every role policy and verify standalone reload and population merge.

    Role files contain the ordinary Flax variables tree for ``brdiv.Actor``.
    Applying that Actor to a flattened, canonical single-role observation needs
    neither the population trainer nor a partner's identity.
    """
    run_dir = Path(run_dir)
    host_params = jax.device_get(actor_params)
    k = config.population_size
    if any(np.asarray(leaf).shape[0] != 2 * k for leaf in jax.tree.leaves(host_params)):
        raise ValueError("Population actor parameters do not contain exactly 2K role policies")
    source_config = run_dir / "config.json"
    config_metadata = json.loads(source_config.read_text())
    population_payload = (run_dir / "actors.msgpack").read_bytes()
    persisted_population = serialization.from_bytes(host_params, population_payload)
    _assert_equal_trees(host_params, persisted_population, "actors.msgpack versus final runner")
    exported_by_index = {}
    members = []
    functional = set(evaluation["functional_members"])
    for member in range(k):
        directory = run_dir / "members" / f"member_{member:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        roles = []
        for role in range(2):
            actor_index = role * k + member
            variables = jax.tree.map(lambda leaf: np.asarray(leaf)[actor_index], host_params)
            path = directory / f"role_{role}.msgpack"
            payload = serialization.to_bytes(variables)
            atomic_bytes(path, payload)
            restored = serialization.from_bytes(variables, path.read_bytes())
            _assert_equal_trees(variables, restored, f"member {member}, role {role}")
            exported_by_index[actor_index] = restored
            observation_shape = list(env.observation_space(f"agent_{role}").shape)
            roles.append({
                "role": role, "agent_name": f"agent_{role}", "actor_index": actor_index,
                "path": str(path.relative_to(run_dir)),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "parameter_tree_format": "Flax Actor variables, including params collection",
                "observation": {"source": "canonical JaxMARL Overcooked observation for this role",
                                "shape": observation_shape,
                                "flat_size": int(np.prod(observation_shape)),
                                "flatten_order": "C", "input_dtype": "float32",
                                "partner_identity_input": False},
                "action": {"type": "discrete", "count": int(env.action_space(f"agent_{role}").n),
                           "output": "unnormalized categorical logits; upstream action indexing"},
                "architecture": {"class": "nest_motivation.brdiv.Actor",
                                 "hidden_sizes": [config.hidden_size, config.hidden_size],
                                 "activation": "ReLU", "parameter_dtype": "float32"},
                "independent_reload_exact": True,
            })
        members.append({"member": member, "selfplay_pair": [member, member],
                        "selfplay_mean_return": evaluation["mean_returns"][member][member],
                        "selfplay_positive_episode_fraction": evaluation["positive_episode_fraction"][member][member],
                        "functional": member in functional, "roles": roles})
    restored_population = jax.tree.map(
        lambda *leaves: np.stack(leaves, axis=0),
        *(exported_by_index[index] for index in range(2 * k)))
    _assert_equal_trees(persisted_population, restored_population, "reassembled population")
    manifest = {
        "schema_version": 1, "created_at": utc_now(),
        "population_size": k, "actor_count": 2 * k,
        "environment": evaluation["environment"], "horizon": config.horizon,
        "method": evaluation["method"], "training_seed": identity["seed"],
        "environment_steps": evaluation["environment_steps"],
        "population_status": evaluation["population_status"],
        "functional_member_count": evaluation["functional_member_count"],
        "functional_check": evaluation["functional_check"],
        "selection_note": "All trained members and both roles are exported, including nonfunctional members. No return-based filtering or member selection.",
        "parameter_order": "role-major: actor_index = role * population_size + member",
        "source_config": {"path": "config.json", "sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(),
                          "training_config": asdict(config), "identity": identity,
                          "evaluation_protocol": config_metadata["evaluation"]},
        "source_parameters": {"path": "actors.msgpack",
                              "sha256": hashlib.sha256(population_payload).hexdigest()},
        "upstream_repository": "https://github.com/uoe-agents/BRDiv", "upstream_commit": UPSTREAM,
        "reload_validation": {"population_file_matches_runner": True,
                              "all_individual_trees_exact": True,
                              "reassembled_population_exact": True},
        "scope": "Single-seed learned population on Counter Circuit; functionality is not convergence, original-environment reproduction, or motivation validation.",
        "members": members,
    }
    atomic_json(run_dir / "population_manifest.json", manifest)
    return manifest


def save_checkpoint_evaluation(run_dir, report, steps, actor_params, retain_policies):
    """Keep full behavioral evaluations while retaining only one full runner."""
    report = dict(report)
    report["environment_steps"] = steps
    payload = serialization.to_bytes(jax.device_get(actor_params))
    policy_path = None
    if retain_policies:
        policy_path = Path("policy_checkpoints") / f"actors_step_{steps:012d}.msgpack"
        (run_dir / policy_path).parent.mkdir(parents=True, exist_ok=True)
        atomic_bytes(run_dir / policy_path, payload)
    report["actor_checkpoint"] = {
        "retained": bool(retain_policies), "path": str(policy_path) if policy_path else None,
        "sha256": hashlib.sha256(payload).hexdigest()}
    atomic_json(run_dir / "checkpoint_evaluations" / f"{steps:012d}.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    defaults = BRDivConfig()
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--baseline-episodes", type=int, default=32)
    parser.add_argument("--validation-episodes", type=int, default=8)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000_000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--retain-policy-checkpoints", action="store_true")
    args = parser.parse_args(argv)
    config = BRDivConfig(**{field.name: getattr(args, field.name) for field in fields(defaults)})
    config.validate()
    if min(args.eval_episodes, args.baseline_episodes, args.validation_episodes,
           args.checkpoint_interval, args.log_interval) <= 0:
        raise ValueError("Episode counts and intervals must be positive")
    uuid = require_monitored_gpu()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("Outputs must stay within the project")
    run_dir.mkdir(parents=True, exist_ok=True)
    evaluation_protocol = {
        "schema_version": 2, "episodes": args.eval_episodes,
        "seed": args.seed + 3_000_000, "baseline_episodes": args.baseline_episodes,
        "baseline_seed": args.seed + 3_000_000,
        "validation_episodes": args.validation_episodes, "validation_seed": args.seed + 2_000_000,
        "checkpoint_interval_steps": args.checkpoint_interval,
        "eval_key_protocol": "fold_in(PRNGKey(eval_seed), episode_index), replacing the earlier split-based pilot protocol",
        "paired_randomness": "All ordered pairs and STAY controls share episode-index keys; changing episode count preserves the key prefix",
        "ordered_pairs": config.population_size ** 2,
        "selfplay_stay_controls": "Every self-pair is evaluated with role 0 fixed to STAY, then role 1 fixed to STAY; neither condition is selected by return",
        "trace_seed": args.seed + 4_000_000, "trace_pair": [0, 0],
        "traces": [{"member": member, "pair": [member, member],
                    "seed": args.seed + 4_000_000 + member}
                   for member in range(config.population_size)],
        "trace_selection": "Exactly one independent episode per self-pair, predetermined before training; no best-episode selection",
        "reward": "Sparse team return only, 20 points per delivered soup",
        "policy": "stochastic categorical sampling",
        "functional_check": "Self-pair mean >=20 sparse points and >=80% episodes with a delivery; not a convergence or best-response certificate",
    }
    identity = {"config": asdict(config), "seed": args.seed, "source_sha256": sources(),
                "evaluation_protocol": evaluation_protocol,
                "packages": {p: version(p) for p in ("jax", "jaxlib", "flax", "optax", "jaxmarl")}}
    path = run_dir / "config.json"
    if path.exists():
        if not (args.resume or args.evaluate_only):
            raise FileExistsError("Use a new run directory or explicitly --resume")
        if json.loads(path.read_text())["identity"] != identity:
            raise ValueError("Configuration or implementation changed; do not mix runs")
    elif args.resume or args.evaluate_only:
        raise FileNotFoundError("No existing run to resume/evaluate")
    else:
        atomic_json(path, {"created_at": utc_now(), "config": asdict(config), "identity": identity,
                          "upstream_repository": "https://github.com/uoe-agents/BRDiv", "upstream_commit": UPSTREAM,
                          "physical_gpu": 2, "gpu_uuid": uuid,
                          "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
                          "scope": "Single-seed population training; all members retained; no scripted training partners; not Circular Overcooked reproduction or motivation validation.",
                          "retain_policy_checkpoints": args.retain_policy_checkpoints,
                          "adaptations": ["Existing JaxMARL Counter Circuit, 400-step episodes",
                                          "Float32 JAX GPU actors, critics, simulator and updates",
                                          "Exact algebraic simplification of author's linear values objective",
                                          "Population size, rollout length and network dimensions recorded in config",
                                          "Equal numbers of SP and XP environment tracks; separate group-mean losses retained",
                                          "Optional upstream team reward shaping annealed to zero; evaluation reports sparse task reward only"],
                          "evaluation": evaluation_protocol})
    env = make_environment()
    trainer = BRDivTrainer(env, config)
    evaluator, trace_rollout = build_evaluator(env, trainer, config.horizon)
    started = time.monotonic()
    initial = trainer.initialize(jax.random.PRNGKey(args.seed))
    jax.block_until_ready(initial)
    runner = initial
    checkpoint = run_dir / "runner.msgpack"
    if args.resume or args.evaluate_only:
        runner = jax.device_put(serialization.from_bytes(initial, checkpoint.read_bytes()))
    batch_steps = config.num_envs * config.rollout_length
    num_updates = math.ceil(config.total_steps / batch_steps)
    initial_update = int(runner.update)
    validations = []
    history_path = run_dir / "validation.json"
    if history_path.exists():
        validations = json.loads(history_path.read_text())
    if not args.evaluate_only:
        if initial_update == 0:
            report = evaluate_population(evaluator, runner.actor_state.params, config,
                                         args.validation_episodes, args.seed + 2_000_000,
                                         baseline_episodes=args.baseline_episodes)
            atomic_json(run_dir / "initial_evaluation.json", report)
            save_checkpoint_evaluation(run_dir, report, 0, runner.actor_state.params,
                                       args.retain_policy_checkpoints)
        last_checkpoint = initial_update * batch_steps
        interval_sums = {name: 0.0 for name in ("sp_episode_return_sum", "sp_completed_episodes",
                                               "xp_episode_return_sum", "xp_completed_episodes")}
        with (run_dir / "training.jsonl").open("a") as log:
            for iteration in range(initial_update, num_updates):
                runner, statistics = trainer.update(runner)
                stats = {key: float(value) for key, value in jax.device_get(statistics).items()}
                for name in ("loss", "actor_loss", "critic_loss"):
                    if name in stats and not math.isfinite(stats[name]):
                        raise FloatingPointError(f"Non-finite {name} at update {iteration + 1}")
                for name in interval_sums:
                    interval_sums[name] += stats[name]
                steps = (iteration + 1) * batch_steps
                if (iteration + 1) % args.log_interval == 0 or iteration in (initial_update, num_updates - 1):
                    stats = {k: v if math.isfinite(v) else None for k, v in stats.items()}
                    for group in ("sp", "xp"):
                        count = interval_sums[group + "_completed_episodes"]
                        stats[group + "_episode_return"] = interval_sums[group + "_episode_return_sum"] / count if count else None
                    stats["entropy"] = (stats["sp_entropy"] + stats["xp_entropy"]) / 4
                    stats.update(environment_steps=steps, elapsed_seconds=time.monotonic() - started,
                                 segment_steps=steps - initial_update * batch_steps,
                                 interval_episode_totals=dict(interval_sums))
                    log.write(json.dumps(stats, allow_nan=False) + "\n")
                    log.flush()
                    print(json.dumps({k: stats[k] for k in ("environment_steps", "sp_episode_return",
                                     "xp_episode_return", "entropy", "shaping_weight", "loss",
                                     "elapsed_seconds")}, allow_nan=False), flush=True)
                    interval_sums = dict.fromkeys(interval_sums, 0.0)
                if steps - last_checkpoint >= args.checkpoint_interval or iteration == num_updates - 1:
                    jax.block_until_ready(runner)
                    atomic_bytes(checkpoint, serialization.to_bytes(jax.device_get(runner)))
                    atomic_bytes(run_dir / "actors.msgpack", serialization.to_bytes(jax.device_get(runner.actor_state.params)))
                    report = evaluate_population(evaluator, runner.actor_state.params, config,
                                                 args.validation_episodes, args.seed + 2_000_000, False)
                    save_checkpoint_evaluation(run_dir, report, steps, runner.actor_state.params,
                                               args.retain_policy_checkpoints)
                    validations.append({"environment_steps": steps, "mean_returns": report["mean_returns"],
                                        "positive_episode_fraction": report["positive_episode_fraction"],
                                        "functional_member_count": report["functional_member_count"],
                                        "population_status": report["population_status"]})
                    atomic_json(history_path, validations)
                    print(json.dumps({"validation_steps": steps, "mean_returns": report["mean_returns"]}), flush=True)
                    last_checkpoint = steps
    # Evaluate the persisted parameters, verifying that the saved product is loadable.
    loaded = jax.device_put(serialization.from_bytes(initial, checkpoint.read_bytes()))
    evaluation = evaluate_population(evaluator, loaded.actor_state.params, config, args.eval_episodes,
                                     args.seed + 3_000_000, baseline_episodes=args.baseline_episodes)
    evaluation.update(environment_steps=int(loaded.update) * batch_steps,
                      wall_seconds_this_invocation=time.monotonic() - started,
                      backend=jax.default_backend(), device=str(jax.devices()[0]), checkpoint_reloaded=True)
    atomic_json(run_dir / "evaluation.json", evaluation)
    export_population_members(run_dir, loaded.actor_state.params, config, evaluation, env, identity)
    traces = []
    for member in range(config.population_size):
        pair = jnp.array([member, member], jnp.int32)
        trace_seed = args.seed + 4_000_000 + member
        result, frames = trace_rollout(loaded.actor_state.params, jax.random.PRNGKey(trace_seed), pair)
        result, frames = jax.device_get((result, frames))
        traces.append({"pair": [member, member], "seed": trace_seed,
                       "return": float(result["return"]),
                       "selection_note": f"Self-pair ({member},{member}) and independent seed fixed before training; not a best-return episode. Frames show post-action states.",
                       "frames": [{name: value[t].tolist() for name, value in frames.items()}
                                  for t in range(config.horizon)]})
    atomic_json(run_dir / "episode_trace.json", traces[0])
    atomic_json(run_dir / "episode_traces.json", {
        "traces": traces,
        "selection_note": "One independently seeded episode for every self-pair, fixed before training; all members retained, no return-based episode selection."})
    if sources() != identity["source_sha256"]:
        raise RuntimeError("Training source changed during execution; results need separate provenance")
    print(json.dumps({"status": evaluation["status"], "functional_members": evaluation["functional_members"],
                      "population_status": evaluation["population_status"],
                      "functional_member_count": evaluation["functional_member_count"],
                      "mean_returns": evaluation["mean_returns"], "wall_seconds": evaluation["wall_seconds_this_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
