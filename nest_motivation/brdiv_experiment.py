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
            for name in ("brdiv.py", "brdiv_experiment.py")}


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


def evaluate_population(evaluator, params, config, episodes, seed, include_baselines=True):
    k = config.population_size
    # Shared episode starts and random streams across all ordered pairs.
    keys = jax.random.split(jax.random.PRNGKey(seed), episodes)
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
    if include_baselines:
        for label, controllers in (("random", [2, 2]), ("stay", [1, 1]),
                                   ("member0_agent0_stays", [1, 0]), ("member0_agent1_stays", [0, 1])):
            result = evaluator(params, keys, jnp.array([0, 0]), jnp.array(controllers))
            samples = np.asarray(result["return"])
            baseline[label + "_mean_return"] = float(samples.mean())
            baseline[label + "_episode_returns"] = samples.tolist()
    means = returns.mean(-1)
    positive = (returns > 0).mean(-1)
    working = [i for i in range(k) if means[i, i] >= 20 and positive[i, i] >= 0.8]
    return {"schema_version": 1, "created_at": utc_now(), "environment": "Overcooked/counter_circuit",
            "method": "BRDiv values objective / MAA2C, JAX environment migration",
            "population_size": k, "horizon": config.horizon, "eval_seed": seed,
            "episodes_per_pair": episodes, "eval_policy": "stochastic", "mean_returns": means.tolist(),
            "episode_returns": returns.tolist(), "positive_episode_fraction": positive.tolist(),
            "pair_behavior": behavior, "baseline": baseline, "functional_members": working,
            "status": "functional_cooperation_observed" if working else "no_reliable_delivery_yet",
            "functional_check": "Self-pair mean >=20 sparse points and >=80% episodes with a delivery. This is a functionality check, not a convergence or best-response certificate.",
            "note": "Rows select role-0 actors; columns select role-1 actors. Both policies are learned. Low cross-play alone does not establish a motivation or a baseline defect. All ordered pairs are evaluated; no symmetry is assumed."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    defaults = BRDivConfig()
    for field in fields(defaults):
        value = getattr(defaults, field.name)
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(value), default=value)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--validation-episodes", type=int, default=8)
    parser.add_argument("--checkpoint-interval", type=int, default=5_000_000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    config = BRDivConfig(**{field.name: getattr(args, field.name) for field in fields(defaults)})
    config.validate()
    if min(args.eval_episodes, args.validation_episodes, args.checkpoint_interval, args.log_interval) <= 0:
        raise ValueError("Episode counts and intervals must be positive")
    uuid = require_monitored_gpu()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("Outputs must stay within the project")
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = {"config": asdict(config), "seed": args.seed, "source_sha256": sources(),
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
                          "scope": "Single-seed functionality pilot; no scripted training partners; not Circular Overcooked reproduction or motivation validation.",
                          "adaptations": ["Existing JaxMARL Counter Circuit, 400-step episodes",
                                          "Float32 JAX GPU actors, critics, simulator and updates",
                                          "Exact algebraic simplification of author's linear values objective",
                                          "Population size, rollout length and network dimensions recorded in config",
                                          "Equal numbers of SP and XP environment tracks; separate group-mean losses retained",
                                          "Optional upstream team reward shaping annealed to zero; evaluation reports sparse task reward only"],
                          "evaluation": {"episodes": args.eval_episodes, "seed": args.seed + 3_000_000,
                                         "trace_seed": args.seed + 4_000_000, "trace_pair": [0, 0]}})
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
                                         args.validation_episodes, args.seed + 2_000_000)
            atomic_json(run_dir / "initial_evaluation.json", report)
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
                    validations.append({"environment_steps": steps, "mean_returns": report["mean_returns"],
                                        "positive_episode_fraction": report["positive_episode_fraction"]})
                    atomic_json(history_path, validations)
                    print(json.dumps({"validation_steps": steps, "mean_returns": report["mean_returns"]}), flush=True)
                    last_checkpoint = steps
    # Evaluate the persisted parameters, verifying that the saved product is loadable.
    loaded = jax.device_put(serialization.from_bytes(initial, checkpoint.read_bytes()))
    evaluation = evaluate_population(evaluator, loaded.actor_state.params, config, args.eval_episodes,
                                     args.seed + 3_000_000)
    evaluation.update(environment_steps=int(loaded.update) * batch_steps,
                      wall_seconds_this_invocation=time.monotonic() - started,
                      backend=jax.default_backend(), device=str(jax.devices()[0]), checkpoint_reloaded=True)
    atomic_json(run_dir / "evaluation.json", evaluation)
    pair = jnp.array([0, 0], jnp.int32)
    result, frames = trace_rollout(loaded.actor_state.params, jax.random.PRNGKey(args.seed + 4_000_000), pair)
    result, frames = jax.device_get((result, frames))
    atomic_json(run_dir / "episode_trace.json", {"pair": [0, 0], "seed": args.seed + 4_000_000,
                "return": float(result["return"]),
                "selection_note": "Pair (0,0) and independent seed fixed before training; not a best-return episode. Frames show post-action states.",
                "frames": [{name: value[t].tolist() for name, value in frames.items()} for t in range(config.horizon)]})
    if sources() != identity["source_sha256"]:
        raise RuntimeError("Training source changed during execution; results need separate provenance")
    print(json.dumps({"status": evaluation["status"], "functional_members": evaluation["functional_members"],
                      "mean_returns": evaluation["mean_returns"], "wall_seconds": evaluation["wall_seconds_this_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
