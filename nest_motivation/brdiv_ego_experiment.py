"""One shared PPO ego against a frozen BRDiv role-1 pool, evaluated in that pool.

This is not the original BRDiv ad-hoc-agent implementation, an unseen-partner
test, or a certification of the NEST motivations. Agent 0 is the only learner.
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

from .brdiv import Actor
from .brdiv_ego import FrozenPoolTrainer
from .experiment1 import ROOT, atomic_bytes, atomic_json, make_environment, require_monitored_gpu, utc_now
from .ppo import PPOConfig


SCOPE = ("One shared feed-forward PPO ego in agent_0, trained with all eight frozen BRDiv "
         "agent_1 policies. Evaluation is on the seen training pool with separate episode seeds; "
         "not unseen-partner generalization, the original BRDiv ad-hoc learner, or NEST motivation validation.")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    names = ("nest_motivation/brdiv_ego.py", "nest_motivation/brdiv_ego_experiment.py",
             "nest_motivation/ppo.py", "nest_motivation/brdiv.py", "nest_motivation/experiment1.py",
             "nest_motivation/brdiv_experiment.py", "nest_motivation/scripts.py",
             "scripts/run_brdiv_ego.py", "scripts/gpu2_monitor.py", "scripts/run_nest_experiment1.py")
    return {name: digest(ROOT / name) for name in names}


def same_tree(expected, actual):
    if jax.tree.structure(expected) != jax.tree.structure(actual):
        raise ValueError("Parameter structure mismatch")
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual)):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            raise ValueError("Parameter values changed")


def load_frozen_pool(directory, env):
    directory = Path(directory).resolve()
    if ROOT / "outputs" not in directory.parents:
        raise ValueError("Source population must be in project outputs")
    manifest_path, actors_path = directory / "population_manifest.json", directory / "actors.msgpack"
    manifest = json.loads(manifest_path.read_text())
    k = manifest["population_size"]
    if k != 8 or manifest["actor_count"] != 16 or manifest["environment"] != "Overcooked/counter_circuit":
        raise ValueError("Expected the complete eight-member Counter Circuit BRDiv population")
    if manifest["horizon"] != 400:
        raise ValueError("Source population horizon differs")
    if digest(actors_path) != manifest["source_parameters"]["sha256"]:
        raise ValueError("Source population parameters do not match the manifest")
    bank = serialization.msgpack_restore(actors_path.read_bytes())
    if any(np.asarray(x).shape[0] != 2 * k for x in jax.tree.leaves(bank)):
        raise ValueError("Expected role-major 2K actor parameters")
    shape = list(env.observation_space("agent_1").shape)
    selected, records = {}, []
    hidden_size = manifest["source_config"]["training_config"]["hidden_size"]
    for member in manifest["members"]:
        i = member["member"]
        if i in selected or not 0 <= i < k:
            raise ValueError("Duplicate or invalid source member")
        role = next(x for x in member["roles"] if x["role"] == 1)
        if (role["actor_index"] != k + i or role["observation"]["shape"] != shape
                or role["observation"]["partner_identity_input"]
                or role["architecture"]["hidden_sizes"] != [hidden_size, hidden_size]):
            raise ValueError("Frozen role policy interface differs from this experiment")
        path = (directory / role["path"]).resolve()
        if directory not in path.parents or digest(path) != role["sha256"]:
            raise ValueError("Frozen role policy path/hash mismatch")
        params = serialization.msgpack_restore(path.read_bytes())
        same_tree(jax.tree.map(lambda x: x[k + i], bank), params)
        selected[i] = params
        records.append({"member": i, "role": 1, "path": role["path"], "sha256": role["sha256"]})
    if set(selected) != set(range(k)):
        raise ValueError("Source population is incomplete")
    params = jax.tree.map(lambda *xs: jnp.asarray(np.stack(xs)), *(selected[i] for i in range(k)))
    actor = Actor(hidden_size, int(env.action_space("agent_1").n))
    template = actor.init(jax.random.PRNGKey(0), jnp.zeros(int(np.prod(shape)), jnp.float32))
    # Validate tree names and tensor shapes against the original actor architecture.
    sample = jax.tree.map(lambda x: x[0], params)
    if jax.tree.structure(template) != jax.tree.structure(sample):
        raise ValueError("Frozen actor architecture/tree mismatch")
    if any(a.shape != b.shape for a, b in zip(jax.tree.leaves(template), jax.tree.leaves(sample))):
        raise ValueError("Frozen actor tensor shape mismatch")
    metadata = {"source_dir": str(directory), "manifest_sha256": digest(manifest_path),
                "actors_sha256": digest(actors_path), "population_size": k, "teammate_role": 1,
                "members": sorted(records, key=lambda x: x["member"]),
                "reference_selfplay_means": [next(x for x in manifest["members"] if x["member"] == i)
                                             ["selfplay_mean_return"] for i in range(k)],
                "reference_note": "Original learned BRDiv matching-partner score, not an optimal response ceiling."}
    return actor, params, metadata


def verify_source(metadata):
    directory = Path(metadata["source_dir"])
    if digest(directory / "population_manifest.json") != metadata["manifest_sha256"]:
        raise RuntimeError("Source population manifest changed during ego training")
    if digest(directory / "actors.msgpack") != metadata["actors_sha256"]:
        raise RuntimeError("Source population parameters changed during ego training")
    for member in metadata["members"]:
        if digest(directory / member["path"]) != member["sha256"]:
            raise RuntimeError("A frozen teammate file changed during ego training")


def reconcile_resume_history(run_dir, checkpoint_steps):
    """Archive abandoned log tails before appending the resumed trajectory."""
    run_dir = Path(run_dir)
    backup = run_dir / "resume_recovery" / utc_now().replace(":", "-")
    recovered = []
    log = run_dir / "training.jsonl"
    if log.exists():
        original = log.read_bytes()
        retained = []
        previous_step = -1
        for line in original.splitlines(keepends=True):
            try:
                row = json.loads(line)
                step = row["environment_steps"]
            except (ValueError, KeyError, TypeError):
                break
            if step > checkpoint_steps or step <= previous_step:
                break
            retained.append(line.rstrip(b"\r\n") + b"\n")
            previous_step = step
        repaired = b"".join(retained)
        if repaired != original:
            backup.mkdir(parents=True, exist_ok=True)
            atomic_bytes(backup / log.name, original)
            atomic_bytes(log, repaired)
            recovered.append(log.name)
    history = run_dir / "validation.json"
    if history.exists():
        original = json.loads(history.read_text())
        retained = [r for r in original if r["environment_steps"] <= checkpoint_steps]
        if retained != original:
            backup.mkdir(parents=True, exist_ok=True)
            atomic_bytes(backup / history.name, history.read_bytes())
            atomic_json(history, retained)
            recovered.append(history.name)
    if recovered:
        atomic_json(backup / "recovery.json", {"checkpoint_steps": checkpoint_steps,
                    "archived_files": recovered, "note": "Preserved abandoned tail; resumed curves use the checkpoint trajectory only."})
    return str(backup) if recovered else None


def evaluate(trainer, params, episodes, seed):
    raw = trainer.evaluate_cells(params, range(8), episodes=episodes, seed=seed)
    result = []
    for i in range(8):
        row = dict(raw[i])
        row.update(member=i, positive_episode_fraction=float(np.mean(np.asarray(row["returns"]) > 0)))
        result.append(row)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--population-dir", type=Path, required=True)
    defaults = PPOConfig(steps_per_partner=200_000_000, num_envs=128, rollout_length=128, hidden_size=256)
    for field in fields(defaults):
        default = getattr(defaults, field.name)
        option = "--total-steps" if field.name == "steps_per_partner" else "--" + field.name.replace("_", "-")
        parser.add_argument(option, dest=field.name, type=type(default), default=default)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--validation-episodes", type=int, default=16)
    parser.add_argument("--checkpoint-interval", type=int, default=25_000_000)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    config = PPOConfig(**{f.name: getattr(args, f.name) for f in fields(defaults)})
    config.validate()
    if min(args.eval_episodes, args.validation_episodes, args.checkpoint_interval, args.log_interval) <= 0:
        raise ValueError("Evaluation counts and checkpoint/log intervals must be positive")
    uuid = require_monitored_gpu()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("Outputs must remain in the project")
    run_dir.mkdir(parents=True, exist_ok=True)
    env = make_environment()
    actor, frozen, source = load_frozen_pool(args.population_dir, env)
    frozen_payload = serialization.to_bytes(jax.device_get(frozen))
    identity = {"config": asdict(config), "seed": args.seed, "source_population": source,
                "sources": sources(), "ego_role": 0, "protocol_version": 1,
                "eval_episodes": args.eval_episodes, "validation_episodes": args.validation_episodes,
                "checkpoint_interval": args.checkpoint_interval,
                "packages": {n: version(n) for n in ("jax", "jaxlib", "flax", "optax", "jaxmarl")}}
    config_path = run_dir / "config.json"
    if config_path.exists():
        if not (args.resume or args.evaluate_only):
            raise FileExistsError("Run exists; choose a new directory or --resume")
        if json.loads(config_path.read_text())["identity"] != identity:
            raise ValueError("Resume identity differs from the saved protocol/source")
    else:
        if args.resume or args.evaluate_only:
            raise FileNotFoundError("No saved run to resume/evaluate")
        atomic_json(config_path, {"created_at": utc_now(), "config": asdict(config), "seed": args.seed,
                                  "ego_role": 0, "source_population": source, "identity": identity,
                                  "scope": SCOPE, "gpu_uuid": uuid, "physical_gpu": 2,
                                  "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
                                  "training_sampling": "Uniform member selection at reset; identity fixed within episode.",
                                  "evaluation_seed": args.seed + 3_000_000,
                                  "validation_seed": args.seed + 2_000_000,
                                  "trace_seeds": [args.seed + 4_000_000 + i for i in range(8)]})
    trainer = FrozenPoolTrainer(env, actor, frozen, config)
    started = time.monotonic()
    initial = trainer.initialize(jax.random.PRNGKey(args.seed))
    jax.block_until_ready(initial)
    runner = initial
    checkpoint = run_dir / "runner.msgpack"
    if args.resume or args.evaluate_only:
        runner = jax.device_put(serialization.from_bytes(initial, checkpoint.read_bytes()))
    if args.resume:
        recovery = reconcile_resume_history(run_dir, int(runner.update) * config.steps_per_update)
        payload = serialization.to_bytes(jax.device_get(runner.train_state.params))
        policy_path = run_dir / "ego.msgpack"
        if policy_path.exists() and policy_path.read_bytes() != payload:
            backup = run_dir / "resume_recovery" / utc_now().replace(":", "-")
            backup.mkdir(parents=True, exist_ok=True)
            atomic_bytes(backup / "ego.msgpack", policy_path.read_bytes())
        atomic_bytes(policy_path, payload)
        print(json.dumps({"resumed_from_step": int(runner.update) * config.steps_per_update,
                          "archived_abandoned_history": recovery}), flush=True)
    history_path = run_dir / "validation.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    initial_update = int(runner.update)
    next_checkpoint = ((initial_update * config.steps_per_update) // args.checkpoint_interval + 1) * args.checkpoint_interval
    if initial_update == 0 and not args.evaluate_only:
        rows = evaluate(trainer, runner.train_state.params, args.validation_episodes, args.seed + 2_000_000)
        atomic_json(run_dir / "initial_evaluation.json", {"environment_steps": 0, "results": rows})
    counts, sums, member_steps = np.zeros(8), np.zeros(8), np.zeros(8)
    if not args.evaluate_only:
        with (run_dir / "training.jsonl").open("a") as log:
            for iteration in range(initial_update, config.num_updates):
                runner, raw = trainer.update(runner)
                stats = {key: np.asarray(value) for key, value in jax.device_get(raw).items()}
                if any(not np.isfinite(v).all() for v in stats.values()):
                    raise FloatingPointError(f"Nonfinite ego statistics at update {iteration + 1}")
                counts += stats["member_completed_episodes"]
                sums += stats["member_episode_return_sums"]
                member_steps += stats["member_environment_steps"]
                steps = (iteration + 1) * config.steps_per_update
                if (iteration + 1) % args.log_interval == 0 or iteration in (initial_update, config.num_updates - 1):
                    record = {k: v.tolist() for k, v in stats.items()}
                    record.update(environment_steps=steps, elapsed_seconds=time.monotonic() - started,
                                  segment_steps=steps - initial_update * config.steps_per_update,
                                  segment_start_step=initial_update * config.steps_per_update,
                                  episode_mean_return=float(sums.sum() / counts.sum()) if counts.sum() else None,
                                  member_episode_counts=counts.astype(int).tolist(),
                                  member_episode_return_sums=sums.tolist(),
                                  member_environment_steps=member_steps.astype(int).tolist(),
                                  member_mean_returns=[float(s / c) if c else None for s, c in zip(sums, counts)])
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                    print(json.dumps({k: record[k] for k in ("environment_steps", "elapsed_seconds",
                                     "episode_mean_return", "shaping_weight", "entropy")}), flush=True)
                    counts, sums, member_steps = np.zeros(8), np.zeros(8), np.zeros(8)
                if steps >= next_checkpoint or iteration == config.num_updates - 1:
                    jax.block_until_ready(runner)
                    atomic_bytes(checkpoint, serialization.to_bytes(jax.device_get(runner)))
                    payload = serialization.to_bytes(jax.device_get(runner.train_state.params))
                    atomic_bytes(run_dir / "ego.msgpack", payload)
                    (run_dir / "policy_checkpoints").mkdir(exist_ok=True)
                    atomic_bytes(run_dir / "policy_checkpoints" / f"ego_step_{steps:012d}.msgpack", payload)
                    rows = evaluate(trainer, runner.train_state.params, args.validation_episodes, args.seed + 2_000_000)
                    report = {"environment_steps": steps, "results": rows, "ego_sha256": hashlib.sha256(payload).hexdigest()}
                    history.append(report)
                    atomic_json(history_path, history)
                    atomic_json(run_dir / "checkpoint_evaluations" / f"{steps:012d}.json", report)
                    print(json.dumps({"validation_steps": steps, "returns": [r["mean"] for r in rows]}), flush=True)
                    verify_source(source)
                    next_checkpoint = (steps // args.checkpoint_interval + 1) * args.checkpoint_interval
    restored = jax.device_put(serialization.from_bytes(initial, checkpoint.read_bytes()))
    same_tree(runner.train_state.params, restored.train_state.params)
    policy = serialization.from_bytes(initial.train_state.params, (run_dir / "ego.msgpack").read_bytes())
    same_tree(restored.train_state.params, policy)
    rows = evaluate(trainer, policy, args.eval_episodes, args.seed + 3_000_000)
    baseline = {mode: trainer.evaluate_cells(policy, range(8), episodes=args.eval_episodes,
                                            seed=args.seed + 3_000_000, ego_mode=mode)
                for mode in ("stay", "random")}
    for row in rows:
        i = row["member"]
        row.update(reference_selfplay_mean=source["reference_selfplay_means"][i],
                   ego_stay_mean=baseline["stay"][i]["mean"], ego_random_mean=baseline["random"][i]["mean"],
                   ego_stay_returns=baseline["stay"][i]["returns"], ego_random_returns=baseline["random"][i]["returns"])
    working = [r["member"] for r in rows if r["mean"] >= 20 and r["positive_episode_fraction"] >= 0.8]
    verify_source(source)
    same_tree(serialization.msgpack_restore(frozen_payload), trainer.teammate_params)
    evaluation = {"schema_version": 1, "created_at": utc_now(), "environment": "Overcooked/counter_circuit",
                  "method": "Shared feed-forward PPO ego with frozen BRDiv role-1 teammates", "scope": SCOPE,
                  "ego_role": 0, "training_seed": args.seed, "environment_steps": int(restored.update) * config.steps_per_update,
                  "backend": jax.default_backend(), "checkpoint_reloaded": True, "frozen_population_verified": True,
                  "episodes_per_member": args.eval_episodes, "evaluation_seed": args.seed + 3_000_000,
                  "functional_members": working, "functional_member_count": len(working),
                  "functional_check": "Mean sparse return >=20 and >=80% episodes with a delivery; not a convergence certificate.",
                  "results": rows, "wall_seconds_this_invocation": time.monotonic() - started}
    atomic_json(run_dir / "evaluation.json", evaluation)
    traces = []
    for i in range(8):
        trace = trainer.trace_episode(policy, i, args.seed + 4_000_000 + i)
        trace.update(member=i, pair=[-1, i])
        traces.append(trace)
    atomic_json(run_dir / "episode_traces.json", {"traces": traces,
                "selection_note": "One episode per teammate with seeds fixed before training; no best-episode selection."})
    atomic_json(run_dir / "ego_manifest.json", {"environment": evaluation["environment"], "ego_role": 0,
                "path": "ego.msgpack", "sha256": digest(run_dir / "ego.msgpack"),
                "environment_steps": evaluation["environment_steps"], "source_population": source,
                "architecture": {"class": "nest_motivation.ppo.ActorCritic", "hidden_size": config.hidden_size,
                                 "activation": "tanh", "recurrent": False, "action_count": 6,
                                 "outputs": "categorical logits, scalar value", "parameter_tree": "Flax variables with params collection"},
                "observation": {"shape": list(env.observation_space("agent_0").shape), "flatten_order": "C",
                                "dtype": "float32", "partner_identity_input": False},
                "independent_reload_exact": True, "frozen_population_verified": True, "scope": SCOPE})
    if sources() != identity["sources"]:
        raise RuntimeError("Source changed during training; results require separate provenance")
    print(json.dumps({"status": "completed", "functional_members": working,
                      "mean_returns": [r["mean"] for r in rows], "wall_seconds": evaluation["wall_seconds_this_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
