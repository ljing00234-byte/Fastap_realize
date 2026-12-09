"""Run official JaxAHT algorithms without reimplementing their losses or PPO.

The only model adaptation copies the unchanged actor of a frozen confederate into
the upstream MLP policy, whose unused critic is zeroed. This allows upstream's
homogeneous AgentPopulation to hold BRDiv and TrajeDi actors together. Native
checkpoints are retained, and action/logit equivalence is checked before export.

GPU admission and monitoring belong to the external monitored launcher.
Importing this module and building a plan do not initialize JAX or CUDA.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / "third_party" / "JaxAHT"
UPSTREAM_COMMIT = "87a9e44b9b4c24167905b462f7bf0e3fc554346b"
TASK = "overcooked-v1/counter_circuit"
TRAIN_STAGES = ("brdiv", "trajedi", "ego-brdiv", "ego-trajedi", "ego-union")


def _json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_upstream():
    head = subprocess.check_output(
        ["git", "-C", str(UPSTREAM_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != UPSTREAM_COMMIT:
        raise RuntimeError(f"Upstream must be pinned to {UPSTREAM_COMMIT}, found {head}")
    changes = subprocess.check_output(
        ["git", "-C", str(UPSTREAM_ROOT), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    )
    if changes.strip():
        raise RuntimeError("Official JaxAHT tracked source has local edits; refusing to label it upstream.")
    upstream_path = str(UPSTREAM_ROOT)
    if upstream_path not in sys.path:
        sys.path.insert(0, upstream_path)


def _step_budget(stage, algorithm):
    if stage == "trajedi":
        env_count = 2 * algorithm["NUM_ENVS_CONFS"] + algorithm["NUM_ENVS_BR"]
    else:
        env_count = algorithm["NUM_ENVS"]
    per_update = int(algorithm["ROLLOUT_LENGTH"] * env_count)
    updates = int(float(algorithm["TOTAL_TIMESTEPS"]) // per_update)
    return {
        "configured_timesteps": int(float(algorithm["TOTAL_TIMESTEPS"])),
        "timesteps_per_update_official_counter": per_update,
        "num_updates": updates,
        "executed_timesteps_official_counter": updates * per_update,
        "counter_note": (
            "TrajeDi counts rollout_length * (2 * conf_envs + br_envs); this is the "
            "upstream counter, not necessarily identical physical interactions per member."
            if stage == "trajedi" else
            "Upstream counts rollout_length * num_envs; population-member and "
            "cross-play workloads are not separately added to this configured counter."
        ),
    }


def build_config(stage, *, seed=7, population_size=8, updates=None,
                 num_envs=None, conf_envs=None, br_envs=None):
    """Compose official Hydra defaults, then record every deliberate override."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if stage not in TRAIN_STAGES:
        raise ValueError(stage)
    if population_size < 2 or updates is not None and updates < 1:
        raise ValueError("population_size must be >=2 and updates must be positive")
    if stage == "brdiv":
        category, base, algorithm = "teammate_generation", "base_config_teammate", "brdiv"
    elif stage == "trajedi":
        category, base, algorithm = "open_ended_training", "base_config_oel", "trajedi"
    else:
        category, base, algorithm = "ego_agent_training", "base_config_ego", "ppo_ego"
    with initialize_config_dir(version_base=None, config_dir=str(UPSTREAM_ROOT / category / "configs")):
        config = compose(config_name=base, overrides=[f"task={TASK}", f"algorithm={algorithm}/{TASK}"])
        defaults = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    effective = copy.deepcopy(defaults)
    overrides = []

    def change(path, value, reason):
        node = effective
        keys = path.split(".")
        for key in keys[:-1]:
            node = node[key]
        previous = node.get(keys[-1])
        node[keys[-1]] = value
        if previous != value:
            overrides.append({"key": path, "official": previous, "effective": value, "reason": reason})

    change("algorithm.TRAIN_SEED", seed, "single requested seed, shared across comparable ego conditions")
    change("run_heldout_eval", False, "held-out benchmark is a separate stage, not environment setup")
    change("logger.mode", "disabled", "local artifact export; no W&B service")
    if stage in ("brdiv", "trajedi"):
        change("algorithm.PARTNER_POP_SIZE", population_size, "user requested eight teammates instead of official five")
        change("algorithm.NUM_SEEDS", 1, "initial one-seed reproduction")
    else:
        change("algorithm.NUM_EGO_TRAIN_SEEDS", 1, "initial one-seed reproduction")
    if stage == "brdiv":
        change("train_ego", False, "train independent common-PPO ego in a separate stage")
    if stage == "trajedi":
        for key, value in (("NUM_ENVS_CONFS", conf_envs), ("NUM_ENVS_BR", br_envs)):
            if value is not None:
                change(f"algorithm.{key}", value, "explicit shared-GPU memory/resource override")
    elif num_envs is not None:
        change("algorithm.NUM_ENVS", num_envs, "explicit shared-GPU memory/resource override")
    a = effective["algorithm"]
    env_keys = ("NUM_ENVS_CONFS", "NUM_ENVS_BR") if stage == "trajedi" else ("NUM_ENVS",)
    for key in env_keys:
        if a[key] < a["NUM_MINIBATCHES"] or a[key] % a["NUM_MINIBATCHES"]:
            raise ValueError(f"{key} must be a positive multiple of NUM_MINIBATCHES={a['NUM_MINIBATCHES']}")
    if updates is not None:
        per_update = _step_budget(stage, a)["timesteps_per_update_official_counter"]
        change("algorithm.TOTAL_TIMESTEPS", updates * per_update, "bounded integration check, not a converged scientific run")
        change("algorithm.NUM_CHECKPOINTS", min(2, updates),
               "bounded check retains first and final updates (one slot when they coincide)")
        change("algorithm.NUM_EVAL_EPISODES", 1, "bounded integration check only")
    budget = _step_budget(stage, a)
    if budget["num_updates"] < 1:
        raise ValueError("Configuration has no complete update")
    return {
        "upstream_commit": UPSTREAM_COMMIT,
        "stage": stage,
        "purpose": "bounded_integration_check" if updates is not None else "official_budget_training",
        "population_size": population_size if stage != "ego-union" else 2 * population_size,
        "official_defaults": defaults,
        "config": effective,
        "overrides": overrides,
        "budget": budget,
        "entrypoint": {
            "brdiv": "teammate_generation.BRDiv.train_brdiv_partners",
            "trajedi": "open_ended_training.trajedi.train_trajedi_partners",
        }.get(stage, "ego_agent_training.ppo_ego.train_ppo_ego_agent"),
        "reporting_return": "base_return (unshaped), never returned_episode_returns as task score",
    }


def _env_signature(algorithm):
    return {
        "ENV_NAME": algorithm["ENV_NAME"],
        "ENV_KWARGS": algorithm["ENV_KWARGS"],
        "ROLLOUT_LENGTH": algorithm["ROLLOUT_LENGTH"],
        "factory_defaults": {"random_reset": True, "max_steps": 400},
        "wrappers": "official make_env + official LogWrapper",
        "upstream_commit": UPSTREAM_COMMIT,
    }


def _save_tree(path, tree):
    import jax
    from flax import serialization
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialization.msgpack_serialize(jax.device_get(tree), in_place=False))
    return _sha(path)


def normalize_frozen_actors(raw_params, native_policy, target_policy, *, env, seed, population_size):
    """Keep actor leaves bitwise; verify distributions/actions against native policy.

    Critics in the target are placeholders only. Upstream PPO never optimizes
    partner_params and AgentPopulation.get_actions does not use their values.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    raw_params = copy.deepcopy(raw_params)
    template = target_policy.init_params(jax.random.PRNGKey(seed + 19))
    actor_names = ("Dense_0", "Dense_1", "Dense_2")
    adapted = jax.tree.map(lambda x: jnp.zeros((population_size,) + x.shape, x.dtype), template)
    for name in actor_names:
        expected = template["params"][name]
        original = raw_params["params"][name]
        for leaf, shape_example in expected.items():
            if original[leaf].shape != (population_size,) + shape_example.shape:
                raise ValueError(f"Unexpected native actor shape at {name}/{leaf}")
        adapted["params"][name] = original

    reset_obs, state = env.reset(jax.random.PRNGKey(seed + 23))
    # Real reset observations, zero and diverse nonzero probes; both available
    # and masked action sets, using the same random key for sampling.
    probes = jnp.concatenate([
        jnp.stack([reset_obs[a] for a in env.agents]),
        jnp.zeros((1, target_policy.obs_dim)),
        jax.random.normal(jax.random.PRNGKey(seed + 29), (13, target_policy.obs_dim)),
    ])
    real_masks = env.get_avail_actions(state)
    masks = jnp.ones((len(probes), target_policy.action_dim))
    masks = masks.at[:2].set(jnp.stack([real_masks[a] for a in env.agents]))
    masks = masks.at[3::2, 0].set(0)
    verified = []
    for idx in range(population_size):
        native = jax.tree.map(lambda x, index=idx: x[index], raw_params)
        copied = jax.tree.map(lambda x, index=idx: x[index], adapted)
        native_inputs = ((probes, jnp.zeros((len(probes), native_policy.pop_size)), masks)
                         if hasattr(native_policy, "pop_size") else (probes, masks))
        before = native_policy.network.apply(native, native_inputs)[0]
        after = target_policy.network.apply(copied, (probes, masks))[0]
        if not np.array_equal(np.asarray(before.logits), np.asarray(after.logits)):
            raise AssertionError(f"Actor normalization changed logits for member {idx}")
        rng = jax.random.PRNGKey(seed + 100 + idx)
        action_kwargs = {"obs": probes, "done": jnp.zeros(len(probes), bool), "avail_actions": masks,
                         "hstate": None, "rng": rng}
        for test_mode in (False, True):
            old_actions, _ = native_policy.get_action(native, **action_kwargs, test_mode=test_mode)
            new_actions, _ = target_policy.get_action(copied, **action_kwargs, test_mode=test_mode)
            if not np.array_equal(np.asarray(old_actions), np.asarray(new_actions)):
                raise AssertionError(f"Actor normalization changed sampled/greedy actions for member {idx}")
        verified.append(idx)
    return adapted, {
        "verified_members": verified, "probe_observations_per_member": len(probes),
        "actor_weight_transfer": "Dense_0, Dense_1, Dense_2 copied without arithmetic",
        "logits_bitwise_equal": True, "same_key_sampled_actions_equal": True,
        "greedy_actions_equal": True, "masked_and_unmasked_actions": True,
        "unused_target_critic": "zero-filled; never optimized or used for partner actions",
    }


def _export_pool(out, stage, algorithm, env, run_dir, purpose):
    import jax
    from agents.mlp_actor_critic_agent import (
        ActorWithConditionalCriticPolicy,
        ActorWithDoubleCriticPolicy,
        MLPActorCriticPolicy,
    )

    k = algorithm["PARTNER_POP_SIZE"]
    raw = jax.tree.map(lambda x: x[0], out["final_params_conf"])
    if any(x.shape[0] != k for x in jax.tree.leaves(raw)):
        raise ValueError("Unexpected confederate population axis")
    dims = {"action_dim": env.action_space(env.agents[0]).n,
            "obs_dim": env.observation_space(env.agents[0]).shape[0]}
    native_policy = (ActorWithConditionalCriticPolicy(**dims, pop_size=k) if stage == "brdiv"
                     else ActorWithDoubleCriticPolicy(**dims))
    target_policy = MLPActorCriticPolicy(**dims)
    adapted, checks = normalize_frozen_actors(
        raw, native_policy, target_policy, env=env, seed=algorithm["TRAIN_SEED"], population_size=k,
    )
    pool_dir = run_dir / "pool"
    native_sha = _save_tree(pool_dir / "native_confederates.msgpack", raw)
    adapted_sha = _save_tree(pool_dir / "params.msgpack", adapted)
    manifest = {
        "format": "jax-aht-frozen-actors-v1", "source_algorithm": stage,
        "purpose": purpose,
        "source_key": "final_params_conf", "source_seed_axis": 0,
        "population_size": k, "seed": algorithm["TRAIN_SEED"],
        "native_policy": type(native_policy).__name__, "policy": "MLPActorCriticPolicy",
        "actor_activation": "tanh", "actor_hidden_dim": 64,
        **dims, "environment": _env_signature(algorithm),
        "native_sha256": native_sha, "params_sha256": adapted_sha,
        "actor_equivalence": checks,
        "members": [f"{stage}/seed{algorithm['TRAIN_SEED']}/confederate{i}" for i in range(k)],
        "native_protagonist_note": "final_params_br is retained in the full upstream artifact, not used as the independent PPO ego",
    }
    _json(pool_dir / "manifest.json", manifest)
    return manifest


def load_frozen_pool(source, *, expected_environment=None):
    import jax
    import jax.numpy as jnp
    from flax import serialization

    path = Path(source).resolve()
    pool_dir = path if (path / "manifest.json").is_file() else path / "pool"
    manifest = json.loads((pool_dir / "manifest.json").read_text())
    if manifest["format"] != "jax-aht-frozen-actors-v1":
        raise ValueError("Unsupported partner pool format")
    if (manifest["policy"], manifest["actor_activation"], manifest["actor_hidden_dim"]) != (
        "MLPActorCriticPolicy", "tanh", 64
    ):
        raise ValueError("Frozen pool does not match the pinned official actor architecture")
    if expected_environment is not None and manifest["environment"] != expected_environment:
        raise ValueError("Frozen partner pool and ego environment do not match")
    weights = pool_dir / "params.msgpack"
    if _sha(weights) != manifest["params_sha256"]:
        raise ValueError(f"Frozen pool checksum mismatch: {weights}")
    params = jax.tree.map(jnp.asarray, serialization.msgpack_restore(weights.read_bytes()))
    if any(x.shape[0] != manifest["population_size"] for x in jax.tree.leaves(params)):
        raise ValueError("Malformed frozen pool population axis")
    return params, manifest


def validate_source_purposes(purpose, manifests):
    """Do not silently promote smoke-test populations into formal training data."""
    if purpose != "bounded_integration_check" and any(
        manifest["purpose"] != "official_budget_training" for manifest in manifests
    ):
        raise ValueError("Formal ego training requires official-budget source pools; bounded-check pools are not valid inputs")


def _evaluate_ego(out, policy, pool, params, env, algorithm):
    import jax
    import numpy as np
    from common.run_episodes import run_episodes

    ego = jax.tree.map(lambda x: x[0], out["final_params"])
    # Sequential partners limit peak memory and preserve upstream's recurrent
    # state/reset and stochastic action semantics through run_episodes.
    rows = []
    key = jax.random.PRNGKey(algorithm["TRAIN_SEED"] + 400000)
    for idx in range(pool.pop_size):
        partner = jax.tree.map(lambda x, index=idx: x[index], params)
        infos = run_episodes(
            key, env, ego, policy, partner, pool.policy_cls,
            max_episode_steps=algorithm["ROLLOUT_LENGTH"], num_eps=algorithm["NUM_EVAL_EPISODES"],
        )
        jax.block_until_ready(infos)
        if "base_return" not in infos:
            raise KeyError("Official environment evaluation did not expose unshaped base_return")
        returns = np.asarray(infos["base_return"])
        if not np.isfinite(returns).all():
            raise ValueError("Nonfinite evaluation return")
        rows.append({"partner_index": idx, "base_return": returns.tolist(),
                     "mean_base_return": float(returns.mean())})
    return {"score": "base_return", "episodes_per_partner": algorithm["NUM_EVAL_EPISODES"],
            "test_mode": False, "evaluation_seed": algorithm["TRAIN_SEED"] + 400000,
            "rows": rows, "scope": "training-pool evaluation only; not held-out generalization"}


def verify_native_checkpoint(saved_path, original, parameter_keys):
    """Restore final parameters as NumPy arrays without a JAX CPU backend.

    The monitored launcher intentionally enables only CUDA. Disk verification
    therefore requests NumPy restoration, not CPU-device JAX sharding, and
    excludes the potentially large metric history using Orbax transforms.
    """
    import jax
    import numpy as np
    import orbax.checkpoint as ocp

    verified = {}
    checkpointer = ocp.PyTreeCheckpointer()
    try:
        metadata = checkpointer.metadata(str(saved_path))
        for key in parameter_keys:
            subtree = metadata[key]
            item = {key: jax.tree.map(
                lambda leaf: np.empty(leaf.shape, dtype=leaf.dtype) if hasattr(leaf, "shape") else leaf,
                subtree,
            )}
            restore_args = {key: jax.tree.map(
                lambda leaf: ocp.ArrayRestoreArgs(restore_type=np.ndarray)
                if hasattr(leaf, "shape") else ocp.RestoreArgs(),
                subtree,
            )}
            restored = checkpointer.restore(
                str(saved_path), item=item, transforms={key: ocp.Transform()}, restore_args=restore_args,
            )[key]
            before, before_tree = jax.tree.flatten(original[key])
            after, after_tree = jax.tree.flatten(restored)
            if before_tree != after_tree or len(before) != len(after):
                raise AssertionError(f"Checkpoint restoration changed tree structure: {key}")
            for lhs, rhs in zip(before, after):
                a, b = np.asarray(lhs), np.asarray(rhs)
                if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                    raise AssertionError(f"Checkpoint restoration changed native weights: {key}")
            verified[key] = {"bitwise_equal": True, "leaves_checked": len(before),
                             "restore_type": "numpy.ndarray"}
    finally:
        checkpointer.close()
    return verified


def run_stage(plan, run_dir, *, brdiv_source=None, trajedi_source=None):
    """Must be called only after the external shared-GPU admission check."""
    import jax
    import jax.numpy as jnp
    from agents.mlp_actor_critic_agent import (
        ActorWithConditionalCriticPolicy,
        MLPActorCriticPolicy,
    )
    from agents.population_interface import AgentPopulation
    from common.save_load_utils import save_train_run
    from envs.log_wrapper import LogWrapper

    from envs import make_env

    if jax.default_backend() != "gpu":
        raise RuntimeError("JaxAHT experiment must use the admitted GPU; CPU fallback is disabled")
    stage = plan["stage"]
    algorithm = copy.deepcopy(plan["config"]["algorithm"])
    env = LogWrapper(make_env(algorithm["ENV_NAME"], copy.deepcopy(algorithm["ENV_KWARGS"])))
    started = time.monotonic()
    _json(run_dir / "status.json", {"status": "running", "stage": stage, "purpose": plan["purpose"]})
    print(json.dumps({"event": "official_training_start", "stage": stage, **plan["budget"]}), flush=True)
    if stage == "brdiv":
        from functools import partial

        from teammate_generation.BRDiv import train_brdiv_partners
        policy = ActorWithConditionalCriticPolicy(
            action_dim=env.action_space(env.agents[0]).n,
            obs_dim=env.observation_space(env.agents[0]).shape[0], pop_size=algorithm["PARTNER_POP_SIZE"],
        )
        rngs = jax.random.split(jax.random.PRNGKey(algorithm["TRAIN_SEED"]), algorithm["NUM_SEEDS"])
        train = jax.jit(jax.vmap(partial(train_brdiv_partners, env=env, config=algorithm,
                                        conf_policy=policy, br_policy=policy)))
        out = train(rngs)
    elif stage == "trajedi":
        from open_ended_training.trajedi import train_trajedi_partners
        _, train_rng, _ = jax.random.split(jax.random.PRNGKey(algorithm["TRAIN_SEED"]), 3)
        out = train_trajedi_partners(algorithm, env, train_rng)
    else:
        from ego_agent_training.ppo_ego import train_ppo_ego_agent
        from ego_agent_training.utils import initialize_ego_agent
        sources = ([brdiv_source] if stage == "ego-brdiv" else [trajedi_source]
                   if stage == "ego-trajedi" else [brdiv_source, trajedi_source])
        loaded = [load_frozen_pool(p, expected_environment=_env_signature(algorithm)) for p in sources]
        validate_source_purposes(plan["purpose"], [manifest for _, manifest in loaded])
        expected_algorithms = (["brdiv"] if stage == "ego-brdiv" else ["trajedi"]
                               if stage == "ego-trajedi" else ["brdiv", "trajedi"])
        if [manifest["source_algorithm"] for _, manifest in loaded] != expected_algorithms:
            raise ValueError("Source algorithm does not match the requested ego condition")
        for _, manifest in loaded:
            if manifest["population_size"] != plan["population_size"] // (2 if stage == "ego-union" else 1):
                raise ValueError("Source pool size differs from requested population size")
        params = (loaded[0][0] if len(loaded) == 1 else
                  jax.tree.map(lambda *xs: jnp.concatenate(xs, axis=0), *[p for p, _ in loaded]))
        first_manifest = loaded[0][1]
        partner_policy = MLPActorCriticPolicy(action_dim=first_manifest["action_dim"], obs_dim=first_manifest["obs_dim"])
        pool = AgentPopulation(plan["population_size"], partner_policy)
        _, _, init_ego_rng, train_rng = jax.random.split(jax.random.PRNGKey(algorithm["TRAIN_SEED"]), 4)
        ego_policy, init_ego_params = initialize_ego_agent(algorithm, env, init_ego_rng)
        _json(run_dir / "frozen_sources.json", {"sources": [str(Path(p).resolve()) for p in sources],
              "manifests": [m for _, m in loaded], "sampling": "official uniform AgentPopulation; resample at episode end"})
        _save_tree(run_dir / "initial_ego_params.msgpack", init_ego_params)
        out = train_ppo_ego_agent(algorithm, env, train_rng, ego_policy, init_ego_params,
                                  algorithm["NUM_EGO_TRAIN_SEEDS"], pool, params)
    jax.block_until_ready(out)
    training_seconds = time.monotonic() - started
    import numpy as np
    parameter_keys = ("final_params_conf", "final_params_br") if stage in ("brdiv", "trajedi") else ("final_params",)
    for key in parameter_keys:
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(out[key])):
            raise FloatingPointError(f"Official training produced nonfinite weights in {key}")
    # Complete native output, including metrics and both native BR/protagonist
    # and confederates; the original checkpoint structure is not substituted.
    saved = save_train_run(out, str(run_dir), "saved_train_run")
    roundtrip = verify_native_checkpoint(saved, out, parameter_keys)
    result = {"status": "complete", "stage": stage, "purpose": plan["purpose"],
              "training_seconds_including_compile": training_seconds, "native_artifact": saved,
              "finite_final_parameters": True, "convergence_verified": False,
              "native_checkpoint_parameter_roundtrip": roundtrip}
    if stage in ("brdiv", "trajedi"):
        result["pool"] = _export_pool(out, stage, algorithm, env, run_dir, plan["purpose"])
    else:
        result["source_purposes"] = [m["purpose"] for _, m in loaded]
        evaluation = _evaluate_ego(out, ego_policy, pool, params, env, algorithm)
        _json(run_dir / "training_pool_evaluation.json", evaluation)
        result["evaluation"] = "training_pool_evaluation.json"
    result["total_seconds"] = time.monotonic() - started
    _json(run_dir / "status.json", result)
    print(json.dumps({"event": "official_stage_complete", "stage": stage,
                      "training_seconds": training_seconds, "run_dir": str(run_dir)}), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("plan",) + TRAIN_STAGES, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--updates", type=int, help="Bounded integration check; omit to retain official budget")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--conf-envs", type=int)
    parser.add_argument("--br-envs", type=int)
    parser.add_argument("--brdiv-source", type=Path)
    parser.add_argument("--trajedi-source", type=Path)
    args = parser.parse_args(argv)
    check_upstream()
    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to(PROJECT_ROOT):
        parser.error("All outputs must remain inside the project")
    run_dir.mkdir(parents=True, exist_ok=True)
    options = {"seed": args.seed, "population_size": args.population_size, "updates": args.updates,
               "num_envs": args.num_envs, "conf_envs": args.conf_envs, "br_envs": args.br_envs}
    if args.stage == "plan":
        plans = {stage: build_config(stage, **options) for stage in TRAIN_STAGES}
        _json(run_dir / "plan.json", plans)
        print(json.dumps({stage: plan["budget"] for stage, plan in plans.items()}, indent=2))
        return plans
    if args.stage in ("ego-brdiv", "ego-union") and args.brdiv_source is None:
        parser.error("--brdiv-source is required for this stage")
    if args.stage in ("ego-trajedi", "ego-union") and args.trajedi_source is None:
        parser.error("--trajedi-source is required for this stage")
    if (run_dir / "status.json").exists() or (run_dir / "saved_train_run").exists():
        parser.error("Run directory already has an attempted run; select a new directory")
    plan = build_config(args.stage, **options)
    _json(run_dir / "config.json", plan)
    try:
        return run_stage(plan, run_dir, brdiv_source=args.brdiv_source, trajedi_source=args.trajedi_source)
    except BaseException as exc:
        _json(run_dir / "status.json", {"status": "failed", "stage": args.stage,
              "exception": type(exc).__name__, "message": str(exc)})
        raise


if __name__ == "__main__":
    main()
