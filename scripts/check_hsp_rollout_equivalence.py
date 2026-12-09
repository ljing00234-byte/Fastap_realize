"""Compare every transition of one GPU rollout from an immutable checkpoint.

CPU work is limited to file I/O and comparison of copied GPU outputs. Original
and candidate executables run sequentially; validation states never enter the
formal population. One-rollout agreement alone does not authorize adoption.
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu

VARIANTS = ("original", "rollout_unroll2", "rollout_unroll4", "deferred_critic")


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = sorted((ROOT / "hsp_gpu").glob("*.py")) + [
        Path(__file__), ROOT / "scripts/hsp_speed_variants.py",
        ROOT / "scripts/gpu2_monitor.py", ROOT / "scripts/run_nest_experiment1.py",
        ROOT / "requirements-hsp-gpu-env-lock.txt"]
    return {str(p.relative_to(ROOT)): file_sha(p) for p in paths}


def check(args):
    jax, device_snapshot = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    import jax.numpy as jnp
    import jaxlib
    import numpy as np
    from hsp_gpu import IMPLEMENTATION_VERSION, HSP_SOURCE_COMMIT
    from hsp_gpu.agents import AgentConfig, HSPAgent
    from hsp_gpu.checkpoints import fingerprint, load_checkpoint, tree_digest
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.training import PPOConfig
    from scripts.hsp_speed_variants import build_trainer

    metadata_path = Path(str(args.checkpoint) + ".json")
    checkpoint_meta = json.loads(metadata_path.read_text())
    config = checkpoint_meta["config"]
    if (config.get("implementation") != IMPLEMENTATION_VERSION or
            config.get("hsp_source_commit") != HSP_SOURCE_COMMIT or
            config.get("layout") != "random3" or config.get("horizon") != 400 or
            config.get("stage") != "stage1_one_biased_adaptive_pair"):
        raise ValueError("Expected a compatible Counter Circuit S1 checkpoint")
    checkpoint_sha, metadata_sha = file_sha(args.checkpoint), file_sha(metadata_path)
    if (checkpoint_sha != checkpoint_meta["payload_sha256"] or
            fingerprint(config) != checkpoint_meta["config_sha256"]):
        raise ValueError("Checkpoint payload or configuration checksum mismatch")
    sources = source_hashes()
    metadata = {
        "purpose": "one_rollout_numeric_equivalence_diagnostic",
        "execution_variant": args.variant, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha, "checkpoint_metadata_sha256": metadata_sha,
        "configuration": config, "source_files_sha256": sources,
        "jax_version": jax.__version__, "jaxlib_version": jaxlib.__version__,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "physical_gpu": device_snapshot["physical_index"], "gpu_uuid": device_snapshot["uuid"],
        "expected_peak_mib": args.expected_peak_mib,
        "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
        "rtol": 1e-6, "atol": 1e-6,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.run_dir / "metadata.json", metadata)

    def capture(variant):
        # Build/load afresh from the same immutable checkpoint. No output from
        # the first rollout is used as input to the candidate rollout.
        environment = HSPEnvironment(horizon=config["horizon"])
        agent = HSPAgent(AgentConfig(**config["agent"]), environment.obs_shape, environment.action_dim)
        ppo = PPOConfig(**config["ppo"])
        weights = jnp.asarray(config["hidden_weights"], jnp.float32)
        trainer = build_trainer(agent, environment, ppo, weights, variant)
        template = trainer.initialize(jax.random.PRNGKey(config["seed"]))
        state = load_checkpoint(args.checkpoint, template, config)
        jax.block_until_ready(state)
        initial_digest = tree_digest(state)
        collect = jax.jit(trainer._collect_rollout)
        started = time.monotonic()
        output = collect(state)
        jax.block_until_ready(output)
        seconds = time.monotonic() - started
        arrays = [a for a in jax.tree.leaves(output) if isinstance(a, jax.Array)]
        if not arrays or any(any(d.platform != "gpu" for d in a.devices()) for a in arrays):
            raise AssertionError("Every rollout array must reside on GPU")
        copied = jax.tree.map(lambda x: np.array(x, copy=True), jax.device_get(output))
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(copied)):
            raise FloatingPointError("Nonfinite rollout output")
        if tree_digest(state) != initial_digest:
            raise AssertionError("Rollout mutated its input checkpoint state")
        info = {"variant": variant, "seconds_including_compile": seconds,
                "initial_state_sha256": initial_digest,
                "output_sha256": tree_digest(copied),
                "all_arrays_on_gpu": True, "all_finite": True}
        # Release all GPU output/state references and executable caches before
        # compiling the other implementation. The CPU copy is for comparison.
        del output, arrays, state, template, collect, trainer, weights, agent, environment
        jax.clear_caches()
        gc.collect()
        return copied, info

    with jax.default_device(jax.devices("gpu")[0]):
        original, original_info = capture("original")
        write_json(args.run_dir / "progress.json", {"stage": "original_copied", **original_info})
        candidate, candidate_info = capture(args.variant)
    if original_info["initial_state_sha256"] != candidate_info["initial_state_sha256"]:
        raise AssertionError("Original and candidate did not start from identical states")

    def compare(left, right):
        lp, lt = jax.tree.flatten_with_path(left)
        rp, rt = jax.tree.flatten_with_path(right)
        if lt != rt:
            raise AssertionError("Rollout structures differ")
        rows = []
        for (path, a), (_, b) in zip(lp, rp):
            a, b = np.asarray(a), np.asarray(b)
            same_shape_dtype = a.shape == b.shape and a.dtype == b.dtype
            exact = same_shape_dtype and np.array_equal(a, b)
            floating = np.issubdtype(a.dtype, np.inexact)
            close = same_shape_dtype and (bool(np.allclose(a, b, rtol=1e-6, atol=1e-6)) if floating else exact)
            difference = np.abs(a.astype(np.float64) - b.astype(np.float64)) if same_shape_dtype else None
            rows.append({"path": jax.tree_util.keystr(path), "shape": list(a.shape), "dtype": str(a.dtype),
                         "floating": floating, "exact": bool(exact), "allclose": bool(close),
                         "max_absolute_error": float(difference.max()) if difference is not None and difference.size else 0.0})
        return {"all_exact": all(r["exact"] for r in rows),
                "integer_leaves_exact": all(r["exact"] for r in rows if not r["floating"]),
                "allclose": all(r["allclose"] for r in rows),
                "max_absolute_error": max((r["max_absolute_error"] for r in rows), default=0.0),
                "leaves": rows}

    state_check = compare(original[0], candidate[0])
    trajectory_checks = {name: compare(getattr(original[1], name), getattr(candidate[1], name))
                         for name in original[1].__dataclass_fields__}
    numerical = {name: trajectory_checks[name] for name in ("normalized_values", "values")}
    numerical.update(advantages=compare(original[2], candidate[2]), targets=compare(original[3], candidate[3]))
    actor_fields = ("observations", "critic_observations", "actions", "log_probs")
    actor_exact = all(trajectory_checks[name]["all_exact"] for name in actor_fields)
    noncritic_exact = all(entry["all_exact"] for name, entry in trajectory_checks.items()
                         if name not in ("normalized_values", "values"))
    full_check = compare(original, candidate)
    passed = state_check["all_exact"] and noncritic_exact and full_check["allclose"]
    if source_hashes() != sources or file_sha(args.checkpoint) != checkpoint_sha or file_sha(metadata_path) != metadata_sha:
        raise RuntimeError("Source or checkpoint changed during validation")
    result = {"status": "complete", **metadata, "original": original_info, "candidate": candidate_info,
              "validation_passed": bool(passed), "all_exact": full_check["all_exact"],
              "integer_leaves_exact": full_check["integer_leaves_exact"],
              "actor_observations_actions_log_probs_exact": actor_exact,
              "all_noncritic_trajectory_fields_exact": noncritic_exact,
              "following_state_exact": state_check["all_exact"],
              "all_outputs_allclose": full_check["allclose"],
              "trajectory_checks": trajectory_checks, "numeric_checks": numerical,
              "following_state_check": state_check,
              "checked_rollout_steps": config["ppo"]["rollout_length"],
              "checked_parallel_environments": config["ppo"]["num_envs"],
              "comparison_covers_entire_trajectory": True,
              "source_unchanged": True, "checkpoint_unchanged": True,
              "validation_states_promoted_to_training": False,
              "sufficient_for_training_adoption": False,
              "finished_at": datetime.now(timezone.utc).isoformat()}
    write_json(args.run_dir / "result.json", result)
    write_json(args.run_dir / "status.json", {"status": "complete", "validation_passed": bool(passed)})
    print(json.dumps({"status": "complete", "validation_passed": bool(passed),
                      "all_exact": full_check["all_exact"], "all_outputs_allclose": full_check["allclose"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="deferred_critic")
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768, 1024), default=768)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir, args.checkpoint = args.run_dir.resolve(), args.checkpoint.resolve()
    if ROOT / "outputs" not in args.run_dir.parents or ROOT / "outputs" not in args.checkpoint.parents:
        raise ValueError("Outputs and input checkpoint must remain in project outputs/")
    if not args.checkpoint.is_file() or not Path(str(args.checkpoint) + ".json").is_file():
        raise ValueError("Checkpoint and metadata are required")
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/hsp-env.sh before launching")
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Choose a fresh output directory")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--checkpoint", str(args.checkpoint),
                   "--variant", args.variant, "--expected-peak-mib", str(args.expected_peak_mib),
                   "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
        try:
            run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                          python=ROOT / "envs/hsp-gpu/bin/python")
        except BaseException as exc:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            write_json(args.run_dir / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            raise
        return
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.run_dir / "status.json", {"status": "running", "action": "rollout_equivalence"})
    try:
        check(args)
    except BaseException as exc:
        write_json(args.run_dir / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
