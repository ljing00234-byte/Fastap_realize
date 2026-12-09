"""Measure unchanged HSP update components in separate monitored GPU processes.

Phase boundaries change compiler fusion and materialize rollout arrays. Their
times locate expensive regions, but are not an additive production breakdown.
No profiling result or state is promoted into the training population.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_hsp_speed import file_sha, source_hashes, write_json
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu

PHASES = ("full", "rollout", "policy0", "policy1")


def profile(args):
    jax, device_snapshot = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    import jax.numpy as jnp
    import jaxlib
    import numpy as np
    from hsp_gpu import IMPLEMENTATION_VERSION, HSP_SOURCE_COMMIT
    from hsp_gpu.agents import AgentConfig, HSPAgent
    from hsp_gpu.checkpoints import fingerprint, load_checkpoint, tree_digest
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.training import PPOConfig, S1Trainer, TrainingBatch

    metadata_path = Path(str(args.checkpoint) + ".json")
    checkpoint_metadata = json.loads(metadata_path.read_text())
    configuration = checkpoint_metadata["config"]
    if (configuration.get("implementation") != IMPLEMENTATION_VERSION or
            configuration.get("hsp_source_commit") != HSP_SOURCE_COMMIT or
            configuration.get("layout") != "random3" or configuration.get("horizon") != 400 or
            configuration.get("stage") != "stage1_one_biased_adaptive_pair"):
        raise ValueError("Expected a compatible Counter Circuit HSP S1 checkpoint")
    checkpoint_sha, metadata_sha = file_sha(args.checkpoint), file_sha(metadata_path)
    if checkpoint_sha != checkpoint_metadata["payload_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    if fingerprint(configuration) != checkpoint_metadata["config_sha256"]:
        raise ValueError("Checkpoint configuration checksum mismatch")
    sources = source_hashes()
    sources[str(Path(__file__).relative_to(ROOT))] = file_sha(Path(__file__))
    description = {
        "purpose": "bounded_component_timing_only", "phase": args.phase,
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_sha,
        "checkpoint_metadata_sha256": metadata_sha, "configuration": configuration,
        "source_files_sha256": sources, "jax_version": jax.__version__,
        "jaxlib_version": jaxlib.__version__, "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "physical_gpu": device_snapshot["physical_index"], "gpu_uuid": device_snapshot["uuid"],
        "expected_peak_mib": args.expected_peak_mib,
        "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
        "repeats": args.repeats, "warmup_repeats_discarded": 1,
        "timing_scope": "Phase function plus block_until_ready, excluding audits and JSON",
        "fixed_input_repeated": True, "phase_times_are_additive": False,
        "limitation": "Separate compilation changes fusion and materializes rollout arrays; use for localization only.",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.run_dir / "metadata.json", description)

    with jax.default_device(jax.devices("gpu")[0]):
        environment = HSPEnvironment(horizon=configuration["horizon"])
        agent = HSPAgent(AgentConfig(**configuration["agent"]), environment.obs_shape, environment.action_dim)
        config = PPOConfig(**configuration["ppo"])
        config.validate()
        weights = jnp.asarray(configuration["hidden_weights"], jnp.float32)
        trainer = S1Trainer(agent, environment, config, weights)
        state = load_checkpoint(args.checkpoint, trainer.initialize(jax.random.PRNGKey(configuration["seed"])),
                                configuration)
        jax.block_until_ready(state)
        description["initial_state_sha256"] = tree_digest(state)
        description["initial_update_count"] = int(state.update_count)
        description["initial_environment_steps"] = int(state.environment_steps)
        preparation_seconds = 0.0
        if args.phase == "full":
            function, inputs = trainer.update, (state,)
        elif args.phase == "rollout":
            function, inputs = jax.jit(trainer._collect_rollout), (state,)
        else:
            # Only one role's optimizer executable is present in this process.
            # Produce the exact source rollout once, then release its executable
            # caches before compiling the optimizer. The arrays remain on GPU.
            collect = jax.jit(trainer._collect_rollout)
            before = time.monotonic()
            following, trajectory, advantages, targets = collect(state)
            jax.block_until_ready((following, trajectory, advantages, targets))
            preparation_seconds = time.monotonic() - before
            del collect
            jax.clear_caches()
            gc.collect()
            role = int(args.phase[-1])

            def optimize_one(following, trajectory, advantages, targets):
                keys = jax.random.split(following.rng, 3)
                role_advantage = advantages[:, :, role].reshape(-1)
                role_advantage = (role_advantage - role_advantage.mean()) / (role_advantage.std() + 1e-5)
                flatten = lambda data: data[:, :, role].reshape((config.steps_per_update,) + data.shape[3:])
                batch = TrainingBatch(
                    flatten(trajectory.observations), flatten(trajectory.critic_observations),
                    flatten(trajectory.actions), flatten(trajectory.log_probs),
                    flatten(trajectory.normalized_values), role_advantage, flatten(targets))
                return trainer._optimize_policy(following.train_states[role], batch, keys[role + 1])

            function = jax.jit(optimize_one)
            inputs = (following, trajectory, advantages, targets)

        def audit(output):
            leaves = jax.tree.leaves(output)
            arrays = [leaf for leaf in leaves if isinstance(leaf, jax.Array)]
            if not arrays or any(any(device.platform != "gpu" for device in array.devices()) for array in arrays):
                raise AssertionError("Profile arrays must remain on GPU")
            if not all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.device_get(leaves)):
                raise FloatingPointError("Nonfinite profiling output")
            result = {"output_sha256": tree_digest(output), "all_arrays_on_gpu": True, "all_finite": True}
            if args.phase == "full":
                next_state, metrics = output
                result.update(policy_state_sha256=[tree_digest(policy) for policy in next_state.train_states],
                              env_state_sha256=tree_digest(next_state.env_state),
                              observations_sha256=tree_digest(next_state.observations),
                              metrics_sha256=tree_digest(metrics))
            elif args.phase == "rollout":
                following, trajectory, advantages, targets = output
                result.update(env_state_sha256=tree_digest(following.env_state),
                              observations_sha256=tree_digest(following.observations),
                              trajectory_sha256=tree_digest(trajectory))
            else:
                policy, metrics = output
                result.update(policy_state_sha256=tree_digest(policy), metrics_sha256=tree_digest(metrics))
            return result

        before = time.monotonic()
        output = function(*inputs)
        jax.block_until_ready(output)
        warmup_seconds = time.monotonic() - before
        warmup_audit = audit(output)
        del output
        write_json(args.run_dir / "metadata.json", description)
        rows = []
        for index in range(args.repeats):
            before = time.monotonic()
            output = function(*inputs)
            jax.block_until_ready(output)
            seconds = time.monotonic() - before
            checked = audit(output)
            if checked != warmup_audit:
                raise AssertionError("Fixed-input phase changed between repetitions")
            row = {"repeat": index + 1, "phase_seconds": seconds, **checked}
            rows.append(row)
            write_json(args.run_dir / "progress.json", row)
            with (args.run_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps({"phase": args.phase, "repeat": index + 1, "seconds": seconds}), flush=True)
            del output
        if tree_digest(state) != description["initial_state_sha256"]:
            raise AssertionError("Profiling mutated the restored checkpoint state")
        for path, expected in sources.items():
            if file_sha(ROOT / path) != expected:
                raise RuntimeError("Source changed during profiling: " + path)
        if file_sha(args.checkpoint) != checkpoint_sha or file_sha(metadata_path) != metadata_sha:
            raise RuntimeError("Input checkpoint changed during profiling")
        durations = [row["phase_seconds"] for row in rows]
        result = {"status": "complete", **description, "warmup_seconds": warmup_seconds,
                  "untimed_rollout_preparation_seconds": preparation_seconds,
                  "repetitions": rows, "mean_phase_seconds": statistics.mean(durations),
                  "median_phase_seconds": statistics.median(durations),
                  "checkpoint_unchanged": True, "source_unchanged": True,
                  "all_arrays_on_gpu": True, "profile_states_promoted_to_training": False,
                  "finished_at": datetime.now(timezone.utc).isoformat()}
        write_json(args.run_dir / "result.json", result)
        write_json(args.run_dir / "status.json", {"status": "complete", "phase": args.phase})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--phase", choices=("all",) + PHASES, default="all")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768, 1024), default=768)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir, args.checkpoint = args.run_dir.resolve(), args.checkpoint.resolve()
    if ROOT / "outputs" not in args.run_dir.parents or ROOT / "outputs" not in args.checkpoint.parents:
        raise ValueError("Profile output and checkpoint must remain in project outputs/")
    if not args.checkpoint.is_file() or not Path(str(args.checkpoint) + ".json").is_file():
        raise ValueError("An existing checkpoint and metadata are required")
    if not 1 <= args.repeats <= 50:
        raise ValueError("Use 1..50 fixed-input repetitions")
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/hsp-env.sh before profiling")
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Choose a fresh profile output directory")
        phases = PHASES if args.phase == "all" else (args.phase,)
        results = {}
        try:
            for phase in phases:
                run_dir = args.run_dir / phase if args.phase == "all" else args.run_dir
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                command = [str(Path(__file__).resolve()), str(run_dir), "--checkpoint", str(args.checkpoint),
                           "--phase", phase, "--repeats", str(args.repeats), "--expected-peak-mib", str(args.expected_peak_mib),
                           "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
                run_monitored(run_dir / "launches" / stamp, command, args.expected_peak_mib,
                              python=ROOT / "envs/hsp-gpu/bin/python")
                results[phase] = json.loads((run_dir / "result.json").read_text())
            if args.phase == "all":
                complete = results["full"]["repetitions"][0]
                rollout = results["rollout"]["repetitions"][0]
                comparison = {
                    "rollout_env_and_observations_bitwise_equal_to_full": all(
                        complete[key] == rollout[key] for key in ("env_state_sha256", "observations_sha256")),
                    "split_policy_states_bitwise_equal_to_full": [
                        results[f"policy{role}"]["repetitions"][0]["policy_state_sha256"] == complete["policy_state_sha256"][role]
                        for role in range(2)],
                }
                write_json(args.run_dir / "result.json", {
                    "status": "complete", "phases": results, "cross_phase_comparison": comparison,
                    "phase_times_are_additive": False, "profile_states_promoted_to_training": False})
                write_json(args.run_dir / "status.json", {"status": "complete", "phase": "all"})
        except BaseException as exc:
            args.run_dir.mkdir(parents=True, exist_ok=True)
            write_json(args.run_dir / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            raise
        return
    if args.phase == "all":
        parser.error("Internal worker requires one phase")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.run_dir / "status.json", {"status": "running", "phase": args.phase})
    try:
        profile(args)
    except BaseException as exc:
        write_json(args.run_dir / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
