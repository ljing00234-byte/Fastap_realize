"""Compare HSP execution settings from one immutable checkpoint on GPU 2.

This measures the unchanged S1 update; it never promotes benchmark states into
the population. Run each XLA_FLAGS setting in a fresh monitored process, then
compare every measured state/parameter/metric digest before adopting a setting.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = sorted((ROOT / "hsp_gpu").glob("*.py")) + [
        Path(__file__), ROOT / "scripts/gpu2_monitor.py",
        ROOT / "scripts/run_nest_experiment1.py", ROOT / "requirements-hsp-gpu-env-lock.txt"]
    return {str(path.relative_to(ROOT)): file_sha(path) for path in paths}


def benchmark(args):
    jax, device_snapshot = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    import jax.numpy as jnp
    import jaxlib
    import numpy as np
    from jaxlib import xla_client
    from hsp_gpu import IMPLEMENTATION_VERSION, HSP_SOURCE_COMMIT
    from hsp_gpu.agents import AgentConfig, HSPAgent
    from hsp_gpu.checkpoints import load_checkpoint, tree_digest, fingerprint
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.training import PPOConfig, S1Trainer

    checkpoint_metadata_path = Path(str(args.checkpoint) + ".json")
    checkpoint_metadata = json.loads(checkpoint_metadata_path.read_text())
    configuration = checkpoint_metadata["config"]
    if (configuration.get("implementation") != IMPLEMENTATION_VERSION or
            configuration.get("hsp_source_commit") != HSP_SOURCE_COMMIT or
            configuration.get("layout") != "random3" or configuration.get("horizon") != 400 or
            configuration.get("stage") != "stage1_one_biased_adaptive_pair"):
        raise ValueError("Expected a compatible 400-step Counter Circuit HSP S1 checkpoint")
    checkpoint_sha = file_sha(args.checkpoint)
    if checkpoint_sha != checkpoint_metadata["payload_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    if fingerprint(configuration) != checkpoint_metadata["config_sha256"]:
        raise ValueError("Checkpoint configuration checksum mismatch")
    sources = source_hashes()
    compile_options = xla_client.CompileOptions()
    metadata = {
        "purpose": "bounded_speed_and_bitwise_equivalence_check",
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_sha,
        "checkpoint_metadata_sha256": file_sha(checkpoint_metadata_path),
        "configuration": configuration, "source_files_sha256": sources,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "jax_version": jax.__version__, "jaxlib_version": jaxlib.__version__,
        "debug_options": str(compile_options.executable_build_options.debug_options),
        "physical_gpu": device_snapshot["physical_index"], "gpu_uuid": device_snapshot["uuid"],
        "device": str(jax.devices("gpu")[0]),
        "expected_peak_mib": args.expected_peak_mib,
        "allocator_overhead_mib": args.allocator_overhead_mib,
        "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
        "measured_updates": args.updates, "warmup_updates_discarded": 1,
        "timing_scope": "trainer.update plus block_until_ready; excludes host checks, digests and JSON",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.run_dir / "metadata.json", metadata)

    def audit(state, metrics):
        leaves = jax.tree.leaves((state, metrics))
        arrays = [leaf for leaf in leaves if isinstance(leaf, jax.Array)]
        if not arrays or any(any(device.platform != "gpu" for device in array.devices()) for array in arrays):
            raise AssertionError("Benchmark state and metrics must remain on the monitored GPU")
        host_leaves = jax.device_get(leaves)
        if not all(np.isfinite(np.asarray(leaf)).all() for leaf in host_leaves):
            raise FloatingPointError("Nonfinite HSP benchmark state or metrics")
        return {
            "state_sha256": tree_digest(state),
            "parameters_sha256": tree_digest(trainer.parameters(state)),
            "metrics_sha256": tree_digest(metrics),
            "update_count": int(state.update_count),
            "environment_steps": int(state.environment_steps),
            "all_arrays_on_gpu": True, "all_finite": True,
        }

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
        initial_digest = tree_digest(state)
        metadata["initial_state_sha256"] = initial_digest
        metadata["initial_update_count"] = int(state.update_count)
        metadata["initial_environment_steps"] = int(state.environment_steps)
        before = time.monotonic()
        warm_state, warm_metrics = trainer.update(state)
        jax.block_until_ready((warm_state, warm_metrics))
        warmup_seconds = time.monotonic() - before
        warmup_audit = audit(warm_state, warm_metrics)
        del warm_state, warm_metrics
        if tree_digest(state) != initial_digest:
            raise AssertionError("Warmup mutated the restored checkpoint state")
        write_json(args.run_dir / "metadata.json", metadata)
        rows = []
        for index in range(args.updates):
            before = time.monotonic()
            state, metrics = trainer.update(state)
            jax.block_until_ready((state, metrics))
            seconds = time.monotonic() - before
            row = {"measured_update": index + 1, "update_seconds": seconds, **audit(state, metrics)}
            if index == 0 and any(row[key] != warmup_audit[key] for key in
                                  ("state_sha256", "parameters_sha256", "metrics_sha256")):
                raise AssertionError("Warmup and first measured update are not bitwise deterministic")
            rows.append(row)
            write_json(args.run_dir / "progress.json", row)
            with (args.run_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)
        if source_hashes() != sources:
            raise RuntimeError("Source files changed during the benchmark")
        if file_sha(args.checkpoint) != checkpoint_sha or file_sha(checkpoint_metadata_path) != metadata["checkpoint_metadata_sha256"]:
            raise RuntimeError("Input checkpoint changed during the benchmark")
        durations = [row["update_seconds"] for row in rows]
        result = {
            "status": "complete", **metadata, "warmup_seconds": warmup_seconds,
            "warmup_audit": warmup_audit, "updates": rows,
            "mean_update_seconds": statistics.mean(durations),
            "median_update_seconds": statistics.median(durations),
            "total_measured_update_seconds": sum(durations),
            "all_arrays_on_gpu": True, "all_finite": True,
            "checkpoint_unchanged": True, "source_unchanged": True,
            "benchmark_states_promoted_to_training": False,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json(args.run_dir / "result.json", result)
        write_json(args.run_dir / "status.json", {"status": "complete", "action": "benchmark"})
        print(json.dumps({"status": "complete", "mean_update_seconds": result["mean_update_seconds"],
                          "median_update_seconds": result["median_update_seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768, 1024), default=768)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir, args.checkpoint = args.run_dir.resolve(), args.checkpoint.resolve()
    if ROOT / "outputs" not in args.run_dir.parents or ROOT / "outputs" not in args.checkpoint.parents:
        raise ValueError("Benchmark outputs and input checkpoint must remain in project outputs/")
    if not args.checkpoint.is_file() or not Path(str(args.checkpoint) + ".json").is_file():
        raise ValueError("An existing checkpoint and its metadata are required")
    if not 1 <= args.updates <= 100:
        raise ValueError("Use 1..100 updates for bounded speed checks")
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/hsp-env.sh before launching this benchmark")
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Choose a fresh benchmark output directory")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--checkpoint", str(args.checkpoint),
                   "--updates", str(args.updates), "--expected-peak-mib", str(args.expected_peak_mib),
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
    write_json(args.run_dir / "status.json", {"status": "running", "action": "benchmark"})
    try:
        benchmark(args)
    except BaseException as exc:
        write_json(args.run_dir / "status.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
