"""Measure the pinned official BRDiv executable after compilation and warm-up.

Call ``main(argv)`` only after the project's GPU 2 monitor has admitted this
process and initialized JAX. Each measured invocation starts a fresh short
training replica; this does not resume, modify, or evaluate the live full run.
The executable still includes initial and checkpoint evaluations, so its
throughput approximates steady-state training rather than isolating updates.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import resource
import statistics
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from jaxaht_integration.pipeline import PROJECT_ROOT, build_config, check_upstream


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _check_monitored_environment():
    expected = os.environ.get("FASTAP_MONITORED_GPU_UUID")
    if not expected or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError("Run this benchmark through the project's GPU 2 monitor")
    for name in ("FASTAP_EXPECTED_PEAK_MIB", "FASTAP_MONITORED_PROJECT_BUDGET_MIB"):
        if int(os.environ.get(name, "0")) <= 0:
            raise RuntimeError(f"Missing monitored resource limit: {name}")


def _parameter_checks(out):
    """Validate and hash model weights outside the timed region."""
    import jax
    import numpy as np

    result = {}
    for name in ("final_params_conf", "final_params_br"):
        leaves, structure = jax.tree.flatten(out[name])
        digest = hashlib.sha256(str(structure).encode("utf-8"))
        for leaf in leaves:
            if {device.platform for device in leaf.devices()} != {"gpu"}:
                raise RuntimeError(f"Final model parameters are not on the GPU: {name}")
            value = np.asarray(jax.device_get(leaf))
            if not np.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite official BRDiv parameters: {name}")
            metadata = json.dumps({"shape": list(value.shape), "dtype": value.dtype.str}, sort_keys=True)
            digest.update(metadata.encode("utf-8") + b"\0")
            digest.update(np.ascontiguousarray(value).tobytes(order="C"))
        result[name] = {"sha256": digest.hexdigest(), "leaves": len(leaves),
                        "finite": True, "device_platform": "gpu"}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args(argv)
    if args.updates < 32:
        parser.error("Use at least 32 updates to reduce initialization/evaluation timing noise")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    run_dir = args.run_dir.resolve()
    if not run_dir.is_relative_to(PROJECT_ROOT / "outputs") or run_dir == PROJECT_ROOT / "outputs":
        parser.error("Benchmark outputs must stay in a subdirectory of project outputs/")
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "benchmark.json"
    if report_path.exists():
        parser.error("Benchmark result already exists; select a new run directory")
    _check_monitored_environment()
    check_upstream()

    import jax
    from agents.mlp_actor_critic_agent import ActorWithConditionalCriticPolicy
    from envs.log_wrapper import LogWrapper
    from teammate_generation.BRDiv import train_brdiv_partners

    from envs import make_env

    if jax.default_backend() != "gpu" or len(jax.devices("gpu")) != 1:
        raise RuntimeError("Expected the admitted physical GPU 2 as the only default GPU")
    plan = build_config("brdiv", seed=args.seed, population_size=8,
                        updates=args.updates, num_envs=args.num_envs)
    algorithm = copy.deepcopy(plan["config"]["algorithm"])
    env = LogWrapper(make_env(algorithm["ENV_NAME"], copy.deepcopy(algorithm["ENV_KWARGS"])))
    policy = ActorWithConditionalCriticPolicy(
        action_dim=env.action_space(env.agents[0]).n,
        obs_dim=env.observation_space(env.agents[0]).shape[0],
        pop_size=algorithm["PARTNER_POP_SIZE"],
    )
    train = jax.jit(jax.vmap(partial(train_brdiv_partners, env=env, config=algorithm,
                                    conf_policy=policy, br_policy=policy)))

    def rngs_for(replica):
        key = jax.random.fold_in(jax.random.PRNGKey(args.seed), replica)
        return jax.random.split(key, algorithm["NUM_SEEDS"])

    report = {
        "status": "running", "purpose": "throughput_benchmark_not_scientific_training",
        "label": args.label, "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_commit": plan["upstream_commit"],
        "entrypoint": plan["entrypoint"], "seed": args.seed, "population_size": 8,
        "config": copy.deepcopy(algorithm),
        "official_algorithm_defaults": plan["official_defaults"]["algorithm"],
        "config_overrides": plan["overrides"], "budget_per_replica": plan["budget"],
        "warmup_replicas": 1, "timed_repetitions": args.repetitions,
        "rng_protocol": "fold_in(PRNGKey(seed), replica); warm-up=0, timed replicas=1..N",
        "backend": jax.default_backend(), "devices": [str(device) for device in jax.devices()],
        "physical_gpu": 2, "gpu_uuid": os.environ["FASTAP_MONITORED_GPU_UUID"],
        "expected_peak_mib": int(os.environ["FASTAP_EXPECTED_PEAK_MIB"]),
        "allocator_overhead_mib": int(os.environ.get("FASTAP_ALLOCATOR_OVERHEAD_MIB", "1024")),
        "allocator_fraction": float(os.environ["XLA_CLIENT_MEM_FRACTION"]),
        "project_shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "measured_replicas": [], "convergence_verified": False,
        "timing_scope": (
            "Each fresh-training replica includes initial evaluation and two checkpoint evaluations "
            "(one episode per ordered pair). Compilation, warm-up, parameter validation/hashing and "
            "JSON writing are excluded from timed repetitions. This approximates steady-state "
            "throughput; it is not pure optimizer timing or a calibrated full-run ETA."
        ),
        "comparison_note": (
            "Shared GPU contention can vary across runs. Changing NUM_ENVS changes the PPO batch "
            "and number of updates per fixed interaction budget; such results are resource-tuning "
            "experiments, not proof of numerically equivalent training."
        ),
        "memory_peak_source": "Use the enclosing GPU monitor's measured peak; RSS below is host memory.",
    }
    _write_json(report_path, report)
    try:
        rngs = rngs_for(0)
        jax.block_until_ready(rngs)
        started = time.perf_counter()
        lowered = train.lower(rngs)
        report["trace_lower_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        compiled = lowered.compile()
        report["compile_seconds"] = time.perf_counter() - started
        memory = compiled.memory_analysis()
        if memory is not None:
            report["compiled_memory_bytes"] = {
                key: int(getattr(memory, key)) for key in (
                    "argument_size_in_bytes", "output_size_in_bytes",
                    "alias_size_in_bytes", "temp_size_in_bytes") if hasattr(memory, key)
            }
        report["algorithm_after_tracing"] = copy.deepcopy(algorithm)
        _write_json(report_path, report)
        print(json.dumps({"event": "benchmark_compiled", "label": args.label,
                          "trace_lower_seconds": report["trace_lower_seconds"],
                          "compile_seconds": report["compile_seconds"]}), flush=True)

        started = time.perf_counter()
        out = compiled(rngs)
        jax.block_until_ready(out)
        report["warmup_seconds"] = time.perf_counter() - started
        report["warmup_parameter_checks"] = _parameter_checks(out)
        del out
        _write_json(report_path, report)
        print(json.dumps({"event": "benchmark_warmup_complete", "label": args.label,
                          "seconds": report["warmup_seconds"]}), flush=True)

        counted_steps = plan["budget"]["executed_timesteps_official_counter"]
        for replica in range(1, args.repetitions + 1):
            rngs = rngs_for(replica)
            jax.block_until_ready(rngs)
            started = time.perf_counter()
            out = compiled(rngs)
            jax.block_until_ready(out)
            seconds = time.perf_counter() - started
            measured = {"replica": replica, "rng_fold_in": replica, "seconds": seconds,
                        "seconds_per_update": seconds / args.updates,
                        "official_counter_steps_per_second": counted_steps / seconds,
                        "parameter_checks": _parameter_checks(out)}
            del out
            report["measured_replicas"].append(measured)
            _write_json(report_path, report)
            print(json.dumps({"event": "benchmark_replica_complete", "label": args.label,
                              **measured}), flush=True)

        median_seconds = statistics.median(item["seconds"] for item in report["measured_replicas"])
        report.update(
            status="complete", finished_at_utc=datetime.now(timezone.utc).isoformat(),
            median_replica_seconds=median_seconds,
            median_seconds_per_update=median_seconds / args.updates,
            median_official_counter_steps_per_second=counted_steps / median_seconds,
            host_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            total_executed_updates_including_warmup=args.updates * (1 + args.repetitions),
            total_executed_counter_steps_including_warmup=counted_steps * (1 + args.repetitions),
        )
        _write_json(report_path, report)
        return report
    except BaseException as exc:
        report.update(status="failed", exception=type(exc).__name__, message=str(exc))
        _write_json(report_path, report)
        raise


if __name__ == "__main__":
    main()
