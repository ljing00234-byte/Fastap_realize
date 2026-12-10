"""Bounded, monitored ego execution benchmark. No state is promoted to training.

Examples (root must first arrange GPU 2 resource admission):
  python scripts/benchmark_hsp_ego_speed.py outputs/ego_speed/baseline \
    --checkpoint PATH.msgpack --protocol PATH/protocol.json --mode full
  python scripts/benchmark_hsp_ego_speed.py outputs/ego_speed/cached \
    --checkpoint PATH.msgpack --protocol PATH/protocol.json --mode full \
    --variant cached_partner_gather --reference outputs/ego_speed/baseline

Full mode times the unchanged update output boundary. An additional untimed
rollout audit materializes actual joint actions, observations and RNG at each
incoming state. That separate compilation does not establish bitwise identity
of inaccessible production intermediates; its complete traces are compared
across variants. Phase timings are localization aids, not an additive breakdown.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_hsp_ego_resume import read, sha256, verify, write
from scripts.hsp_ego_speed_variants import VARIANTS, trainer_class

EXACT_TRACE_FIELDS = ("observations", "critic_observations", "actions", "dones", "masks",
                      "partner_indices", "ego_placements", "base_rewards", "dense_components",
                      "rewards", "features", "completed_task_returns", "completed_training_returns")


def snapshot(tree):
    """One device transfer, with stable leaf paths and compact per-leaf hashes."""
    import jax
    import numpy as np
    from hsp_gpu.checkpoints import tree_digest
    leaves = jax.tree.leaves(tree)
    arrays = [leaf for leaf in leaves if isinstance(leaf, jax.Array)]
    if not arrays or any(any(device.platform != "gpu" for device in array.devices()) for array in arrays):
        raise AssertionError("Every numerical array must reside on GPU")
    host = jax.device_get(tree)
    flattened, _ = jax.tree_util.tree_flatten_with_path(host)
    values, manifest = {}, []
    for index, (path, value) in enumerate(flattened):
        value = np.asarray(value)
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite array at {jax.tree_util.keystr(path)}")
        key = f"leaf_{index:04d}"
        values[key] = value
        manifest.append(dict(key=key, path=jax.tree_util.keystr(path), shape=list(value.shape),
                             dtype=str(value.dtype), sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    return host, values, dict(digest=tree_digest(host), leaves=manifest, all_arrays_on_gpu=True, all_finite=True)


def compare_snapshot(values, manifest, reference_file, reference_manifest):
    import numpy as np
    if [(v["path"], v["shape"], v["dtype"]) for v in manifest] != [
            (v["path"], v["shape"], v["dtype"]) for v in reference_manifest]:
        return dict(structure_equal=False, exact=False, within_tolerance=False)
    differences = []
    with np.load(reference_file, allow_pickle=False) as reference:
        for item, other in zip(manifest, reference_manifest, strict=True):
            if item["sha256"] == other["sha256"]:
                continue
            a, b = values[item["key"]], reference[other["key"]]
            close = np.isclose(a, b, rtol=1e-6, atol=1e-6) if a.dtype.kind in "fc" else a == b
            delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
            differences.append(dict(path=item["path"], max_abs=float(delta.max(initial=0)),
                                    outside_tolerance=int((~close).sum()), within_tolerance=bool(close.all())))
    return dict(structure_equal=True, exact=not differences,
                within_tolerance=all(item["within_tolerance"] for item in differences), differences=differences)


def state_without_pool(state):
    return {name: getattr(state, name) for name in state.__dataclass_fields__ if name != "partner_actor_params"}


def worker(args, protocol, effective):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    with jax.default_device(jax.devices("gpu")[0]):
        import jax.numpy as jnp
        import jaxlib
        import numpy as np
        from flax import serialization
        from hsp_gpu.agents import AgentConfig
        from hsp_gpu.checkpoints import load_agent, tree_digest
        from hsp_gpu.ego_agents import RecurrentHSPAgent
        from hsp_gpu.ego_checkpoints import load_checkpoint
        from hsp_gpu.environment import HSPEnvironment
        from hsp_gpu.training import PPOConfig

        config = protocol["configuration"]
        env = HSPEnvironment(horizon=config["horizon"])
        ego = RecurrentHSPAgent(AgentConfig(**config["agent"]), env.obs_shape, env.action_dim,
                                critic_extra_channels=config["critic_extra_channels"])
        if args.variant in ("gru-unroll2", "gru-input-batch"):
            from scripts.hsp_ego_sequence_variants import sequence_agent
            ego = sequence_agent(ego, args.variant)
        partner, partner_template, _ = load_agent(protocol["partners"][0]["path"])
        actors = [serialization.from_bytes(partner_template, Path(item["path"]).read_bytes())["actor"]
                  for item in protocol["partners"]]
        pool = jax.tree.map(lambda *items: jnp.stack(items), *actors)
        del actors, partner_template
        trainer = trainer_class(args.variant)(ego, partner, env, PPOConfig(**config["ppo"]), pool,
                      shaping_horizon=config["shaping_horizon"],
                      recurrent_chunk_length=config["recurrent_chunk_length"])
        template = trainer.initialize(jax.random.PRNGKey(config["seed"]))
        initial = load_checkpoint(args.checkpoint, template, effective)
        del template
        jax.block_until_ready(initial)
        initial_pool_hash = tree_digest(initial.partner_actor_params)
        reference = read(args.reference / "result.json") if args.reference else None
        report = dict(status="running", variant=args.variant, mode=args.mode, repeats=args.repeats,
                      checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                      protocol_sha256=sha256(args.protocol), configuration=config, gpu=gpu,
                      expected_peak_mib=args.expected_peak_mib, allocator_overhead_mib=args.allocator_overhead_mib,
                      jax_version=jax.__version__, jaxlib_version=jaxlib.__version__,
                      xla_flags=os.environ.get("XLA_FLAGS", ""),
                      benchmark_source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (
                          Path(__file__), ROOT / "scripts/hsp_ego_speed_variants.py",
                          ROOT / "scripts/hsp_ego_sequence_variants.py",
                          ROOT / "scripts/hsp_ego_deferred_critic.py",
                          ROOT / "scripts/diagnose_hsp_ego_resume.py")},
                      production_source_sha256=protocol["source_sha256"],
                      input_sha256=protocol["input_sha256"], initial_state_digest=tree_digest(initial),
                      initial_partner_pool_digest=initial_pool_hash,
                      initial_environment_steps=int(initial.environment_steps),
                      initial_update_count=int(initial.update_count),
                      phase_times_are_additive=False, fixed_input_repeated=args.mode != "full",
                      tolerance=dict(rtol=1e-6, atol=1e-6, non_float="exact", rollout_trace="exact"),
                      timing_scope="Jitted function plus synchronization; excludes all trace audits, transfers, hashing and IO",
                      trace_limitation="Untimed separate rollout executable; full update fusion may differ. Includes both agents' sampled actions, physical observations and RNG.",
                      profile_states_promoted_to_training=False, rows=[])
        if reference:
            for key in ("checkpoint_sha256", "protocol_sha256", "mode", "repeats", "initial_state_digest"):
                if reference[key] != report[key]:
                    raise ValueError(f"Incompatible reference {key}")
            if reference["status"] != "complete":
                raise ValueError("Reference run is incomplete")
        write(args.run_dir / "metadata.json", report)
        preparation = 0.
        if args.mode == "full":
            function, inputs = trainer.update, (initial,)
        elif args.mode == "rollout":
            function, inputs = jax.jit(trainer._collect_rollout), (initial,)
        else:
            before = time.monotonic()
            collect = jax.jit(trainer._collect_rollout)
            following, trajectory, advantages, targets = collect(initial)
            _, optimize_key = jax.random.split(following.rng)
            batch = trainer._optimization_batch(trajectory, advantages, targets)
            jax.block_until_ready((batch, optimize_key))
            preparation = time.monotonic() - before
            del collect, trajectory, advantages, targets
            jax.clear_caches()
            gc.collect()
            function = jax.jit(trainer._optimize_policy)
            inputs = (following.train_state, batch, optimize_key)

        before = time.monotonic()
        warmup = function(*inputs)
        jax.block_until_ready(warmup)
        report["warmup_seconds"] = time.monotonic() - before
        snapshot(warmup)
        del warmup
        report["untimed_ppo_input_preparation_seconds"] = preparation
        audit_rollout = jax.jit(trainer._collect_rollout_audit) if args.mode in ("full", "rollout") else None
        if audit_rollout:
            before = time.monotonic()
            audit_warmup = audit_rollout(initial)
            jax.block_until_ready(audit_warmup)
            snapshot(audit_warmup)
            report["trace_audit_warmup_seconds"] = time.monotonic() - before
            del audit_warmup
        # Warmup does not advance the benchmark starting state.
        state = initial
        for index in range(args.repeats):
            if args.mode == "full":
                inputs = (state,)
            before = time.monotonic()
            output = function(*inputs)
            jax.block_until_ready(output)
            seconds = time.monotonic() - before
            row = dict(index=index + 1, compute_seconds=seconds)
            audit_start = time.monotonic()
            if args.mode == "full":
                following, metrics = output
                payload = dict(state=state_without_pool(following), metrics=metrics)
                row["full_state_digest"] = tree_digest(following)
            elif args.mode == "rollout":
                following, trajectory, advantages, targets = output
                metrics = {}
                payload = dict(state=state_without_pool(following), trajectory=trajectory,
                               advantages=advantages, targets=targets)
                row["full_state_digest"] = tree_digest(following)
            else:
                policy, metrics = output
                following = initial
                payload = dict(policy=policy, metrics=metrics)
            host, values, checked = snapshot(payload)
            row.update(checked)
            row["metrics"] = {key: np.asarray(value).tolist() for key, value in jax.device_get(metrics).items()}
            if tree_digest(following.partner_actor_params) != initial_pool_hash:
                raise AssertionError("Frozen partner pool changed")
            row["frozen_partner_pool_unchanged"] = True
            row["trace_exact_hashes"] = {}
            if audit_rollout:
                trace_result = audit_rollout(inputs[0])
                jax.block_until_ready(trace_result)
                trace_following, trace, _, _, extra = trace_result
                trace_fields = {name: getattr(trace, name) for name in EXACT_TRACE_FIELDS}
                trace_fields.update(extra)
                trace_fields["following_rng"] = trace_following.rng
                trace_host, _, trace_checked = snapshot(trace_fields)
                row["trace_exact_hashes"] = {key: tree_digest(value) for key, value in trace_host.items()}
                row["trace_all_arrays_on_gpu"] = trace_checked["all_arrays_on_gpu"]
                del trace_result, trace_host, trace_fields, trace, extra, trace_following
            row["audit_and_transfer_seconds"] = time.monotonic() - audit_start
            filename = f"comparison_{index + 1:03d}.npz"
            row["comparison_file"] = filename
            if reference:
                baseline = reference["rows"][index]
                row["comparison"] = compare_snapshot(values, row["leaves"],
                    args.reference / baseline["comparison_file"], baseline["leaves"])
                row["comparison"]["trace_exact"] = row["trace_exact_hashes"] == baseline["trace_exact_hashes"]
                row["comparison"]["full_state_exact"] = row.get("full_state_digest") == baseline.get("full_state_digest")
            before = time.monotonic()
            np.savez_compressed(args.run_dir / filename, **values)
            row["snapshot_io_seconds"] = time.monotonic() - before
            report["rows"].append(row)
            write(args.run_dir / "progress.json", row)
            write(args.run_dir / "result.json", report)
            print(json.dumps({key: row[key] for key in ("index", "compute_seconds", "audit_and_transfer_seconds", "snapshot_io_seconds")}), flush=True)
            if args.mode == "full":
                state = following
            del output, host, values, payload
        verify(args)
        for filename, expected in report["benchmark_source_sha256"].items():
            if sha256(ROOT / filename) != expected:
                raise RuntimeError("Benchmark source changed during the run")
        if tree_digest(initial) != report["initial_state_digest"]:
            raise AssertionError("Restored input checkpoint state changed")
        durations = [row["compute_seconds"] for row in report["rows"]]
        report.update(status="complete", mean_seconds=statistics.mean(durations),
                      median_seconds=statistics.median(durations), all_arrays_on_gpu=True,
                      all_finite=True, frozen_partner_pool_unchanged=True,
                      final_environment_steps=int(state.environment_steps), saved_training_updates=0)
        if reference:
            report["comparison"] = dict(
                exact=all(row["comparison"]["exact"] for row in report["rows"]),
                within_tolerance=all(row["comparison"]["within_tolerance"] for row in report["rows"]),
                trace_exact=all(row["comparison"]["trace_exact"] for row in report["rows"]),
                median_speedup=reference["median_seconds"] / report["median_seconds"])
        write(args.run_dir / "result.json", report)
        write(args.run_dir / "status.json", dict(status="complete", variant=args.variant, mode=args.mode))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--mode", choices=("full", "rollout", "ppo"), default="full")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768,), default=768)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.repeats = args.repeats if args.repeats is not None else (20 if args.mode == "full" else 10)
    if not 1 <= args.repeats <= 40 or not 768 <= args.expected_peak_mib <= 1536:
        parser.error("Use 1..40 repeats and a peak of 768..1536 MiB")
    for name in ("run_dir", "checkpoint", "protocol", "reference"):
        path = getattr(args, name)
        if path is not None:
            path = path.resolve()
            path.relative_to(ROOT)
            setattr(args, name, path)
    args.run_dir.relative_to(ROOT / "outputs")
    if args.run_dir == ROOT / "outputs" or args.run_dir in args.checkpoint.parents or args.run_dir in args.protocol.parents:
        parser.error("Use a new dedicated benchmark directory")
    protocol, effective = verify(args)
    if args.worker:
        try:
            worker(args, protocol, effective)
        except Exception as exc:
            write(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Benchmark output directory must be fresh")
    from scripts.gpu2_monitor import run_monitored
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    command = [str(Path(__file__).resolve()), str(args.run_dir), "--checkpoint", str(args.checkpoint),
               "--protocol", str(args.protocol), "--variant", args.variant, "--mode", args.mode,
               "--repeats", str(args.repeats), "--expected-peak-mib", str(args.expected_peak_mib),
               "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
    if args.reference:
        command.extend(("--reference", str(args.reference)))
    run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                  python=ROOT / "envs/hsp-gpu/bin/python")


if __name__ == "__main__":
    main()
