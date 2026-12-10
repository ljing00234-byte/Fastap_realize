"""Read-only, monitored GPU diagnostics for a saved recurrent ego checkpoint.

No update is saved as a training checkpoint. The original live pre-save state
is unavailable: repeated loaded-state runs diagnose numerical determinism, not
bitwise equivalence to that unavailable live state. Template attributes expose
weak_type/sharding/layout changes that payload-only digests cannot detect.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify(args):
    protocol = read(args.protocol)
    for category in ("source_sha256", "input_sha256"):
        for name, expected in protocol[category].items():
            Path(name).resolve().relative_to(ROOT)
            if sha256(name) != expected:
                raise ValueError(f"Changed protocol file: {name}")
    metadata = read(str(args.checkpoint) + ".json")
    if sha256(args.checkpoint) != metadata["payload_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    effective = dict(configuration=protocol["configuration"], partner_seeds=protocol["partner_seeds"],
                     input_sha256=protocol["input_sha256"], source_sha256=protocol["source_sha256"])
    if effective != metadata["configuration"]:
        raise ValueError("Checkpoint configuration differs from protocol")
    return protocol, effective


def compare(left, right):
    import jax
    import numpy as np
    lhs, lhs_tree = jax.tree_util.tree_flatten_with_path(left)
    rhs, rhs_tree = jax.tree.flatten(right)
    if lhs_tree != rhs_tree:
        return dict(structure_equal=False, exact=False, within_tolerance=False)
    differences = []
    for (path, a), b in zip(lhs, rhs, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        shape_dtype = a.shape == b.shape and a.dtype == b.dtype
        if shape_dtype and np.array_equal(a, b):
            continue
        item = dict(path=jax.tree_util.keystr(path), shape_left=list(a.shape), shape_right=list(b.shape),
                    dtype_left=str(a.dtype), dtype_right=str(b.dtype), within_tolerance=False)
        if shape_dtype:
            delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
            denominator = np.maximum(np.maximum(np.abs(a.astype(float)), np.abs(b.astype(float))), 1e-30)
            close = np.isclose(a, b, rtol=1e-6, atol=1e-6) if a.dtype.kind in "fc" else a == b
            item.update(max_abs=float(delta.max(initial=0)),
                        max_relative=float((delta / denominator).max(initial=0)),
                        outside_tolerance=int((~close).sum()), within_tolerance=bool(close.all()))
        differences.append(item)
    return dict(structure_equal=True, leaf_count=len(lhs), exact=not differences,
                within_tolerance=all(item["within_tolerance"] for item in differences),
                differences=differences)


def attribute_differences(left, right):
    import jax
    lhs, lhs_tree = jax.tree_util.tree_flatten_with_path(left)
    rhs, rhs_tree = jax.tree.flatten(right)
    if lhs_tree != rhs_tree:
        raise ValueError("Template and loaded state structures differ")

    def attributes(value):
        return dict(shape=list(value.shape), dtype=str(value.dtype), weak_type=bool(value.weak_type),
                    sharding=str(value.sharding), layout=str(getattr(value, "layout", None)))

    return [dict(path=jax.tree_util.keystr(path), template=attributes(a), loaded=attributes(b))
            for (path, a), b in zip(lhs, rhs, strict=True) if attributes(a) != attributes(b)]


def worker(args, protocol, effective):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    with jax.default_device(jax.devices("gpu")[0]):
        import jax.numpy as jnp
        from flax import serialization
        from hsp_gpu.agents import AgentConfig
        from hsp_gpu.checkpoints import load_agent, tree_digest
        from hsp_gpu.ego_agents import RecurrentHSPAgent
        from hsp_gpu.ego_checkpoints import load_checkpoint
        from hsp_gpu.ego_training import FrozenPoolEgoTrainer
        from hsp_gpu.environment import HSPEnvironment
        from hsp_gpu.training import PPOConfig

        config = protocol["configuration"]
        env = HSPEnvironment(horizon=config["horizon"])
        ego = RecurrentHSPAgent(AgentConfig(**config["agent"]), env.obs_shape, env.action_dim,
                                critic_extra_channels=config["critic_extra_channels"])
        partner, partner_template, _ = load_agent(protocol["partners"][0]["path"])
        actors = [serialization.from_bytes(partner_template, Path(item["path"]).read_bytes())["actor"]
                  for item in protocol["partners"]]
        pool = jax.tree.map(lambda *items: jnp.stack(items), *actors)
        del actors, partner_template
        trainer = FrozenPoolEgoTrainer(ego, partner, env, PPOConfig(**config["ppo"]), pool,
                                       shaping_horizon=config["shaping_horizon"],
                                       recurrent_chunk_length=config["recurrent_chunk_length"])
        template = trainer.initialize(jax.random.PRNGKey(config["seed"]))
        loaded1 = load_checkpoint(args.checkpoint, template, effective)
        loaded2 = load_checkpoint(args.checkpoint, template, effective)
        report = dict(status="running", original_live_state_available=False,
                      limitation="Template has initial-state attributes; the original pre-save live state cannot be reconstructed exactly from payload bytes alone.",
                      checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                      protocol_sha256=sha256(args.protocol), diagnostic_source_sha256=sha256(__file__), gpu=gpu,
                      template_vs_loaded_attribute_differences=attribute_differences(template, loaded1),
                      independently_loaded_payloads_exact=tree_digest(loaded1) == tree_digest(loaded2),
                      tolerance=dict(rtol=1e-6, atol=1e-6, non_float_leaves="exact"),
                      update_runs=[], update_comparisons={})
        del template
        write(args.run_dir / "diagnostic.json", report)

        def one_update(label, state):
            start = time.monotonic()
            before = trainer._compiled_update._cache_size()
            following, metrics = trainer.update(state)
            jax.block_until_ready((following, metrics))
            report["update_runs"].append(dict(label=label, seconds=time.monotonic()-start,
                compiled_cache_before=before, compiled_cache_after=trainer._compiled_update._cache_size()))
            return jax.device_get((following, metrics))

        baseline = one_update("A_loaded1", loaded1)
        repeat = one_update("B_same_loaded1", loaded1)
        report["update_comparisons"]["A_vs_B_same_input"] = compare(baseline, repeat)
        del repeat
        independent = one_update("C_independent_loaded2", loaded2)
        report["update_comparisons"]["A_vs_C_independent_load"] = compare(baseline, independent)
        del baseline, independent
        write(args.run_dir / "diagnostic.json", report)

        # Record full action/reward/assignment traces, because a matching final
        # environment state alone does not prove matching intervening actions.
        jax.clear_caches()
        rollout = jax.jit(trainer._collect_rollout)
        first = jax.device_get(rollout(loaded1))
        second = jax.device_get(rollout(loaded2))
        trace_a, trace_b = first[1], second[1]
        exact_fields = ("actions", "dones", "partner_indices", "ego_placements", "masks",
                        "base_rewards", "features", "dense_components", "rewards",
                        "completed_task_returns", "completed_training_returns")
        report["rollout_exact_fields"] = {
            name: compare(getattr(trace_a, name), getattr(trace_b, name))["exact"] for name in exact_fields}
        report["rollout_full_comparison"] = compare(first, second)
        report["diagnostic_environment_steps"] = 5 * config["ppo"]["num_envs"] * config["ppo"]["rollout_length"]
        report["saved_training_updates"] = 0
        report["status"] = "complete"
        write(args.run_dir / "diagnostic.json", report)
        print(json.dumps({key: report[key] for key in ("status", "template_vs_loaded_attribute_differences",
              "update_comparisons", "rollout_exact_fields", "diagnostic_environment_steps")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, default=768)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("run_dir", "checkpoint", "protocol"):
        setattr(args, name, getattr(args, name).resolve())
        getattr(args, name).relative_to(ROOT)
    args.run_dir.relative_to(ROOT / "outputs")
    if args.run_dir == ROOT / "outputs":
        parser.error("Use a dedicated output directory")
    protocol, effective = verify(args)
    if args.worker:
        worker(args, protocol, effective)
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Diagnostic output directory must be fresh")
    from scripts.gpu2_monitor import run_monitored
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    command = [str(Path(__file__).resolve()), str(args.run_dir), "--checkpoint", str(args.checkpoint),
               "--protocol", str(args.protocol), "--expected-peak-mib", str(args.expected_peak_mib),
               "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
    run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                  python=ROOT / "envs/hsp-gpu/bin/python")


if __name__ == "__main__":
    main()
