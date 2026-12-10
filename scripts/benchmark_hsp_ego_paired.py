"""Monitored same-worker, same-input ego update comparisons.

Each round executes baseline(state), baseline(state) again, then candidate(state).
Only the first baseline result supplies the next round's state. This is NOT a
candidate's continuous 20-update training run. Repeated baseline results measure
an observed numerical floor, not a statistical bound on acceptable changes.
No benchmark state is promoted to a training checkpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_hsp_ego_speed import EXACT_TRACE_FIELDS, snapshot, state_without_pool
from scripts.diagnose_hsp_ego_resume import compare, sha256, verify, write
from scripts.hsp_ego_speed_variants import VARIANTS, trainer_class

# Keep JAX imports deferred until initialize_gpu has installed the allocator
# limit and verified the monitor's physical GPU 2 UUID binding.
SEQUENCE_VARIANTS = ("gru-unroll2", "gru-input-batch")
PAIRED_VARIANTS = tuple(dict.fromkeys((*VARIANTS, *SEQUENCE_VARIANTS)))
EXACT_STATE_FIELDS = (
    "env_state", "observations", "role_flip", "partner_indices", "rnn_masks", "rng",
    "update_count", "environment_steps", "episode_task_returns", "episode_training_returns",
    "partner_episode_counts", "partner_task_return_sums", "partner_success_counts",
)


def configure_paths():
    cache, temporary = ROOT / ".cache/hsp", ROOT / ".tmp/hsp"
    paths = {
        "TMPDIR": temporary, "TMP": temporary, "TEMP": temporary,
        "XDG_CACHE_HOME": cache, "XDG_CONFIG_HOME": cache / "config",
        "XDG_DATA_HOME": cache / "data", "XDG_STATE_HOME": cache / "state",
        "PYTHONPYCACHEPREFIX": cache / "pycache", "CUDA_CACHE_PATH": cache / "cuda",
        "JAX_COMPILATION_CACHE_DIR": cache / "jax", "TRITON_CACHE_DIR": cache / "triton",
        "MPLCONFIGDIR": cache / "matplotlib", "TORCH_HOME": cache / "torch",
    }
    for name, path in paths.items():
        path.resolve().relative_to(ROOT)
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    sys.pycache_prefix = str(cache / "pycache")
    return dict(project=str(ROOT), free_bytes=shutil.disk_usage(ROOT).free,
                cache=str(cache), temporary=str(temporary))


def _groups(payload):
    state, policy = payload["state"], payload["state"]["train_state"]
    return dict(actor_parameters=policy.actor_params, critic_parameters=policy.critic_params,
                actor_optimizer=policy.actor_opt_state, critic_optimizer=policy.critic_opt_state,
                value_norm=policy.value_norm, actor_hidden=state["actor_hidden"],
                critic_hidden=state["critic_hidden"], metrics=payload["metrics"])


def compare_payload(reference, other):
    from hsp_gpu.checkpoints import tree_digest
    reference_groups, other_groups = _groups(reference), _groups(other)
    groups = {name: compare(reference_groups[name], other_groups[name]) for name in reference_groups}
    exact_state = {name: tree_digest(reference["state"][name]) == tree_digest(other["state"][name])
                   for name in EXACT_STATE_FIELDS}
    return dict(all_leaves=compare(reference, other), groups=groups,
                exact_environment_rng_assignments=exact_state,
                all_environment_rng_assignments_exact=all(exact_state.values()))


def observed_floor(repeated, candidate):
    """Report magnitudes without treating one repeated run as an error budget."""
    def maximum(item):
        return max((leaf.get("max_abs", 0.) for leaf in item.get("differences", ())), default=0.)
    rows = {}
    for name, repeat_group in repeated["groups"].items():
        baseline_delta = maximum(repeat_group)
        candidate_delta = maximum(candidate["groups"][name])
        rows[name] = dict(baseline_repeat_max_abs=baseline_delta, candidate_max_abs=candidate_delta,
                          candidate_exceeds_observed_repeat_max=candidate_delta > baseline_delta,
                          ratio_to_observed_repeat_max=candidate_delta / baseline_delta if baseline_delta else None)
    return rows


def worker(args, protocol, effective, storage):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    with jax.default_device(jax.devices("gpu")[0]):
        import jax.numpy as jnp
        import jaxlib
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
        partner, partner_template, _ = load_agent(protocol["partners"][0]["path"])
        actors = [serialization.from_bytes(partner_template, Path(item["path"]).read_bytes())["actor"]
                  for item in protocol["partners"]]
        pool = jax.tree.map(lambda *items: jnp.stack(items), *actors)
        del actors, partner_template
        candidate_ego, rollout_variant = ego, args.variant
        if args.variant in SEQUENCE_VARIANTS:
            from scripts.hsp_ego_sequence_variants import sequence_agent
            candidate_ego, rollout_variant = sequence_agent(ego, args.variant), "baseline"
        options = dict(shaping_horizon=config["shaping_horizon"],
                       recurrent_chunk_length=config["recurrent_chunk_length"])
        baseline = trainer_class("baseline")(ego, partner, env, PPOConfig(**config["ppo"]), pool, **options)
        candidate = trainer_class(rollout_variant)(
            candidate_ego, partner, env, PPOConfig(**config["ppo"]), pool, **options)
        template = baseline.initialize(jax.random.PRNGKey(config["seed"]))
        initial = load_checkpoint(args.checkpoint, template, effective)
        del template
        jax.block_until_ready(initial)
        pool_digest = tree_digest(initial.partner_actor_params)
        sources = (Path(__file__).resolve(), ROOT / "scripts/benchmark_hsp_ego_speed.py",
                   ROOT / "scripts/hsp_ego_speed_variants.py", ROOT / "scripts/diagnose_hsp_ego_resume.py")
        if args.variant in SEQUENCE_VARIANTS:
            sources += (ROOT / "scripts/hsp_ego_sequence_variants.py",)
        if args.variant == "deferred-critic":
            sources += (ROOT / "scripts/hsp_ego_deferred_critic.py",)
        report = dict(
            status="running", variant=args.variant, repeats=args.repeats, gpu=gpu, storage=storage,
            design="same_worker_same_input_paired_updates_along_baseline_states",
            candidate_continuous_updates=False, next_round_state_source="first_baseline_output_only",
            order=["baseline", "baseline_repeat_same_input", "candidate_same_input"],
            numerical_floor_limitation="One same-input baseline repeat per round is an observation, not a statistical tolerance bound.",
            trace_limitation="Untimed separate audit executable; full update fusion can differ from the audit. Both agents' actions, physical observations and per-step RNG are included.",
            checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
            protocol_sha256=sha256(args.protocol), configuration=config,
            benchmark_source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in sources},
            production_source_sha256=protocol["source_sha256"], input_sha256=protocol["input_sha256"],
            initial_state_digest=tree_digest(initial), initial_partner_pool_digest=pool_digest,
            initial_environment_steps=int(initial.environment_steps), initial_update_count=int(initial.update_count),
            expected_peak_mib=args.expected_peak_mib, allocator_overhead_mib=args.allocator_overhead_mib,
            jax_version=jax.__version__, jaxlib_version=jaxlib.__version__, xla_flags=os.environ.get("XLA_FLAGS", ""),
            tolerance=dict(rtol=1e-6, atol=1e-6, non_float="exact", rollout_trace="exact"),
            timing_scope="Jitted full update plus synchronization only; excludes audits, host comparisons and IO. Fixed call order can bias timing.",
            profile_states_promoted_to_training=False, saved_training_updates=0, rows=[])
        write(args.run_dir / "metadata.json", report)
        baseline_audit = jax.jit(baseline._collect_rollout_audit)
        candidate_audit = jax.jit(candidate._collect_rollout_audit)

        def timed_update(trainer, state):
            start = time.monotonic()
            output = trainer.update(state)
            jax.block_until_ready(output)
            return output, time.monotonic() - start

        def checked_output(output):
            following, metrics = output
            if tree_digest(following.partner_actor_params) != pool_digest:
                raise AssertionError("Frozen partner pool changed")
            host, _, checked = snapshot(dict(state=state_without_pool(following), metrics=metrics))
            return host, dict(digest=checked["digest"], leaves=checked["leaves"],
                              all_arrays_on_gpu=True, all_finite=True, frozen_partner_pool_unchanged=True)

        def audit(function, state):
            result = function(state)
            jax.block_until_ready(result)
            following, trace, advantages, targets, extra = result
            trace_fields = {name: getattr(trace, name) for name in EXACT_TRACE_FIELDS}
            trace_fields.update(extra)
            trace_fields["following_rng"] = following.rng
            numerical = {name: getattr(trace, name) for name in (
                "actor_hidden", "critic_hidden", "log_probs", "normalized_values", "values")}
            numerical.update(advantages=advantages, targets=targets)
            host, _, checked = snapshot(dict(exact_trace=trace_fields, numerical=numerical))
            return ({key: tree_digest(value) for key, value in host["exact_trace"].items()},
                    host["numerical"], checked["all_arrays_on_gpu"])

        # Compile both full-update and audit executables without advancing input.
        report["warmup_seconds"] = {}
        for name, trainer in (("baseline", baseline), ("candidate", candidate)):
            output, seconds = timed_update(trainer, initial)
            checked_output(output)
            report["warmup_seconds"][name] = seconds
            del output
        for name, function in (("baseline_audit", baseline_audit), ("candidate_audit", candidate_audit)):
            start = time.monotonic()
            audit(function, initial)
            report["warmup_seconds"][name] = time.monotonic() - start
        state = initial
        for index in range(args.repeats):
            incoming_digest = tree_digest(state)
            outputs, seconds = timed_update(baseline, state)
            following = outputs[0]
            baseline_host, baseline_checked = checked_output(outputs)
            del outputs
            repeated, repeat_seconds = timed_update(baseline, state)
            repeat_host, repeat_checked = checked_output(repeated)
            del repeated
            changed, candidate_seconds = timed_update(candidate, state)
            candidate_host, candidate_checked = checked_output(changed)
            del changed
            repeated_comparison = compare_payload(baseline_host, repeat_host)
            candidate_comparison = compare_payload(baseline_host, candidate_host)
            floor = observed_floor(repeated_comparison, candidate_comparison)
            row = dict(index=index + 1, input_state_digest=incoming_digest,
                       input_update_count=int(state.update_count), input_environment_steps=int(state.environment_steps),
                       compute_seconds=dict(baseline=seconds, baseline_repeat=repeat_seconds, candidate=candidate_seconds),
                       baseline_output=baseline_checked, repeated_baseline_output=repeat_checked,
                       candidate_output=candidate_checked, baseline_repeat_comparison=repeated_comparison,
                       candidate_comparison=candidate_comparison, observed_numerical_floor=floor)
            del baseline_host, repeat_host, candidate_host
            hashes, numbers, on_gpu = audit(baseline_audit, state)
            repeat_hashes, repeat_numbers, repeat_on_gpu = audit(baseline_audit, state)
            candidate_hashes, candidate_numbers, candidate_on_gpu = audit(candidate_audit, state)
            row["audit"] = dict(
                baseline_exact_hashes=hashes, repeated_baseline_exact_hashes=repeat_hashes,
                candidate_exact_hashes=candidate_hashes,
                baseline_repeat_exact_fields={key: hashes[key] == repeat_hashes[key] for key in hashes},
                candidate_exact_fields={key: hashes[key] == candidate_hashes[key] for key in hashes},
                baseline_repeat_trace_exact=hashes == repeat_hashes,
                candidate_trace_exact=hashes == candidate_hashes,
                baseline_repeat_numerical=compare(numbers, repeat_numbers),
                candidate_numerical=compare(numbers, candidate_numbers),
                all_arrays_on_gpu=on_gpu and repeat_on_gpu and candidate_on_gpu)
            del numbers, repeat_numbers, candidate_numbers
            if tree_digest(state) != incoming_digest:
                raise AssertionError("A paired call mutated the common input state")
            row["common_input_unchanged"] = True
            report["rows"].append(row)
            write(args.run_dir / "progress.json", row)
            write(args.run_dir / "result.json", report)
            print(json.dumps(dict(index=row["index"], compute_seconds=row["compute_seconds"],
                                  baseline_repeat_close=repeated_comparison["all_leaves"]["within_tolerance"],
                                  candidate_close=candidate_comparison["all_leaves"]["within_tolerance"],
                                  baseline_repeat_trace_exact=row["audit"]["baseline_repeat_trace_exact"],
                                  candidate_trace_exact=row["audit"]["candidate_trace_exact"])), flush=True)
            state = following  # Deliberately never advance using candidate output.

        verify(args)
        for name, expected in report["benchmark_source_sha256"].items():
            if sha256(ROOT / name) != expected:
                raise RuntimeError("Paired benchmark source changed during the run")
        if tree_digest(initial) != report["initial_state_digest"]:
            raise AssertionError("Original checkpoint input changed")
        medians = {name: statistics.median(row["compute_seconds"][name] for row in report["rows"])
                   for name in ("baseline", "baseline_repeat", "candidate")}
        report.update(status="complete", all_arrays_on_gpu=True, all_finite=True,
                      frozen_partner_pool_unchanged=True, median_seconds=medians,
                      baseline_to_candidate_median_ratio=medians["baseline"] / medians["candidate"],
                      final_baseline_environment_steps=int(state.environment_steps),
                      final_baseline_update_count=int(state.update_count),
                      comparison={
                          f"{label}_all_pairs_within_tolerance": all(
                              row[f"{label}_comparison"]["all_leaves"]["within_tolerance"] for row in report["rows"])
                          for label in ("baseline_repeat", "candidate")})
        for label in ("baseline_repeat", "candidate"):
            report["comparison"][f"{label}_all_traces_exact"] = all(
                row["audit"][f"{label}_trace_exact"] for row in report["rows"])
            report["comparison"][f"{label}_all_environment_rng_assignments_exact"] = all(
                row[f"{label}_comparison"]["all_environment_rng_assignments_exact"] for row in report["rows"])
        write(args.run_dir / "result.json", report)
        write(args.run_dir / "status.json", dict(status="complete", variant=args.variant,
                                                candidate_continuous_updates=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--variant", choices=PAIRED_VARIANTS, default="cached_partner_gather")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--expected-peak-mib", type=int, choices=(1536,), default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768,), default=768)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 40:
        parser.error("Use 1..40 paired rounds")
    for name in ("run_dir", "checkpoint", "protocol"):
        path = getattr(args, name).resolve()
        path.relative_to(ROOT)
        setattr(args, name, path)
    args.run_dir.relative_to(ROOT / "outputs")
    if args.run_dir == ROOT / "outputs" or args.run_dir in args.checkpoint.parents or args.run_dir in args.protocol.parents:
        parser.error("Use a new dedicated paired-benchmark directory")
    storage = configure_paths()
    protocol, effective = verify(args)
    if args.worker:
        try:
            worker(args, protocol, effective, storage)
        except Exception as exc:
            write(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Paired-benchmark output directory must be fresh")
    from scripts.gpu2_monitor import run_monitored
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    command = [str(Path(__file__).resolve()), str(args.run_dir), "--checkpoint", str(args.checkpoint),
               "--protocol", str(args.protocol), "--variant", args.variant, "--repeats", str(args.repeats),
               "--expected-peak-mib", str(args.expected_peak_mib),
               "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
    run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                  python=ROOT / "envs/hsp-gpu/bin/python")


if __name__ == "__main__":
    main()
