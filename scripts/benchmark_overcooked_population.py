"""Monitored, read-only FCP execution benchmark from one frozen checkpoint.

Only gradient accumulation chunk size changes. This never exports a training
candidate, consumes the production budget, or alters a running process.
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
from hsp_gpu.checkpoints import fingerprint

# These can change while a diagnostic is prepared, but do not implement its
# training mathematics. Their before/after hashes remain part of the evidence.
HOST_ONLY = {ROOT / name for name in (
    'scripts/gpu2_monitor.py', 'scripts/run_overcooked_population.py',
    'hsp_gpu/population_runner.py', 'hsp_gpu/population_manifest.py')}


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify(args):
    protocol = read(args.protocol)
    config = protocol['configuration']
    if config['method'] != 'fcp' or config['gradient_microbatch_size'] != 400:
        raise ValueError('This benchmark requires the existing FCP 400-sample execution baseline')
    changes = []
    for name, expected in protocol['source_sha256'].items():
        path = Path(name).resolve()
        path.relative_to(ROOT)
        actual = sha256(path)
        if actual != expected:
            if path not in HOST_ONLY:
                raise ValueError(f'Production training source changed: {path}')
            changes.append(dict(path=str(path), recorded_sha256=expected, current_sha256=actual,
                                role='resource_guard' if path.name == 'gpu2_monitor.py' else 'unused_orchestration'))
    effective = {name: protocol[name] for name in ('configuration', 'source_sha256')}
    metadata = read(str(args.checkpoint) + '.json')
    if metadata['config'] != effective or metadata['config_sha256'] != fingerprint(effective):
        raise ValueError('Checkpoint configuration does not match its frozen protocol')
    if sha256(args.checkpoint) != metadata['payload_sha256']:
        raise ValueError('Checkpoint payload checksum mismatch')
    snapshot = Path(str(args.checkpoint) + '.candidates.json')
    if sha256(snapshot) != metadata['candidate_snapshot_sha256']:
        raise ValueError('Checkpoint candidate-history checksum mismatch')
    samples = config['ppo']['num_envs'] * config['ppo']['rollout_length'] * 2
    if args.microbatch_sizes[0] != 400 or len(set(args.microbatch_sizes)) != len(args.microbatch_sizes):
        raise ValueError('The first and unique baseline must be 400 samples')
    if any(size < 1 or samples % size for size in args.microbatch_sizes):
        raise ValueError('Every accumulation chunk must partition the unchanged full PPO minibatch')
    if metadata['update_count'] + args.timed_updates + 1 >= protocol['target_updates']:
        raise ValueError('Checkpoint is too close to the production endpoint for this benchmark')
    return protocol, effective, changes


def compare(left, right, *, atol=2e-5, rtol=2e-5):
    """Report all discrepancies; allclose is a declared gate, not bitwise parity."""
    import jax
    import numpy as np
    pairs_l, structure_l = jax.tree.flatten_with_path(left)
    pairs_r, structure_r = jax.tree.flatten_with_path(right)
    if structure_l != structure_r:
        raise ValueError('Compared trees have different structures')
    results = []
    finite = True
    for (path, a), (_, b) in zip(pairs_l, pairs_r, strict=True):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f'Compared leaf shape/dtype mismatch: {path}')
        valid = bool(np.isfinite(a).all() and np.isfinite(b).all())
        finite &= valid
        exact = bool(np.array_equal(a, b))
        close = valid and bool(np.allclose(a, b, atol=atol, rtol=rtol))
        if not exact:
            difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
            scale = np.maximum(np.abs(a.astype(np.float64)), 1e-12)
            results.append(dict(path=jax.tree_util.keystr(path), exact=False, within_tolerance=close,
                                max_abs=float(difference.max()) if valid else None,
                                max_relative=float((difference / scale).max()) if valid else None))
    return dict(exact=not results, finite=finite,
                within_tolerance=finite and all(row['within_tolerance'] for row in results),
                max_abs=max((row['max_abs'] or 0. for row in results), default=0.),
                max_relative=max((row['max_relative'] or 0. for row in results), default=0.),
                atol=atol, rtol=rtol, differences=results)


def compare_update(reference, candidate):
    left, lm = reference
    right, rm = candidate
    exact_left = (left.rngs, left.member_updates, left.update_count, left.environment_steps,
                  left.policies.value_norm)
    exact_right = (right.rngs, right.member_updates, right.update_count, right.environment_steps,
                   right.policies.value_norm)
    rollout_keys = ('member_index', 'member_update', 'member_environment_steps',
                    'global_environment_steps', 'completed_episodes', 'task_return',
                    'delivery_success_rate', 'shaped_return_by_seat', 'training_return_by_seat',
                    'population_surprisal', 'population_bonus_mean', 'feature_counts_by_seat',
                    'observation_storage_exact')
    groups = dict(
        counters_rng_value_norm=compare(exact_left, exact_right, atol=0., rtol=0.),
        rollout_metrics=compare({k: lm[k] for k in rollout_keys}, {k: rm[k] for k in rollout_keys}, atol=0., rtol=0.),
        actor_parameters=compare(left.policies.actor_params, right.policies.actor_params),
        critic_parameters=compare(left.policies.critic_params, right.policies.critic_params),
        actor_optimizer=compare(left.policies.actor_opt_state, right.policies.actor_opt_state),
        critic_optimizer=compare(left.policies.critic_opt_state, right.policies.critic_opt_state),
        all_metrics=compare(lm, rm, atol=5e-5, rtol=1e-4))
    return dict(passed=all(value['within_tolerance'] for value in groups.values()), groups=groups,
                interpretation='One unchanged input state and RNG; accumulation order may differ in float32. '
                               'Tolerance success is not bitwise equivalence or long-run learning equivalence.')


def update_relative(before, reference, candidate, member):
    import jax
    import numpy as np
    delta_squared = 0.
    error_squared = 0.
    inactive_exact = True
    for initial, expected, actual in zip(jax.tree.leaves(before), jax.tree.leaves(reference),
                                        jax.tree.leaves(candidate), strict=True):
        initial, expected, actual = np.asarray(initial), np.asarray(expected), np.asarray(actual)
        active_delta = expected[member].astype(np.float64) - initial[member].astype(np.float64)
        active_error = actual[member].astype(np.float64) - expected[member].astype(np.float64)
        delta_squared += float(np.square(active_delta).sum())
        error_squared += float(np.square(active_error).sum())
        mask = np.arange(initial.shape[0]) != member
        inactive_exact &= bool(np.array_equal(initial[mask], expected[mask]) and np.array_equal(initial[mask], actual[mask]))
    delta_norm, error_norm = delta_squared**.5, error_squared**.5
    ratio = error_norm / delta_norm if delta_norm else (0. if error_norm == 0. else None)
    return dict(baseline_update_l2=delta_norm, error_l2=error_norm, update_relative_l2=ratio,
                max_update_relative_l2=1e-3, inactive_members_exact=inactive_exact,
                passed=inactive_exact and ratio is not None and ratio <= 1e-3)


def worker(args, protocol, effective, changes):
    from hsp_gpu.execution import configure_execution, execution_provenance
    flags = configure_execution(protocol['configuration'])
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    import numpy as np
    from hsp_gpu.agents import HSPAgent, AgentConfig
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.training import PPOConfig
    from hsp_gpu.population_training import SharedPolicyPopulationTrainer
    from hsp_gpu.checkpoints import load_checkpoint, tree_digest

    config = protocol['configuration']
    cfg = PPOConfig(**config['ppo'])
    env = HSPEnvironment(horizon=config['horizon'])
    agent = HSPAgent(AgentConfig(**config['agent']), env.obs_shape, env.action_dim)

    def make_trainer(size):
        return SharedPolicyPopulationTrainer(agent, env, cfg, method='fcp',
            member_seeds=config['member_seeds'], member_target_updates=config['steps_per_member'] // cfg.steps_per_update,
            population_entropy_coefficient=0., shaping_horizon=config['shaping_horizon'],
            gradient_microbatch_size=size)

    report = dict(format='overcooked-population-execution-benchmark-v1', status='running',
                  production_training_updates=0, checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                  protocol=str(args.protocol), protocol_sha256=sha256(args.protocol),
                  benchmark_source_sha256=sha256(__file__), kernel_sources_verified=True,
                  host_only_source_changes=changes, gpu=gpu, execution=execution_provenance(config, flags),
                  timed_updates_per_candidate=args.timed_updates, cases=[],
                  interpretation='Diagnostic updates are discarded and never become training checkpoints. '
                                 'Compare wall time only when other GPU compute is paused by the caller.')
    with jax.default_device(jax.devices('gpu')[0]):
        template = make_trainer(400).initialize()
        state = load_checkpoint(args.checkpoint, template, effective)
        del template
        jax.block_until_ready(state)
        initial_digest = tree_digest(state)
        host_initial = jax.device_get(state)
        active_member = int(state.update_count) // (config['steps_per_member'] // cfg.steps_per_update)
        fixed_observations, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(9137001), cfg.num_envs))

        def policy_probe(current):
            actor = jax.tree.map(lambda x: x[active_member], current.policies.actor_params)
            return agent.policy({'actor': actor}, fixed_observations)

        probe = jax.jit(policy_probe)
        report.update(checkpoint_update=int(state.update_count), checkpoint_environment_steps=int(state.environment_steps),
                      restored_state_digest=initial_digest, all_state_arrays_on_gpu=all(
                          isinstance(x, jax.Array) and all(d.platform == 'gpu' for d in x.devices()) for x in jax.tree.leaves(state)))
        if not report['all_state_arrays_on_gpu']:
            raise ValueError('Benchmark state must remain on GPU')
        write(args.run_dir / 'benchmark.json', report)
        reference = None
        reference_logits = None
        baseline_median = None
        allocator_bytes = (args.expected_peak_mib - args.allocator_overhead_mib) * 1024**2
        for size in args.microbatch_sizes:
            trainer = make_trainer(size)
            case = dict(gradient_microbatch_size=size, gradient_chunks_per_epoch=cfg.steps_per_update * 2 // size,
                        ppo_epochs=cfg.update_epochs, num_minibatches=cfg.num_minibatches)
            report['cases'].append(case)
            started = time.monotonic()
            executable = trainer._compiled_update.lower(state).compile()
            case['compile_seconds'] = time.monotonic() - started
            memory = executable.memory_analysis()
            if memory is None:
                raise RuntimeError('Compiler memory estimate unavailable')
            sizes = {name: int(getattr(memory, name)) for name in (
                'argument_size_in_bytes', 'output_size_in_bytes', 'temp_size_in_bytes', 'alias_size_in_bytes')}
            estimated = sizes['argument_size_in_bytes'] + sizes['output_size_in_bytes'] + sizes['temp_size_in_bytes'] - sizes['alias_size_in_bytes']
            case.update(compiler_memory=sizes, estimated_execution_bytes=estimated,
                        allocator_bytes=allocator_bytes, compiler_margin_bytes=256 * 1024**2,
                        within_compiler_budget=estimated + 256 * 1024**2 <= allocator_bytes)
            if not case['within_compiler_budget']:
                case['status'] = 'skipped_compiler_memory'
                if size == 400:
                    raise RuntimeError('Baseline cannot fit compiler budget')
                write(args.run_dir / 'benchmark.json', report)
                del executable, trainer
                gc.collect()
                continue
            started = time.monotonic()
            first = executable(state)
            jax.block_until_ready(first)
            case['first_execution_seconds'] = time.monotonic() - started
            host_first = jax.device_get(first)
            logits = probe(first[0])
            jax.block_until_ready(logits)
            host_logits = np.asarray(logits)
            if reference is None:
                reference = host_first
                reference_logits = host_logits
                repeated = executable(state)
                jax.block_until_ready(repeated)
                case['baseline_repeat'] = compare_update(reference, jax.device_get(repeated))
                case['baseline_repeat_bitwise_exact'] = tree_digest(first) == tree_digest(repeated)
                if not case['baseline_repeat_bitwise_exact']:
                    raise RuntimeError('Baseline full update is not repeatable; do not select optimized execution')
                del repeated
            case['comparison'] = compare_update(reference, host_first)
            case['active_update_comparison'] = {
                name: update_relative(getattr(host_initial.policies, name), getattr(reference[0].policies, name),
                                      getattr(host_first[0].policies, name), active_member)
                for name in ('actor_params', 'critic_params')}
            # Fixed reset observations are a narrow policy-output check, not a
            # substitute for rollout evaluation or long-run equivalence.
            ref_log = reference_logits.astype(np.float64)
            got_log = host_logits.astype(np.float64)
            ref_log -= np.max(ref_log, axis=-1, keepdims=True)
            got_log -= np.max(got_log, axis=-1, keepdims=True)
            ref_log -= np.log(np.exp(ref_log).sum(axis=-1, keepdims=True))
            got_log -= np.log(np.exp(got_log).sum(axis=-1, keepdims=True))
            mean_kl = float((np.exp(ref_log) * (ref_log - got_log)).sum(axis=-1).mean())
            logits_comparison = compare(reference_logits, host_logits, atol=1e-4, rtol=1e-4)
            case['policy_probe'] = dict(reset_seed=9137001, environments=cfg.num_envs,
                mean_categorical_kl=mean_kl, maximum_mean_kl=1e-7, logits_comparison=logits_comparison,
                passed=logits_comparison['within_tolerance'] and abs(mean_kl) <= 1e-7)
            case['comparison']['passed'] &= (all(row['passed'] for row in case['active_update_comparison'].values())
                                             and case['policy_probe']['passed'])
            current = first[0]
            del first, host_first
            timings = []
            for _ in range(args.timed_updates):
                started = time.monotonic()
                current, metrics = executable(current)
                jax.block_until_ready((current, metrics))
                timings.append(time.monotonic() - started)
            finite = all(bool(np.isfinite(np.asarray(x)).all()) for x in jax.tree.leaves(jax.device_get((current, metrics))))
            unchanged = initial_digest == tree_digest(state)
            median = statistics.median(timings)
            if baseline_median is None:
                baseline_median = median
            case.update(status='complete', timed_update_seconds=timings, median_update_seconds=median,
                        speedup_vs_baseline=baseline_median / median, timed_final_state_finite=finite,
                        original_checkpoint_state_unchanged=unchanged,
                        eligible=case['comparison']['passed'] and finite and unchanged)
            write(args.run_dir / 'benchmark.json', report)
            print(json.dumps({key: case[key] for key in ('gradient_microbatch_size', 'status', 'median_update_seconds',
                                                        'speedup_vs_baseline', 'eligible')}), flush=True)
            del current, metrics, executable, trainer
            gc.collect()
        eligible = [row for row in report['cases'] if row.get('eligible')]
        best = min(eligible, key=lambda row: row['median_update_seconds']) if eligible else None
        report.update(status='complete', recommended_microbatch_size=best['gradient_microbatch_size'] if best else None,
                      recommendation_requires_runtime_memory_and_restart_validation=True,
                      baseline_bitwise_repeat_verified=report['cases'][0].get('baseline_repeat_bitwise_exact', False))
        write(args.run_dir / 'benchmark.json', report)
        print(json.dumps(dict(status='complete', recommended_microbatch_size=report['recommended_microbatch_size'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--source-run', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_001')
    p.add_argument('--protocol', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--microbatch-sizes', nargs='+', type=int, default=[400, 2000, 4000, 8000])
    p.add_argument('--timed-updates', type=int, default=3)
    p.add_argument('--expected-peak-mib', type=int, default=6500)
    p.add_argument('--allocator-overhead-mib', type=int, default=768)
    p.add_argument('--check-inputs', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    args.source_run = args.source_run.resolve()
    args.protocol = args.protocol or args.source_run / 'protocol.json'
    args.checkpoint = args.checkpoint or Path(read(args.source_run / 'latest_checkpoint.json')['path'])
    for name in ('run_dir', 'source_run', 'protocol', 'checkpoint'):
        path = getattr(args, name).resolve()
        path.relative_to(ROOT)
        setattr(args, name, path)
    args.run_dir.relative_to(ROOT / 'outputs')
    if args.run_dir == ROOT / 'outputs' or args.timed_updates < 1:
        p.error('Use a dedicated output directory and positive timing count')
    if args.expected_peak_mib < args.allocator_overhead_mib + 512:
        p.error('Insufficient allocator budget')
    protocol, effective, changes = verify(args)
    if args.check_inputs:
        print(json.dumps(dict(status='inputs_verified', checkpoint=str(args.checkpoint), host_only_source_changes=changes)))
        return
    if args.worker:
        try:
            worker(args, protocol, effective, changes)
        except BaseException as exc:
            write(args.run_dir / 'failure.json', dict(status='failed', error=f'{type(exc).__name__}: {exc}'))
            raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        p.error('Use a fresh benchmark directory')
    from scripts.gpu2_monitor import run_monitored
    command = [str(Path(__file__).resolve()), str(args.run_dir), '--source-run', str(args.source_run),
               '--protocol', str(args.protocol), '--checkpoint', str(args.checkpoint),
               '--expected-peak-mib', str(args.expected_peak_mib),
               '--allocator-overhead-mib', str(args.allocator_overhead_mib),
               '--timed-updates', str(args.timed_updates), '--microbatch-sizes',
               *map(str, args.microbatch_sizes), '--worker']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_monitored(args.run_dir / 'launches' / stamp, command, args.expected_peak_mib,
                  python=ROOT / 'envs/hsp-gpu/bin/python')


if __name__ == '__main__':
    main()
