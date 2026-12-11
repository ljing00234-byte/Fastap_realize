"""Benchmark scan unrolling with the original 400-sample gradient chunks.

Diagnostic updates are discarded. No process or production checkpoint is
modified. The caller controls production suspension during measurement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from pathlib import Path
import json
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_overcooked_population import read, write, sha256, compare, compare_update, update_relative
from hsp_gpu.checkpoints import fingerprint

# Explicitly reviewed execution-only patches, not a general source bypass.
EXECUTION_PATCHES = {
    'hsp_gpu/population_training.py': ('bdd46c5d27ac2e6339baf60adeafc092a60303dc20888f5db7fcf512943b6ce1', 'b8ae558b3c18014e378f7eb22030196e8a4c0619c390a60950a42e28e0ebb2a8'),
    'hsp_gpu/population_runner.py': ('733190da12455c3bc44c42261b8a5278000c046b04f327e82ce97fa73f4da8bb', 'd8713ae176e37919eeba237784a7aee07ee3589f11b638bbc8b4ad79954118a1'),
    'scripts/run_overcooked_population.py': ('7187faaf2c019e0d94a7164bfdb5502cbb23586e5e28784a40e9a69c4eabf51c', '42155ad51b3767c59080167ec2f1eab32561d930634afe1a381940a49d754189'),
    'scripts/gpu2_monitor.py': ('cc6d86dd25a2f4f57a0d4c37408c12c47882d3aed5c505e37d0fbe46068ae810', '56f0f8b84150bf847edc8f71615da3030fe5210e3a6d07f0f561186a6049b016'),
}


def verify(args):
    protocol = read(args.protocol)
    config = protocol['configuration']
    if config['method'] != 'fcp' or config['gradient_microbatch_size'] != 400 or config.get('execution', {}).get('gradient_scan_unroll', 1) != 1:
        raise ValueError('Expected the original FCP microbatch=400, unroll=1 baseline')
    changes = []
    for name, expected in protocol['source_sha256'].items():
        path = Path(name).resolve()
        relative = str(path.relative_to(ROOT))
        actual = sha256(path)
        if actual != expected:
            if EXECUTION_PATCHES.get(relative) != (expected, actual):
                raise ValueError(f'Unreviewed source change: {relative}')
            changes.append(dict(path=str(path), recorded_sha256=expected, current_sha256=actual,
                                reason='Reviewed scan-unroll plumbing or GPU monitor registration; PPO unchanged'))
    if len(changes) != len(EXECUTION_PATCHES):
        raise ValueError('Expected all four reviewed execution/resource-guard source patches')
    effective = {name: protocol[name] for name in ('configuration', 'source_sha256')}
    metadata = read(str(args.checkpoint) + '.json')
    if metadata['config'] != effective or metadata['config_sha256'] != fingerprint(effective):
        raise ValueError('Checkpoint configuration differs from its frozen protocol')
    if sha256(args.checkpoint) != metadata['payload_sha256']:
        raise ValueError('Checkpoint payload checksum mismatch')
    if sha256(str(args.checkpoint) + '.candidates.json') != metadata['candidate_snapshot_sha256']:
        raise ValueError('Checkpoint candidate-history checksum mismatch')
    if not args.unroll_values or args.unroll_values[0] != 1 or len(set(args.unroll_values)) != len(args.unroll_values) or any(x < 1 for x in args.unroll_values):
        raise ValueError('Use distinct positive unroll values beginning with baseline 1')
    if metadata['update_count'] + args.timed_updates + 1 >= protocol['target_updates']:
        raise ValueError('Checkpoint too close to training endpoint')
    golden = read(str(args.golden_checkpoint) + '.json')
    if (golden['config'] != effective or golden['config_sha256'] != fingerprint(effective)
            or sha256(args.golden_checkpoint) != golden['payload_sha256']
            or sha256(str(args.golden_checkpoint) + '.candidates.json') != golden['candidate_snapshot_sha256']):
        raise ValueError('Historical continuation checkpoint lineage/checksum mismatch')
    if golden['update_count'] != metadata['update_count'] + 12:
        raise ValueError('Historical checkpoint must follow the benchmark input by exactly 12 updates')
    return protocol, effective, changes


def worker(args, protocol, effective, changes):
    from hsp_gpu.execution import configure_execution, execution_provenance
    flags = configure_execution(protocol['configuration'])
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    import numpy as np
    from hsp_gpu.agents import AgentConfig, HSPAgent
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.training import PPOConfig
    from hsp_gpu.population_training import SharedPolicyPopulationTrainer
    from hsp_gpu.checkpoints import load_checkpoint, tree_digest

    config = protocol['configuration']
    cfg = PPOConfig(**config['ppo'])
    env = HSPEnvironment(horizon=config['horizon'])
    agent = HSPAgent(AgentConfig(**config['agent']), env.obs_shape, env.action_dim)
    per_member = config['steps_per_member'] // cfg.steps_per_update

    def trainer_for(unroll):
        return SharedPolicyPopulationTrainer(agent, env, cfg, method='fcp', member_seeds=config['member_seeds'],
            member_target_updates=per_member, population_entropy_coefficient=0., shaping_horizon=config['shaping_horizon'],
            gradient_microbatch_size=400, gradient_scan_unroll=unroll)

    report = dict(format='overcooked-population-unroll-benchmark-v1', status='running',
        production_training_updates=0, checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
        protocol=str(args.protocol), protocol_sha256=sha256(args.protocol), kernel_sources_verified=True,
        execution_source_changes=changes, benchmark_source_sha256=sha256(__file__),
        comparison_helper_sha256=sha256(ROOT / 'scripts/benchmark_overcooked_population.py'),
        golden_checkpoint=str(args.golden_checkpoint), golden_checkpoint_sha256=sha256(args.golden_checkpoint),
        gpu=gpu, execution=execution_provenance(config, flags), timed_updates_per_candidate=args.timed_updates,
        cases=[], interpretation='Only scan unrolling varies; original gradient chunk size and full PPO settings remain unchanged. '
                                'Diagnostic updates are discarded; finite-check and serialization time are outside timing.')
    with jax.default_device(jax.devices('gpu')[0]):
        initial = trainer_for(1).initialize()
        state = load_checkpoint(args.checkpoint, initial, effective)
        del initial
        jax.block_until_ready(state)
        state_digest = tree_digest(state)
        host_initial = jax.device_get(state)
        active_member = int(state.update_count) // per_member
        report.update(checkpoint_update=int(state.update_count), checkpoint_environment_steps=int(state.environment_steps),
                      restored_state_digest=state_digest, all_state_arrays_on_gpu=all(
                          isinstance(x, jax.Array) and all(d.platform == 'gpu' for d in x.devices()) for x in jax.tree.leaves(state)))
        if not report['all_state_arrays_on_gpu']:
            raise ValueError('All benchmark state arrays must be on GPU')
        fixed_obs, _ = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(9137001), cfg.num_envs))

        @jax.jit
        def probe(current):
            actor = jax.tree.map(lambda x: x[active_member], current.policies.actor_params)
            return agent.policy({'actor': actor}, fixed_obs)

        reference = reference_logits = baseline_median = None
        allocator = (args.expected_peak_mib - args.allocator_overhead_mib) * 1024**2
        for unroll in args.unroll_values:
            trainer = trainer_for(unroll)
            case = dict(gradient_microbatch_size=400, gradient_scan_unroll=unroll,
                        gradient_chunks_per_epoch=cfg.steps_per_update * 2 // 400,
                        ppo_epochs=cfg.update_epochs, num_minibatches=cfg.num_minibatches)
            report['cases'].append(case)
            write(args.run_dir / 'benchmark.json', report)
            started = time.monotonic()
            executable = trainer._compiled_update.lower(state).compile()
            case['compile_seconds'] = time.monotonic() - started
            memory = executable.memory_analysis()
            if memory is None:
                raise RuntimeError('Compiler memory estimate unavailable')
            sizes = {name: int(getattr(memory, name)) for name in (
                'argument_size_in_bytes', 'output_size_in_bytes', 'temp_size_in_bytes', 'alias_size_in_bytes')}
            estimated = sizes['argument_size_in_bytes'] + sizes['output_size_in_bytes'] + sizes['temp_size_in_bytes'] - sizes['alias_size_in_bytes']
            case.update(compiler_memory=sizes, estimated_execution_bytes=estimated, allocator_bytes=allocator,
                        compiler_margin_bytes=256 * 1024**2, within_compiler_budget=estimated + 256 * 1024**2 <= allocator)
            if not case['within_compiler_budget']:
                case['status'] = 'skipped_compiler_memory'
                if unroll == 1:
                    raise RuntimeError('Baseline does not fit compiler budget')
                write(args.run_dir / 'benchmark.json', report)
                del executable, trainer
                jax.clear_caches()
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
                reference, reference_logits = host_first, host_logits
                repeated = executable(state)
                jax.block_until_ready(repeated)
                case['baseline_repeat'] = compare_update(reference, jax.device_get(repeated))
                case['baseline_repeat_bitwise_exact'] = tree_digest(first) == tree_digest(repeated)
                if not case['baseline_repeat_bitwise_exact']:
                    raise RuntimeError('Baseline is not repeatable; reject optimized execution')
                del repeated
            case['comparison'] = compare_update(reference, host_first)
            case['active_update_comparison'] = {
                name: update_relative(getattr(host_initial.policies, name), getattr(reference[0].policies, name),
                                      getattr(host_first[0].policies, name), active_member)
                for name in ('actor_params', 'critic_params')}
            ref_log = reference_logits.astype(np.float64)
            got_log = host_logits.astype(np.float64)
            ref_log -= np.max(ref_log, axis=-1, keepdims=True)
            got_log -= np.max(got_log, axis=-1, keepdims=True)
            ref_log -= np.log(np.exp(ref_log).sum(axis=-1, keepdims=True))
            got_log -= np.log(np.exp(got_log).sum(axis=-1, keepdims=True))
            mean_kl = float((np.exp(ref_log) * (ref_log - got_log)).sum(axis=-1).mean())
            logits_compare = compare(reference_logits, host_logits, atol=1e-4, rtol=1e-4)
            case['policy_probe'] = dict(reset_seed=9137001, environments=cfg.num_envs, mean_categorical_kl=mean_kl,
                maximum_mean_kl=1e-7, logits_comparison=logits_compare,
                passed=logits_compare['within_tolerance'] and abs(mean_kl) <= 1e-7)
            case['comparison']['passed'] &= (all(row['passed'] for row in case['active_update_comparison'].values())
                                             and case['policy_probe']['passed'])
            current = first[0]
            del first, host_first, logits, host_logits
            timings = []
            # Compare restored baseline against a checkpoint produced earlier
            # by the still-running original source, not only loaded-vs-loaded.
            timing_count = 11 if unroll == 1 else args.timed_updates
            for _ in range(timing_count):
                started = time.monotonic()
                current, metrics = executable(current)
                jax.block_until_ready((current, metrics))
                timings.append(time.monotonic() - started)
            if unroll == 1:
                golden = load_checkpoint(args.golden_checkpoint, current, effective)
                jax.block_until_ready(golden)
                report['baseline_continuation_bitwise_exact'] = tree_digest(current) == tree_digest(golden)
                report['baseline_continuation_updates'] = 12
                case['baseline_continuation_update_seconds'] = list(timings)
                case['baseline_continuation_bitwise_exact'] = report['baseline_continuation_bitwise_exact']
                del golden
                if not report['baseline_continuation_bitwise_exact']:
                    write(args.run_dir / 'benchmark.json', report)
                    raise RuntimeError('Restored baseline diverges from the original live-training historical checkpoint')
                timings = timings[-args.timed_updates:]
            finite = all(bool(np.isfinite(np.asarray(x)).all()) for x in jax.tree.leaves(jax.device_get((current, metrics))))
            unchanged = state_digest == tree_digest(state)
            median = statistics.median(timings)
            if baseline_median is None:
                baseline_median = median
            case.update(status='complete', timed_update_seconds=timings, median_update_seconds=median,
                        speedup_vs_baseline=baseline_median / median, timed_final_state_finite=finite,
                        original_checkpoint_state_unchanged=unchanged,
                        eligible=case['comparison']['passed'] and finite and unchanged)
            write(args.run_dir / 'benchmark.json', report)
            print(json.dumps({key: case[key] for key in ('gradient_scan_unroll', 'median_update_seconds', 'speedup_vs_baseline', 'eligible')}), flush=True)
            del current, metrics, executable, trainer
            # Shapes/executables differ across candidates. Release caches before
            # compiling the next case to avoid cumulative workspace retention.
            jax.clear_caches()
            gc.collect()
        eligible = [case for case in report['cases'] if case.get('eligible')]
        best = min(eligible, key=lambda case: case['median_update_seconds']) if eligible else None
        report.update(status='complete', recommended_gradient_scan_unroll=best['gradient_scan_unroll'] if best else None,
                      baseline_bitwise_repeat_verified=report['cases'][0].get('baseline_repeat_bitwise_exact', False),
                      recommendation_requires_runtime_memory_and_restart_validation=True)
        write(args.run_dir / 'benchmark.json', report)
        print(json.dumps(dict(status='complete', recommended_gradient_scan_unroll=report['recommended_gradient_scan_unroll'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--protocol', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_001/protocol.json')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_001/checkpoints/update_000120.msgpack')
    p.add_argument('--golden-checkpoint', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_001/checkpoints/update_000132.msgpack')
    p.add_argument('--unroll-values', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--timed-updates', type=int, default=3)
    p.add_argument('--expected-peak-mib', type=int, default=6000)
    p.add_argument('--allocator-overhead-mib', type=int, default=768)
    p.add_argument('--check-inputs', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    for name in ('run_dir', 'protocol', 'checkpoint', 'golden_checkpoint'):
        path = getattr(args, name).resolve()
        path.relative_to(ROOT)
        setattr(args, name, path)
    args.run_dir.relative_to(ROOT / 'outputs')
    if args.run_dir == ROOT / 'outputs' or args.timed_updates < 1 or args.expected_peak_mib < args.allocator_overhead_mib + 512:
        p.error('Use a dedicated output directory, positive timing count and sufficient allocator budget')
    protocol, effective, changes = verify(args)
    if args.check_inputs:
        print(json.dumps(dict(status='inputs_verified', execution_source_changes=changes)))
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
    command = [str(Path(__file__).resolve()), str(args.run_dir), '--protocol', str(args.protocol),
               '--checkpoint', str(args.checkpoint), '--golden-checkpoint', str(args.golden_checkpoint),
               '--expected-peak-mib', str(args.expected_peak_mib),
               '--allocator-overhead-mib', str(args.allocator_overhead_mib), '--timed-updates', str(args.timed_updates),
               '--unroll-values', *map(str, args.unroll_values), '--worker']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_monitored(args.run_dir / 'launches' / stamp, command, args.expected_peak_mib,
                  python=ROOT / 'envs/hsp-gpu/bin/python')


if __name__ == '__main__':
    main()
