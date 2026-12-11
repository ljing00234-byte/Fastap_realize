"""Read-only repeated-update and live/serialized-state GPU diagnostics.

Production PPO mathematics and checkpoints are never modified. Every update
is synchronized before the next call, separating intrinsic repeatability from
the original asynchronous checkpoint check. All outputs remain diagnostic.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_hsp_ego_resume import attribute_differences, compare, read, sha256, write

# These host orchestration modules do not implement the training kernel.
# A changed training kernel, environment, checkpoint loader, or GPU initializer
# is still rejected. Permitted host changes are explicitly recorded.
HOST_ONLY = {ROOT / 'hsp_gpu/ego_runner.py', ROOT / 'scripts/run_hsp_ego.py',
             ROOT / 'scripts/gpu2_monitor.py', ROOT / 'hsp_gpu/population_manifest.py',
             ROOT / 'hsp_gpu/population_runner.py', ROOT / 'hsp_gpu/script_response_runner.py'}


def verify(args):
    protocol = read(args.protocol)
    changes = []
    for category in ('source_sha256', 'input_sha256'):
        for name, expected in protocol[category].items():
            path = Path(name).resolve()
            path.relative_to(ROOT)
            actual = sha256(path)
            if actual == expected:
                continue
            if category == 'source_sha256' and path in HOST_ONLY:
                changes.append(dict(path=str(path), recorded_sha256=expected, current_sha256=actual,
                                    executed_by_diagnostic=path.name == 'gpu2_monitor.py',
                                    role='host_resource_guard' if path.name == 'gpu2_monitor.py' else 'unused_host_orchestration'))
            else:
                raise ValueError(f'Changed kernel/input file: {path}')
    effective = {name: protocol[name] for name in ('configuration', 'partner_seeds', 'input_sha256', 'source_sha256')}
    metadata = read(str(args.checkpoint) + '.json')
    if metadata['configuration'] != effective or sha256(args.checkpoint) != metadata['payload_sha256']:
        raise ValueError('Checkpoint payload/configuration differs from recorded protocol')
    return protocol, effective, changes


def worker(args, protocol, effective, changes):
    if args.focus_gradient:
        from scripts.diagnose_hsp_ego_gradient import focused_worker
        return focused_worker(args, protocol, effective, changes)
    if args.deterministic_kernels:
        os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_deterministic_ops=true').strip()
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    with jax.default_device(jax.devices('gpu')[0]):
        import jax.numpy as jnp
        from flax import serialization
        from hsp_gpu.agents import AgentConfig
        from hsp_gpu.checkpoints import load_agent, tree_digest
        from hsp_gpu.ego_agents import RecurrentHSPAgent
        from hsp_gpu.ego_checkpoints import load_checkpoint
        from hsp_gpu.ego_training import FrozenPoolEgoTrainer
        from hsp_gpu.environment import HSPEnvironment
        from hsp_gpu.training import PPOConfig

        config = protocol['configuration']
        env = HSPEnvironment(horizon=config['horizon'])
        ego = RecurrentHSPAgent(AgentConfig(**config['agent']), env.obs_shape, env.action_dim,
                                critic_extra_channels=config['critic_extra_channels'])
        partner, template, _ = load_agent(protocol['partners'][0]['path'])
        actors = [serialization.from_bytes(template, Path(entry['path']).read_bytes())['actor']
                  for entry in protocol['partners']]
        pool = jax.tree.map(lambda *values: jnp.stack(values), *actors)
        del actors, template
        trainer = FrozenPoolEgoTrainer(ego, partner, env, PPOConfig(**config['ppo']), pool,
            shaping_horizon=config['shaping_horizon'], recurrent_chunk_length=config['recurrent_chunk_length'],
            gradient_accumulation_chunks=config.get('execution', {}).get('gradient_accumulation_chunks', 0),
            compact_rollout_observations=config.get('execution', {}).get('compact_rollout_observations', False))
        initial = trainer.initialize(jax.random.PRNGKey(config['seed']))
        loaded = load_checkpoint(args.checkpoint, initial, effective)
        del initial
        report = dict(format='overcooked-ego-determinism-diagnostic-v1', status='running',
            checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
            checkpoint_environment_steps=int(loaded.environment_steps),
            checkpoint_update_count=int(loaded.update_count),
            production_kernel_sources_verified=True, host_only_source_changes=changes,
            diagnostic_sources={str(p.relative_to(ROOT)): sha256(p) for p in
                (Path(__file__).resolve(), ROOT/'scripts/diagnose_hsp_ego_resume.py')},
            gpu=gpu, execution=config.get('execution', {}), xla_flags=os.environ.get('XLA_FLAGS', ''),
            deterministic_kernel_control=args.deterministic_kernels,
            calls_synchronized=True, original_pre_save_live_state_available=False,
            diagnostic_live_state_created_by_one_loaded_update=True,
            rtol=1e-6, atol=1e-6, saved_training_updates=0, updates=[], comparisons={})
        write(args.run_dir/'diagnostic.json', report)

        def update(label, state):
            before_digest = tree_digest(state)
            before_cache = trainer._compiled_update._cache_size()
            started = time.monotonic()
            output = trainer.update(state)
            jax.block_until_ready(output)
            report['updates'].append(dict(label=label, seconds=time.monotonic()-started,
                compiled_cache_before=before_cache, compiled_cache_after=trainer._compiled_update._cache_size(),
                input_payload_unchanged=before_digest == tree_digest(state)))
            print(json.dumps(report['updates'][-1]), flush=True)
            return output, jax.device_get(output)

        # A/B use the very same immutable object and executable; C changes only
        # independent loading. Baseline host copies avoid retaining GPU results.
        output, baseline = update('A_loaded', loaded)
        live = output[0]
        del output
        output, repeated = update('B_same_loaded_object', loaded)
        report['comparisons']['A_vs_B_same_object'] = compare(baseline, repeated)
        del output, repeated
        independent = load_checkpoint(args.checkpoint, loaded, effective)
        report['independent_load_payload_exact'] = tree_digest(loaded) == tree_digest(independent)
        report['independent_load_attribute_differences'] = attribute_differences(loaded, independent)
        output, reloaded = update('C_independent_load', independent)
        report['comparisons']['A_vs_C_independent_load'] = compare(baseline, reloaded)
        del output, reloaded, baseline, independent, loaded
        write(args.run_dir/'diagnostic.json', report)

        # D/E test a state produced by the compiled update. F repeats exactly
        # that input after the same serialization/device conversion as loader.
        payload = serialization.to_bytes(jax.device_get(live))
        restored = jax.tree.map(jnp.asarray, serialization.from_bytes(live, payload))
        del payload
        report['live_roundtrip_payload_exact'] = tree_digest(live) == tree_digest(restored)
        report['live_roundtrip_attribute_differences'] = attribute_differences(live, restored)
        output, baseline_live = update('D_live_output_state', live)
        del output
        output, repeated_live = update('E_same_live_object', live)
        report['comparisons']['D_vs_E_same_live_object'] = compare(baseline_live, repeated_live)
        del output, repeated_live
        output, restored_output = update('F_serialized_live_state', restored)
        report['comparisons']['D_vs_F_live_roundtrip'] = compare(baseline_live, restored_output)
        del output, baseline_live, restored_output, live, restored
        report.update(status='complete', diagnostic_environment_steps=6*trainer.config.steps_per_update,
                      interpretation='Same-object differences diagnose numerical non-repeatability; serialization-specific effects require comparison with that repeat. No tolerance is relaxed and no training state is promoted.')
        write(args.run_dir/'diagnostic.json', report)
        print(json.dumps(dict(status='complete', results={key: dict(exact=value['exact'],
            within_tolerance=value['within_tolerance'], differing_leaves=len(value.get('differences', [])))
            for key, value in report['comparisons'].items()})), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--expected-peak-mib', type=int, default=1600)
    p.add_argument('--allocator-overhead-mib', type=int, default=768)
    p.add_argument('--deterministic-kernels', action='store_true')
    p.add_argument('--focus-gradient', action='store_true', help='Isolate rollout, forward and gradient repeatability')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    for name in ('run_dir', 'checkpoint', 'protocol'):
        path = getattr(args, name).resolve(); path.relative_to(ROOT); setattr(args, name, path)
    args.run_dir.relative_to(ROOT/'outputs')
    if args.run_dir == ROOT/'outputs':
        p.error('Use a dedicated diagnostic output directory')
    protocol, effective, changes = verify(args)
    if args.worker:
        worker(args, protocol, effective, changes); return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        p.error('Use a fresh diagnostic directory')
    from scripts.gpu2_monitor import run_monitored
    command = [str(Path(__file__).resolve()), str(args.run_dir), '--checkpoint', str(args.checkpoint),
               '--protocol', str(args.protocol), '--expected-peak-mib', str(args.expected_peak_mib),
               '--allocator-overhead-mib', str(args.allocator_overhead_mib), '--worker']
    if args.deterministic_kernels:
        command += ['--deterministic-kernels']
    if args.focus_gradient:
        command += ['--focus-gradient']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_monitored(args.run_dir/'launches'/stamp, command, args.expected_peak_mib,
                  python=ROOT/'envs/hsp-gpu/bin/python')


if __name__ == '__main__':
    main()
