"""Independent mathematical/update and rollout-policy evidence for FCP 400→2000.

One-epoch runs isolate one PPO optimizer step; they are diagnostic only.
Production settings/checkpoints and earlier failed strict-replay evidence are
never edited. Full 15-epoch outputs receive a separate rollout-policy probe.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_overcooked_population import read, write, sha256, compare, update_relative
from hsp_gpu.checkpoints import fingerprint

PATCHES = {
    'hsp_gpu/population_training.py': ('bdd46c5d27ac2e6339baf60adeafc092a60303dc20888f5db7fcf512943b6ce1', 'b8ae558b3c18014e378f7eb22030196e8a4c0619c390a60950a42e28e0ebb2a8'),
    'hsp_gpu/population_runner.py': ('733190da12455c3bc44c42261b8a5278000c046b04f327e82ce97fa73f4da8bb', 'd8713ae176e37919eeba237784a7aee07ee3589f11b638bbc8b4ad79954118a1'),
    'scripts/run_overcooked_population.py': ('7187faaf2c019e0d94a7164bfdb5502cbb23586e5e28784a40e9a69c4eabf51c', '42155ad51b3767c59080167ec2f1eab32561d930634afe1a381940a49d754189'),
    'scripts/gpu2_monitor.py': ('cc6d86dd25a2f4f57a0d4c37408c12c47882d3aed5c505e37d0fbe46068ae810', 'ce9061bd6f5aee84d12d393538b48e8de6d57971fe21c5450c028bb4c1bde562'),
}
GATES = dict(gradient_relative_l2_max=1e-4, adam_delta_relative_l2_max=1e-3,
             float_absolute_error_max=2e-5, policy_mean_kl_max=1e-4,
             policy_p99_kl_max=1e-3, greedy_disagreement_max=.01)


def verify(args):
    protocol = read(args.protocol)
    cfg = protocol['configuration']
    if cfg['method'] != 'fcp' or cfg['gradient_microbatch_size'] != 400 or cfg['ppo']['update_epochs'] != 15:
        raise ValueError('Expected FCP microbatch 400, production 15 epochs')
    changes = []
    for name, expected in protocol['source_sha256'].items():
        path = Path(name).resolve()
        relative = str(path.relative_to(ROOT))
        actual = sha256(path)
        if expected != actual:
            if PATCHES.get(relative) != (expected, actual):
                raise ValueError(f'Unreviewed source change: {relative}')
            changes.append(dict(path=str(path), recorded_sha256=expected, current_sha256=actual,
                                reason='Reviewed optional unroll plumbing; this diagnostic keeps unroll=1; monitor registration'))
    if len(changes) != len(PATCHES):
        raise ValueError('Execution patch identity differs from reviewed state')
    effective = {name: protocol[name] for name in ('configuration', 'source_sha256')}
    metadata = read(str(args.checkpoint) + '.json')
    if (metadata['config'] != effective or metadata['config_sha256'] != fingerprint(effective)
            or metadata['payload_sha256'] != sha256(args.checkpoint)
            or metadata['candidate_snapshot_sha256'] != sha256(str(args.checkpoint) + '.candidates.json')):
        raise ValueError('Checkpoint protocol/payload/history mismatch')
    historical = read(args.continuation_evidence)
    if (historical.get('format') != 'overcooked-population-unroll-benchmark-v1'
            or historical.get('status') != 'complete'
            or historical.get('checkpoint_sha256') != metadata['payload_sha256']
            or historical.get('protocol_sha256') != sha256(args.protocol)
            or historical.get('baseline_continuation_bitwise_exact') is not True
            or historical.get('baseline_continuation_updates') != 12
            or historical['cases'][0].get('baseline_continuation_bitwise_exact') is not True):
        raise ValueError('Historical baseline continuation evidence is absent or incompatible')
    golden = Path(historical['golden_checkpoint']).resolve()
    golden.relative_to(ROOT)
    gm = read(str(golden) + '.json')
    if (gm['config'] != effective or gm['config_sha256'] != fingerprint(effective)
            or sha256(golden) != historical['golden_checkpoint_sha256']
            or sha256(golden) != gm['payload_sha256'] or gm['update_count'] != metadata['update_count'] + 12):
        raise ValueError('Historical continuation checkpoint mismatch')
    return protocol, effective, changes


def norms(reference, candidate):
    import jax
    import numpy as np
    ref_sq = err_sq = max_abs = 0.
    for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(candidate), strict=True):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        difference = b - a
        ref_sq += float(np.square(a).sum())
        err_sq += float(np.square(difference).sum())
        max_abs = max(max_abs, float(np.abs(difference).max(initial=0.)))
    relative = (err_sq / ref_sq)**.5 if ref_sq else (0. if err_sq == 0. else None)
    return dict(reference_l2=ref_sq**.5, error_l2=err_sq**.5, relative_l2=relative, max_abs=max_abs)


def one_step_comparison(before, baseline, candidate, member, clip_norm):
    import jax
    import numpy as np
    left, lm = baseline
    right, rm = candidate
    exact_left = (left.rngs, left.member_updates, left.update_count, left.environment_steps, left.policies.value_norm)
    exact_right = (right.rngs, right.member_updates, right.update_count, right.environment_steps, right.policies.value_norm)
    exact_state = compare(exact_left, exact_right, atol=0., rtol=0.)
    keys = ('task_return', 'delivery_success_rate', 'shaped_return_by_seat', 'training_return_by_seat',
            'feature_counts_by_seat', 'completed_episodes', 'observation_storage_exact', 'population_bonus_mean')
    exact_rollout = compare({k: lm[k] for k in keys}, {k: rm[k] for k in keys}, atol=0., rtol=0.)
    raw_keys = ('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction')
    losses = compare({k: lm[k] for k in raw_keys}, {k: rm[k] for k in raw_keys}, atol=2e-5, rtol=0.)
    result = dict(exact_state=exact_state, exact_rollout=exact_rollout, raw_loss_entropy=losses,
                  diagnostic_update_epochs=1, production_update_epochs=15)
    for role in ('actor', 'critic'):
        old_opt = getattr(before.policies, role + '_opt_state')[1][0]
        left_opt = getattr(left.policies, role + '_opt_state')[1][0]
        right_opt = getattr(right.policies, role + '_opt_state')[1][0]
        pick = lambda tree: jax.tree.map(lambda x: np.asarray(x[member], dtype=np.float64), tree)
        old_mu, left_mu, right_mu = map(pick, (old_opt.mu, left_opt.mu, right_opt.mu))
        left_grad = jax.tree.map(lambda new, old: (new - .9 * old) / .1, left_mu, old_mu)
        right_grad = jax.tree.map(lambda new, old: (new - .9 * old) / .1, right_mu, old_mu)
        gradient = norms(left_grad, right_grad)
        raw_norms = [float(lm[role + '_grad_norm']), float(rm[role + '_grad_norm'])]
        # Recover gradients after clipping from Adam first moments. Infer the
        # unclipped gradient only when both recorded pre-clip norms have margin.
        inactive_clip = all(value < clip_norm * (1 - 1e-5) for value in raw_norms)
        delta = update_relative(getattr(before.policies, role + '_params'), getattr(left.policies, role + '_params'),
                                getattr(right.policies, role + '_params'), member)
        params = compare(getattr(left.policies, role + '_params'), getattr(right.policies, role + '_params'), atol=2e-5, rtol=0.)
        mu = compare(left_opt.mu, right_opt.mu, atol=2e-5, rtol=0.)
        nu = compare(left_opt.nu, right_opt.nu, atol=2e-5, rtol=0.)
        next_count = old_opt.count[member] + np.asarray(1, dtype=old_opt.count.dtype)
        counts = compare((next_count, left_opt.count), (left_opt.count[member], right_opt.count), atol=0., rtol=0.)
        passed = (inactive_clip and gradient['relative_l2'] is not None and gradient['relative_l2'] <= GATES['gradient_relative_l2_max']
                  and gradient['max_abs'] <= GATES['float_absolute_error_max'] and delta['passed']
                  and params['within_tolerance'] and mu['within_tolerance'] and nu['within_tolerance'] and counts['exact'])
        result[role] = dict(passed=passed, gradient=gradient, gradient_relative_l2=gradient['relative_l2'],
            gradient_max_abs=gradient['max_abs'], reconstructed_from_adam_beta1=.9,
            clipping_inactive=inactive_clip, recorded_preclip_gradient_norms=raw_norms,
            gradient_interpretation='Reconstructed post-clip gradient equals raw gradient only when clipping_inactive=true',
            adam_delta_relative_l2=delta['update_relative_l2'], parameter_delta=delta,
            parameters=params, mu=mu, nu=nu, optimizer_counts=counts)
    result['passed'] = (exact_state['exact'] and exact_rollout['exact'] and losses['within_tolerance']
                        and result['actor']['passed'] and result['critic']['passed'])
    return result


def worker(args, protocol, effective, changes):
    from hsp_gpu.execution import configure_execution, execution_provenance
    flags = configure_execution(protocol['configuration'])
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    import jax.numpy as jnp
    import numpy as np
    from hsp_gpu.agents import AgentConfig, HSPAgent
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.training import PPOConfig
    from hsp_gpu.population_training import SharedPolicyPopulationTrainer
    from hsp_gpu.checkpoints import load_checkpoint, tree_digest

    config = protocol['configuration']
    production = PPOConfig(**config['ppo'])
    env = HSPEnvironment(horizon=config['horizon'])
    agent = HSPAgent(AgentConfig(**config['agent']), env.obs_shape, env.action_dim)
    member_updates = config['steps_per_member'] // production.steps_per_update

    def trainer_for(size, epochs):
        return SharedPolicyPopulationTrainer(agent, env, replace(production, update_epochs=epochs), method='fcp',
            member_seeds=config['member_seeds'], member_target_updates=member_updates,
            population_entropy_coefficient=0., shaping_horizon=config['shaping_horizon'],
            gradient_microbatch_size=size, gradient_scan_unroll=1)

    report = dict(format='overcooked-fcp-microbatch-math-validation-v1', status='running',
        checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
        protocol=str(args.protocol), protocol_sha256=sha256(args.protocol), execution_source_changes=changes,
        diagnostic_source_sha256=sha256(__file__), helper_sha256={str(ROOT / 'scripts/benchmark_overcooked_population.py'): sha256(ROOT / 'scripts/benchmark_overcooked_population.py')},
        baseline_continuation_evidence=dict(path=str(args.continuation_evidence), sha256=sha256(args.continuation_evidence)),
        baseline_microbatch_size=400, candidate_microbatch_size=2000,
        gradient_microbatch_size_before=400, gradient_microbatch_size_after=2000, gradient_scan_unroll=1, gates=GATES,
        production_training_updates=0, gpu=gpu, execution=execution_provenance(config, flags), compilations=[],
        mathematical_update_validation=dict(passed=False, states={}), policy_distance_validation=dict(passed=False),
        interpretation='Independent one-optimizer-step mathematical check and full-update policy-distance check. '
                       'Earlier strict replay failures remain valid. Passing these gates does not mean bitwise or long-run equivalence.')
    output = args.run_dir / 'validation.json'
    with jax.default_device(jax.devices('gpu')[0]):
        initialized = trainer_for(400, 15).initialize()
        trained = load_checkpoint(args.checkpoint, initialized, effective)
        states = {'initialized': initialized, 'trained': trained}
        host_before = {name: jax.device_get(state) for name, state in states.items()}
        input_digests = {name: tree_digest(state) for name, state in states.items()}
        report.update(checkpoint_update=int(trained.update_count), checkpoint_environment_steps=int(trained.environment_steps),
                      input_state_digests=input_digests)

        def compile_update(trainer, template, size, epochs):
            executable = trainer._compiled_update.lower(template).compile()
            m = executable.memory_analysis()
            if m is None:
                raise RuntimeError('Compiler memory estimate unavailable')
            estimate = m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes - m.alias_size_in_bytes
            allocator = (args.expected_peak_mib - args.allocator_overhead_mib) * 1024**2
            record = dict(microbatch=size, diagnostic_epochs=epochs, estimated_execution_bytes=int(estimate), allocator_bytes=allocator,
                          compiler_margin_bytes=256 * 1024**2, within_compiler_budget=estimate + 256 * 1024**2 <= allocator)
            report['compilations'].append(record)
            write(output, report)
            if not record['within_compiler_budget']:
                raise RuntimeError('Compilation exceeds diagnostic allocator budget')
            return executable

        baselines = {}
        for size in (400, 2000):
            trainer = trainer_for(size, 1)
            executable = compile_update(trainer, trained, size, 1)
            for name, state in states.items():
                result = executable(state)
                jax.block_until_ready(result)
                host = jax.device_get(result)
                if not all(bool(np.isfinite(np.asarray(x)).all()) for x in jax.tree.leaves(host)):
                    raise FloatingPointError('Nonfinite one-epoch diagnostic output')
                if size == 400:
                    baselines[name] = host
                else:
                    member = int(state.update_count) // member_updates
                    report['mathematical_update_validation']['states'][name] = one_step_comparison(host_before[name], baselines[name], host, member, production.max_grad_norm)
                del result, host
            del executable, trainer
            jax.clear_caches()
            gc.collect()
            write(output, report)
        report['mathematical_update_validation']['passed'] = all(row['passed'] for row in report['mathematical_update_validation']['states'].values())
        del baselines

        sample_trainer = trainer_for(400, 15)
        member = int(trained.update_count) // member_updates
        total = production.steps_per_update * 2
        sample_indices = jnp.arange(4096, dtype=jnp.int32) * (total - 1) // 4095

        @jax.jit
        def sample_rollout(current):
            policy = jax.tree.map(lambda x: x[member], current.policies)
            _, trajectory, _, _ = sample_trainer._rollout(current, member, policy)
            return trajectory.observations.reshape((total,) + env.obs_shape)[sample_indices]

        observations = sample_rollout(trained)
        jax.block_until_ready(observations)
        observation_sha = hashlib.sha256(np.asarray(observations).tobytes()).hexdigest()
        step_coverage = len(set((np.asarray(sample_indices) // (production.num_envs * 2)).tolist()))
        del sample_rollout, sample_trainer
        jax.clear_caches()
        gc.collect()

        @jax.jit
        def infer(actor, obs):
            return agent.policy({'actor': actor}, obs.astype(jnp.float32))

        def policy_logits(current):
            actor = jax.tree.map(lambda x: x[member], current.policies.actor_params)
            rows = []
            for start in range(0, 4096, 400):
                chunk = observations[start:start + 400]
                if chunk.shape[0] != 400:
                    chunk = jnp.concatenate((chunk, jnp.repeat(chunk[-1:], 400 - chunk.shape[0], axis=0)), axis=0)
                logits = infer(actor, chunk)
                jax.block_until_ready(logits)
                rows.append(np.asarray(logits))
            return np.concatenate(rows)[:4096]

        logits_by_size = {}
        for size in (400, 2000):
            trainer = trainer_for(size, 15)
            executable = compile_update(trainer, trained, size, 15)
            result = executable(trained)
            jax.block_until_ready(result)
            if not all(bool(np.isfinite(np.asarray(x)).all()) for x in jax.tree.leaves(jax.device_get(result))):
                raise FloatingPointError('Nonfinite full-update output')
            logits_by_size[size] = policy_logits(result[0])
            del result, executable, trainer
            jax.clear_caches()
            gc.collect()
        log_probs = {}
        for size, logits in logits_by_size.items():
            values = logits.astype(np.float64)
            values -= np.max(values, axis=-1, keepdims=True)
            values -= np.log(np.exp(values).sum(axis=-1, keepdims=True))
            log_probs[size] = values
        kl = np.sum(np.exp(log_probs[400]) * (log_probs[400] - log_probs[2000]), axis=-1)
        mean_kl, p99 = float(kl.mean()), float(np.quantile(kl, .99))
        disagreement = float(np.mean(np.argmax(logits_by_size[400], axis=-1) != np.argmax(logits_by_size[2000], axis=-1)))
        finite = bool(np.isfinite(kl).all())
        policy_pass = finite and mean_kl <= GATES['policy_mean_kl_max'] and p99 <= GATES['policy_p99_kl_max'] and disagreement <= GATES['greedy_disagreement_max']
        report['policy_distance_validation'] = dict(passed=policy_pass, mean_kl=mean_kl, p99_kl=p99,
            maximum_kl=float(kl.max()), greedy_disagreement=disagreement, finite=finite, observation_count=4096,
            full_update_epochs=15, inference_batch=400, observation_source='Uniform flattened samples of actual checkpoint120 training rollout, both seats',
            observation_sha256=observation_sha, rollout_time_steps_covered=step_coverage, kl_direction='baseline400 || candidate2000')
        unchanged = all(tree_digest(state) == input_digests[name] for name, state in states.items())
        report.update(status='complete', input_states_unchanged=unchanged,
                      overall_passed=report['mathematical_update_validation']['passed'] and policy_pass and unchanged)
        write(output, report)
        print(json.dumps({key: report[key] for key in ('status', 'overall_passed', 'policy_distance_validation')}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--protocol', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_001/protocol.json')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_001/checkpoints/update_000120.msgpack')
    p.add_argument('--continuation-evidence', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_unroll_001/benchmark.json')
    p.add_argument('--expected-peak-mib', type=int, default=6000)
    p.add_argument('--allocator-overhead-mib', type=int, default=768)
    p.add_argument('--check-inputs', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    for name in ('run_dir', 'protocol', 'checkpoint', 'continuation_evidence'):
        path = getattr(args, name).resolve()
        path.relative_to(ROOT)
        setattr(args, name, path)
    args.run_dir.relative_to(ROOT / 'outputs')
    if args.run_dir == ROOT / 'outputs' or args.expected_peak_mib < args.allocator_overhead_mib + 512:
        p.error('Use a dedicated output directory and sufficient allocator budget')
    protocol, effective, changes = verify(args)
    if args.check_inputs:
        print(json.dumps(dict(status='inputs_verified', reviewed_execution_changes=len(changes), gates=GATES)))
        return
    if args.worker:
        try:
            worker(args, protocol, effective, changes)
        except BaseException as exc:
            write(args.run_dir / 'failure.json', dict(status='failed', error=f'{type(exc).__name__}: {exc}'))
            raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        p.error('Use a fresh diagnostic directory')
    from scripts.gpu2_monitor import run_monitored
    command = [str(Path(__file__).resolve()), str(args.run_dir), '--protocol', str(args.protocol), '--checkpoint', str(args.checkpoint),
               '--continuation-evidence', str(args.continuation_evidence), '--expected-peak-mib', str(args.expected_peak_mib),
               '--allocator-overhead-mib', str(args.allocator_overhead_mib), '--worker']
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_monitored(args.run_dir / 'launches' / stamp, command, args.expected_peak_mib, python=ROOT / 'envs/hsp-gpu/bin/python')


if __name__ == '__main__':
    main()
