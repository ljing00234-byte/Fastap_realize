"""Run the frozen Overcooked ego seeds sequentially through the GPU 2 monitor.

This controller imports no simulator or GPU framework. Each seed retains its
complete configured PPO budget and performs final and validation-selected
training-partner evaluation before the next seed is admitted.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hsp_ego import atomic_json, build_protocol
from scripts.gpu2_monitor import guarded_worker_command

PYTHON = ROOT / 'envs/hsp-gpu/bin/python'
LAUNCHER = ROOT / 'scripts/run_hsp_ego.py'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_path(path):
    path = Path(path)
    result = (path if path.is_absolute() else ROOT / path).resolve()
    result.relative_to(ROOT)
    return result


def build_suite(method, seeds, profile_run, expected_peak):
    if method not in ('fcp', 'mep', 'hsp'):
        raise ValueError('Use one configured Overcooked baseline method')
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in (1, 2, 3) for seed in seeds):
        raise ValueError('Use distinct configured ego seeds from 1, 2, 3')
    if expected_peak < 1024:
        raise ValueError('The monitored worker needs its allocator and CUDA context budget')
    protocols, settings = {}, None
    for seed in seeds:
        config = ROOT / f'configs/overcooked_rebuild/ego_{method}_300_seed{seed}.json'
        protocol = build_protocol(config)
        cfg = protocol['configuration']
        shared = deepcopy(cfg)
        if shared.pop('seed') != seed:
            raise ValueError('Configuration seed differs from requested ego seed')
        if settings is not None and shared != settings:
            raise ValueError('Ego configurations must differ only in their training seed')
        settings = shared
        pool = read(project_path(cfg['selected_pool']))
        if pool.get('method') != method or pool.get('count') != 36 or pool.get('purpose') != 'training_pool':
            raise ValueError('Expected the matching frozen 36-checkpoint training pool')
        ppo = cfg['ppo']
        if (cfg['total_environment_steps'] != 100_000_000
                or (ppo['num_envs'], ppo['rollout_length'], ppo['update_epochs'], ppo['num_minibatches']) != (300, 400, 15, 1)
                or cfg['budget_rounding'] != 'floor_full_rollouts'
                or cfg['validation']['interval_updates'] <= 0
                or cfg['final_eval_episodes_per_placement'] < 100):
            raise ValueError('Retain the configured complete 300-environment PPO and evaluation protocol')
        protocols[str(seed)] = dict(config=str(config), protocol=protocol)
    # The profile uses seed 1 even when the explicitly requested subset starts
    # with another seed; only shape-independent RNG initialization may differ.
    reference = build_protocol(ROOT / f'configs/overcooked_rebuild/ego_{method}_300_seed1.json')
    reference_settings = deepcopy(reference['configuration'])
    reference_settings.pop('seed')
    if reference_settings != settings:
        raise ValueError('Profile configuration differs from the suite execution shape')
    profile_run = project_path(profile_run)
    profile = read(profile_run / 'memory_profile.json')
    status = read(profile_run / 'status.json')
    if (status.get('status') != 'profile_complete' or status.get('within_compiler_budget') is not True
            or profile.get('within_compiler_budget') is not True
            or profile.get('executed_training_updates') != 0
            or profile.get('expected_process_peak_mib') != expected_peak
            or read(profile_run / 'protocol.json') != reference):
        raise ValueError('A matching completed compiler-memory profile is required')
    return dict(format='overcooked-ego-sequential-suite-v1', method=method, seeds=list(seeds),
                controller_source_sha256=sha256(__file__), protocols=protocols,
                expected_worker_peak_mib=expected_peak, physical_gpu_index=2,
                profile_run=str(profile_run),
                profile_sha256={str(profile_run / name): sha256(profile_run / name)
                                for name in ('protocol.json', 'memory_profile.json', 'status.json')},
                target_updates_per_seed=833, actual_environment_steps_per_seed=99_960_000,
                requested_environment_steps_per_seed=100_000_000,
                total_actual_environment_steps=99_960_000 * len(seeds),
                admission='Each child rechecks GPU identity and the existing shared budget. Compiler estimates do not verify runtime peaks.')


def validate_evaluation(path, protocol, *, purpose, target_steps):
    report = read(path)
    cfg = protocol['configuration']
    count = cfg['final_eval_episodes_per_placement']
    if (report.get('format') != 'hsp-gpu-recurrent-ego-evaluation-v1'
            or report.get('purpose') != purpose or report.get('seed') != cfg['evaluation_seed']
            or report.get('episodes_per_placement') != count
            or report.get('partner_seeds') != protocol['partner_seeds']):
        raise ValueError(f'Incomplete or mismatched final evaluation: {path}')
    steps = report.get('training_environment_steps')
    if type(steps) is not int or not 0 <= steps <= target_steps:
        raise ValueError('Invalid evaluated-model training step count')
    if purpose == 'final_state_test' and steps != target_steps:
        raise ValueError('Final-state evaluation does not use the completed training endpoint')
    partners = report.get('partners', [])
    if [item.get('seed') for item in partners] != protocol['partner_seeds']:
        raise ValueError('Final evaluation omits or duplicates a frozen partner')
    for partner in partners:
        placements = list(partner.get('placements', {}).values())
        if len(placements) != 2 or {item.get('ego_physical_player') for item in placements} != {0, 1}:
            raise ValueError('Final evaluation must include both physical ego seats')
        for placement in placements:
            values = placement.get('task_returns', [])
            if (placement.get('episodes') != count or len(values) != count
                    or placement.get('all_complete_episodes') is not True
                    or placement.get('all_finite') is not True
                    or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values)):
                raise ValueError('Final evaluation has incomplete or nonfinite episodes')
    export = report['ego_export']
    if (sha256(project_path(export['path'])) != export['payload_sha256']
            or sha256(project_path(export['metadata_path'])) != export['metadata_sha256']):
        raise ValueError('Evaluated ego export changed')
    return dict(path=str(path), sha256=sha256(path), episodes=2 * count * len(partners),
                task_return_mean=report.get('task_return_mean'),
                delivery_success_rate=report.get('delivery_success_rate'))


def validate_completed(run, protocol):
    status = read(run / 'status.json')
    target = 99_960_000
    if (status.get('status') != 'complete' or status.get('action') != 'train'
            or status.get('target_complete') is not True
            or status.get('environment_steps') != target
            or status.get('executable_target_environment_steps') != target
            or read(run / 'latest_checkpoint.json').get('update') != 833):
        raise ValueError('Ego worker exited without completing its full training budget')
    if read(run / 'protocol.json') != protocol:
        raise ValueError('Completed ego protocol differs from the frozen suite input')
    checks = read(run / 'validation.json')
    if any(checks.get(key) is not True for key in ('all_state_arrays_on_gpu', 'frozen_partner_unchanged',
                                                 'ego_parameters_changed', 'checkpoint_roundtrip', 'export_roundtrip')):
        raise ValueError('Completed ego did not pass its state/export integrity checks')
    return dict(status='complete', environment_steps=target, run_dir=str(run),
                final_evaluation=validate_evaluation(run / 'evaluation.json', protocol,
                    purpose='final_state_test', target_steps=target),
                selected_evaluation=validate_evaluation(run / 'evaluation_best.json', protocol,
                    purpose='validation_selected_model_test', target_steps=target),
                convergence_verified=False, training_partner_evaluation_is_generalization=False)


def stop_owned_monitor(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()  # Its existing monitor terminates only its own GPU worker.
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=10)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'Received signal {signum}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite_dir', type=Path)
    parser.add_argument('--method', choices=('fcp', 'mep', 'hsp'), default='fcp')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    parser.add_argument('--profile-run', required=True, type=Path)
    parser.add_argument('--expected-peak-mib', type=int, default=3000)
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    run = project_path(args.suite_dir)
    run.relative_to(ROOT / 'outputs')
    if run == ROOT / 'outputs':
        parser.error('Use a dedicated new suite output directory')
    frozen = build_suite(args.method, args.seeds, args.profile_run, args.expected_peak_mib)
    if args.check_inputs:
        print(json.dumps(dict(status='inputs_verified', method=args.method, seeds=args.seeds,
                             actual_environment_steps_per_seed=99_960_000,
                             total_actual_environment_steps=frozen['total_actual_environment_steps'])))
        return
    if os.environ.get('FASTAP_ROOT') != str(ROOT) or not PYTHON.is_file():
        raise RuntimeError('Source scripts/hsp-env.sh before launching the suite')
    run.mkdir(parents=True, exist_ok=False)
    atomic_json(run / 'protocol.json', frozen)
    record = dict(status='launching', controller_pid=os.getpid(), method=args.method,
                  seeds=args.seeds, started_at=now(), active_seed=None, completed_seeds=[], results={},
                  actual_environment_steps_per_seed=99_960_000,
                  parent_death_guard_for_each_monitor='SIGTERM')
    atomic_json(run / 'status.json', record)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    child = None
    try:
        for seed in args.seeds:
            if sha256(__file__) != frozen['controller_source_sha256']:
                raise ValueError('Suite controller changed after inputs were frozen')
            if build_suite(args.method, args.seeds, args.profile_run, args.expected_peak_mib) != frozen:
                raise ValueError('Suite sources, configurations, profile, or frozen partner inputs changed')
            seed_run = run / f'seed_{seed}'
            config = frozen['protocols'][str(seed)]['config']
            arguments = ['-u', '-B', str(LAUNCHER), str(seed_run), '--config', config,
                         '--action', 'train', '--expected-peak-mib', str(args.expected_peak_mib)]
            record.update(status='running', active_seed=seed, active_run=str(seed_run),
                          active_log=str(run / f'seed_{seed}.log'), active_seed_started_at=now(),
                          active_command=[str(PYTHON), *arguments])
            atomic_json(run / 'status.json', record)
            with (run / f'seed_{seed}.log').open('x') as log:
                child = subprocess.Popen(guarded_worker_command(PYTHON, arguments), cwd=ROOT,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                record['active_monitored_launcher_pid'] = child.pid
                atomic_json(run / 'status.json', record)
                returncode = child.wait()
            record['last_returncode'] = returncode
            if returncode:
                raise RuntimeError(f'Ego seed {seed} monitor exited with status {returncode}; later seeds remain unstarted')
            completed = validate_completed(seed_run, frozen['protocols'][str(seed)]['protocol'])
            completed['finished_at'] = now()
            record['results'][str(seed)] = completed
            record['completed_seeds'].append(seed)
            record.update(active_seed=None, active_monitored_launcher_pid=None)
            atomic_json(run / 'status.json', record)
            child = None
        record.update(status='complete', finished_at=now(),
                      completed_environment_steps=99_960_000 * len(args.seeds))
    except BaseException as exc:
        stop_owned_monitor(child)
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=f'{type(exc).__name__}: {exc}', finished_at=now())
        raise
    finally:
        atomic_json(run / 'status.json', record)
    print(json.dumps(dict(status='complete', seeds=args.seeds, suite_dir=str(run))))


if __name__ == '__main__':
    main()
