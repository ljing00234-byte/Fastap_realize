"""Finish the frozen Overcooked suite, export figures, then admit LBF jobs.

This controller performs file checks and orchestration only. Every numerical
LBF operation runs through its existing GPU monitor in a separate process.
The upstream Overcooked controller is never restarted, altered, or stopped.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hsp_ego import atomic_json
from scripts.run_overcooked_ego_suite import validate_completed
from scripts.gpu2_monitor import guarded_worker_command


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def project_path(path):
    result = (ROOT / path).resolve()
    result.relative_to(ROOT)
    return result


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_identity(pid):
    """Use Linux start ticks as well as PID to reject a recycled PID."""
    try:
        stat = (Path('/proc') / str(pid) / 'stat').read_text()
        fields = stat[stat.rindex(')') + 2:].split()
        if fields[0] == 'Z':
            return None
        return dict(pid=pid, start_ticks=int(fields[19]))
    except FileNotFoundError:
        return None


def frozen_inputs(spec_path, source_overrides=None):
    source_overrides = source_overrides or {}
    spec = read(spec_path)
    if spec.get('format') != 'fcp-scene-pipeline-v1':
        raise ValueError('Unsupported scene-pipeline protocol')
    suite = project_path(spec['upstream_suite'])
    protocol = read(suite / 'protocol.json')
    if protocol.get('method') != 'fcp' or protocol.get('seeds') != [1, 2, 3]:
        raise ValueError('The upstream must be the three-seed FCP Overcooked suite')
    allowed = {
        'scripts/export_fcp_ego_report.py',
        'scripts/run_lbf_fcp_population.py',
        'scripts/run_lbf_fcp_ego.py',
        'scripts/run_lbf_fcp_ego_suite.py',
        'scripts/register_lbf_fcp_monitor.py',
    }
    stages = spec['stages']
    if not stages or stages[0]['name'] != 'overcooked_figures':
        raise ValueError('Overcooked figures must precede every LBF stage')
    names = [stage['name'] for stage in stages]
    if len(set(names)) != len(names):
        raise ValueError('Stage names must be unique')
    for stage in stages:
        if stage['script'] not in allowed or stage['environment'] not in ('hsp', 'lbf'):
            raise ValueError('Only the explicit figure exporter and monitored LBF launchers are allowed')
        if '--worker' in stage['arguments']:
            raise ValueError('Do not bypass the GPU monitor')
        project_path(stage['status_file'])
        for path in stage.get('required_files', []):
            project_path(path)
    paths = {Path(__file__).resolve(), spec_path, suite / 'protocol.json',
             ROOT / 'scripts/run_overcooked_ego_suite.py'}
    paths.update(project_path(path) for path in spec['frozen_files'])
    paths.update(project_path(stage['script']) for stage in stages)
    for pattern in spec['frozen_globs']:
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise ValueError(f'Input pattern matched no files: {pattern}')
        paths.update(path.resolve() for path in matches if path.is_file())
    for seed in (1, 2, 3):
        source = protocol['protocols'][str(seed)]['protocol']
        for field in ('source_sha256', 'input_sha256'):
            for path, expected in source[field].items():
                path = project_path(path)
                if digest(path) != source_overrides.get(str(path), expected):
                    raise ValueError(f'Frozen Overcooked input changed: {path}')
                paths.add(path)
    return dict(specification=spec, sha256={str(path): digest(path) for path in sorted(paths)})


def upstream_ready(suite, expected_identity):
    status = read(suite / 'status.json')
    state = status.get('status')
    if state in ('failed', 'interrupted'):
        raise RuntimeError(f'Overcooked suite stopped: {state}: {status.get("error")}')
    if state == 'complete':
        if status.get('completed_seeds') != [1, 2, 3]:
            raise ValueError('Overcooked completion omits a seed')
        protocol = read(suite / 'protocol.json')
        results = {str(seed): validate_completed(suite / f'seed_{seed}',
                   protocol['protocols'][str(seed)]['protocol']) for seed in (1, 2, 3)}
        # The status is written immediately before controller exit. Do not
        # overlap even this short finalization window with the following job.
        if expected_identity is not None and process_identity(status['controller_pid']) == expected_identity:
            return None
        return results
    identity = process_identity(status.get('controller_pid'))
    if identity is None or identity != expected_identity:
        raise RuntimeError('The expected upstream controller is no longer alive; no LBF job was started')
    return None


def stage_result(stage):
    result = read(project_path(stage['status_file']))
    for key, expected in stage['required_status'].items():
        if result.get(key) != expected:
            raise ValueError(f'{stage["name"]} failed its completion condition: {key}')
    files = {path: digest(project_path(path)) for path in stage.get('required_files', [])}
    if stage['name'] == 'overcooked_figures':
        if (result.get('complete_seeds') != [1, 2, 3] or result.get('preview') is not False
                or result.get('final_report_ready') is not True):
            raise ValueError('Only complete three-seed figures can release the LBF queue')
        for path, expected in result['artifact_sha256'].items():
            artifact = project_path(project_path(stage['status_file']).parent / path)
            if digest(artifact) != expected:
                raise ValueError('A figure/report artifact is missing or changed')
    return dict(status='complete', finished_at=now(), status_sha256=digest(project_path(stage['status_file'])),
                required_file_sha256=files)


def child_environment(kind):
    # Capture in memory only; never print the environment or shell credentials.
    raw = subprocess.check_output(['bash', '-c', f'source scripts/{kind}-env.sh\nenv -0'], cwd=ROOT)
    env = dict(item.decode().split('=', 1) for item in raw.split(b'\0') if item)
    for key in ('TMPDIR', 'XDG_CACHE_HOME', 'CUDA_CACHE_PATH', 'MPLCONFIGDIR'):
        project_path(env[key])
    return env


def stop_child(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=10)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'Received signal {signum}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/fcp_scene_pipeline.json')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    run, config = project_path(args.run_dir), project_path(args.config)
    run.relative_to(ROOT / 'outputs')
    if run == ROOT / 'outputs':
        parser.error('Use a dedicated output directory')
    frozen = frozen_inputs(config)
    if args.check_inputs:
        print(json.dumps(dict(status='inputs_verified', stages=[s['name'] for s in frozen['specification']['stages']],
                              frozen_file_count=len(frozen['sha256']))))
        return
    if os.environ.get('FASTAP_ROOT') != str(ROOT):
        raise RuntimeError('Source scripts/hsp-env.sh before starting this controller')
    suite = project_path(frozen['specification']['upstream_suite'])
    upstream = read(suite / 'status.json')
    identity = process_identity(upstream['controller_pid'])
    lock_path = ROOT / 'outputs' / ('.fcp-scene-' + hashlib.sha256(str(suite).encode()).hexdigest()[:16] + '.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run.mkdir(parents=True, exist_ok=False)
        atomic_json(run / 'protocol.json', frozen)
        status = dict(status='waiting_for_overcooked', controller_pid=os.getpid(), started_at=now(),
                      upstream_suite=str(suite), upstream_process_identity=identity, completed_stages=[], results={})
        atomic_json(run / 'status.json', status)
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        child = None
        source_overrides = {}
        try:
            while True:
                result = upstream_ready(suite, identity)
                if result is not None:
                    status['overcooked_results'] = result
                    break
                status['last_check_at'] = now()
                atomic_json(run / 'status.json', status)
                time.sleep(30)
            for stage in frozen['specification']['stages']:
                if frozen_inputs(config, source_overrides) != frozen:
                    raise ValueError('Pipeline sources or settings changed while waiting')
                if shutil.disk_usage(ROOT).free < 5 * 1024**3:
                    raise RuntimeError('Insufficient project-disk headroom for the next stage')
                env = child_environment(stage['environment'])
                python = ROOT / ('envs/hsp-gpu/bin/python' if stage['environment'] == 'hsp' else 'envs/jaxaht/bin/python')
                command = ['-u', '-B', str(project_path(stage['script'])), *stage['arguments']]
                status.update(status='running', active_stage=stage['name'], active_started_at=now())
                atomic_json(run / 'status.json', status)
                with (run / f'{stage["name"]}.log').open('x') as log:
                    child = subprocess.Popen(guarded_worker_command(python, command), cwd=ROOT, env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    status['active_pid'] = child.pid
                    atomic_json(run / 'status.json', status)
                    returncode = child.wait()
                status['last_returncode'] = returncode
                if returncode:
                    raise RuntimeError(f'{stage["name"]} exited with {returncode}; later stages remain unstarted')
                status['results'][stage['name']] = stage_result(stage)
                # An explicitly reviewed reservation registration is the only
                # source change admitted after Overcooked has fully exited.
                for path, change in stage.get('approved_source_updates', {}).items():
                    path = str(project_path(path))
                    if (stage['script'] != 'scripts/register_lbf_fcp_monitor.py'
                            or path != str(ROOT / 'scripts/gpu2_monitor.py')
                            or frozen['sha256'][path] != change['before']
                            or digest(path) != change['after']):
                        raise ValueError('Unexpected runtime source change')
                    source_overrides[path] = change['after']
                    frozen['sha256'][path] = change['after']
                if source_overrides:
                    atomic_json(run / 'runtime_protocol.json', frozen)
                if frozen_inputs(config, source_overrides) != frozen:
                    raise ValueError('Pipeline sources or settings changed during a stage')
                status['completed_stages'].append(stage['name'])
                status.update(active_stage=None, active_pid=None)
                atomic_json(run / 'status.json', status)
                child = None
            status.update(status='complete', finished_at=now())
        except BaseException as exc:
            stop_child(child)
            status.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                          error=f'{type(exc).__name__}: {exc}', finished_at=now())
            raise
        finally:
            atomic_json(run / 'status.json', status)


if __name__ == '__main__':
    main()
