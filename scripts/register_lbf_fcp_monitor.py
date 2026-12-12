"""Register FCP workers after the frozen Overcooked experiment has exited.

Only two executable names are added to pending GPU-memory reservations. The
budget formula, admission lock, allocation limits and runtime checks stay exact.
The edit is staged here so no active Overcooked seed changes its frozen source.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_hsp_ego import atomic_json
from scripts.run_overcooked_ego_suite import validate_completed
from scripts.run_fcp_scene_pipeline import process_identity

OLD_HASH = 'ce9061bd6f5aee84d12d393538b48e8de6d57971fe21c5450c028bb4c1bde562'
NEW_HASH = '5fdf469cd8b99ae328c323c1c50b003e39eb7f35c3accd963a00d40250395ab7'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def revised_monitor(data):
    if sha(data) != OLD_HASH:
        raise ValueError('Monitor has changed; review the registration again')
    text = data.decode()
    before = '    lbf_ego_script = str(ROOT / "scripts/run_lbf_hsp_ego.py").encode()\n'
    after = before + ('    lbf_fcp_population_script = str(ROOT / "scripts/run_lbf_fcp_population.py").encode()\n'
                      '    lbf_fcp_ego_script = str(ROOT / "scripts/run_lbf_fcp_ego.py").encode()\n')
    old = '                                             lbf_crossplay_script, lbf_ego_script)):'
    new = ('                                             lbf_crossplay_script, lbf_ego_script,\n'
           '                                             lbf_fcp_population_script, lbf_fcp_ego_script)):')
    if text.count(before) != 1 or text.count(old) != 1:
        raise ValueError('Expected reservation entries are not unique')
    result = text.replace(before, after).replace(old, new).encode()
    if sha(result) != NEW_HASH:
        raise ValueError('Registration differs from the reviewed exact change')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--report-manifest', type=Path, required=True)
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    for key in ('run_dir', 'suite', 'report_manifest'):
        path = (ROOT / getattr(args, key)).resolve()
        path.relative_to(ROOT)
        setattr(args, key, path)
    monitor = ROOT / 'scripts/gpu2_monitor.py'
    old = monitor.read_bytes()
    new = revised_monitor(old)
    if args.check_inputs:
        print(json.dumps(dict(status='registration_verified', old_sha256=OLD_HASH, new_sha256=NEW_HASH)))
        return
    status = json.loads((args.suite / 'status.json').read_text())
    if (status.get('status') != 'complete' or status.get('completed_seeds') != [1, 2, 3]
            or process_identity(status['controller_pid']) is not None):
        raise RuntimeError('Wait for the three-seed Overcooked suite to finish and exit')
    frozen = json.loads((args.suite / 'protocol.json').read_text())
    for seed in (1, 2, 3):
        validate_completed(args.suite / f'seed_{seed}', frozen['protocols'][str(seed)]['protocol'])
    report = json.loads(args.report_manifest.read_text())
    if (report.get('status') != 'complete' or report.get('complete_seeds') != [1, 2, 3]
            or report.get('preview') is not False or report.get('final_report_ready') is not True):
        raise ValueError('A complete three-seed figure report is required first')
    for path, expected in report['artifact_sha256'].items():
        path = (args.report_manifest.parent / path).resolve()
        path.relative_to(ROOT)
        if sha(path.read_bytes()) != expected:
            raise ValueError('Figure/report artifacts changed')
    from scripts.gpu2_monitor import snapshot, belongs_to_project, budget_ledger_lock
    with (ROOT / 'outputs/.gpu2.lock').open('a') as launch_lock:
        fcntl.flock(launch_lock, fcntl.LOCK_EX)
        with budget_ledger_lock():
            gpu = snapshot()
            if any(belongs_to_project(pid, item['executable']) for pid, item in gpu['compute_processes'].items()):
                raise RuntimeError('A project GPU job is still active; do not change its monitor source')
            if monitor.read_bytes() != old:
                raise ValueError('Monitor changed during validation')
            args.run_dir.mkdir(parents=True, exist_ok=False)
            temporary = args.run_dir / 'gpu2_monitor.py.pending'
            temporary.write_bytes(new)
            temporary.chmod(monitor.stat().st_mode)
            temporary.replace(monitor)
            atomic_json(args.run_dir / 'status.json', dict(status='complete',
                registered_workers=['scripts/run_lbf_fcp_population.py', 'scripts/run_lbf_fcp_ego.py'],
                old_sha256=OLD_HASH, new_sha256=NEW_HASH,
                budget_logic_changed=False, finished_at=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
