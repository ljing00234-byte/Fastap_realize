"""Publish verified generated pools and isolated empirical response configs.

No policy is loaded and no simulator is imported. Existing output pools and
configs are never overwritten, preserving frozen-input provenance.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.population_manifest import compose_hsp_pool, project_path, validate_pool, write_pool


def complete_pool(run):
    run = project_path(run)
    status = json.loads((run / 'status.json').read_text())
    if status.get('status') != 'complete' or status.get('target_complete') is not True:
        raise ValueError(f'Population training is incomplete: {run}')
    source = project_path(status['selected_pool'])
    return source, validate_pool(source)['pool']


def publish(source, pool, destination, *, purpose=None):
    if destination.exists():
        raise ValueError(f'Refusing to overwrite frozen manifest: {destination}')
    return write_pool(destination, pool['teammates'], method=pool['method'], sources=[source],
                      selection=pool.get('selection'), purpose=purpose or pool.get('purpose', 'training_pool'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mep-run', type=Path)
    p.add_argument('--fcp-run', type=Path)
    p.add_argument('--heldout-run', type=Path)
    p.add_argument('--response-mode', choices=('300', '64_fallback'), default='300')
    args = p.parse_args()
    if not any((args.mep_run, args.fcp_run, args.heldout_run)):
        p.error('Provide at least one completed population run')
    out = ROOT / 'outputs/overcooked_rebuild/pools'
    prepared = []
    for method, run in (('mep', args.mep_run), ('fcp', args.fcp_run)):
        if run is None:
            continue
        source, pool = complete_pool(run)
        if pool['method'] != method or pool['count'] != 36 or pool.get('purpose') != 'training_pool':
            raise ValueError(f'Expected completed {method} training pool with 36 entries')
        destination = out / f'{method}36.json'
        if method == 'mep' and (out / 'hsp36.json').exists():
            raise ValueError('HSP pool already exists; do not overwrite its MEP source')
        publish(source, pool, destination)
        prepared.append(str(destination))
        if method == 'mep':
            cfg = json.loads((ROOT / 'configs/overcooked_rebuild/experiment.json').read_text())
            compose_hsp_pool(ROOT / cfg['reused_biased_pool'], destination, out / 'hsp36.json')
            prepared.append(str(out / 'hsp36.json'))
    if args.heldout_run:
        source, pool = complete_pool(args.heldout_run)
        if pool.get('purpose') != 'heldout_self_play' or pool['count'] != 6:
            raise ValueError('Expected six independently generated held-out self-play final policies')
        destination = out / 'heldout_sp6.json'
        publish(source, pool, destination)
        prepared.append(str(destination))
        base = json.loads((ROOT / f'configs/overcooked_rebuild/ego_fcp_{args.response_mode}_seed1.json').read_text())
        for entry in pool['teammates']:
            member = entry['member_id']
            response_pool = out / f'response_sp_{member:02d}.json'
            config_path = ROOT / f'outputs/overcooked_rebuild/response_configs/sp_{member:02d}.json'
            if config_path.exists() or response_pool.exists():
                raise ValueError('Response inputs already exist; use frozen existing configurations')
            write_pool(response_pool, [entry], method='fcp', sources=[destination], purpose='response_reference')
            cfg = deepcopy(base)
            batch = cfg['ppo']['num_envs'] * cfg['ppo']['rollout_length']
            cfg.update(stage='response_on_heldout_partner', partner_count=1,
                       selected_pool=str(response_pool.relative_to(ROOT)),
                       total_environment_steps=((10_000_000 + batch - 1) // batch) * batch,
                       scope='Empirical response to one held-out partner; never used as a baseline ego or optimality proof.')
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(json.dumps(cfg, indent=2) + '\n')
            prepared.append(str(config_path))
    print(json.dumps({'prepared': prepared, 'training_launched': False}))


if __name__ == '__main__':
    main()
