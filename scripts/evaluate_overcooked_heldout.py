"""Evaluate frozen recurrent ego on independent learned partners using GPU 2."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.population_manifest import project_path, sha256, validate_pool
from hsp_gpu.evaluation_protocol import learned_evaluation_records, validate_split_lineage
from scripts.run_hsp_ego import atomic_json


def lineage_records(pool):
    records = []
    for entry in pool['teammates']:
        metadata = json.loads(project_path(entry['metadata_path']).read_text())
        provenance = metadata.get('provenance', {})
        # Population checkpoints carry a stable protocol hash shared by all
        # versions/segments. Legacy biased policies retain their original run.
        source = provenance.get('protocol_sha256')
        if source is None:
            path = project_path(entry['model_path'])
            source = next((str(p) for p in path.parents if (p/'protocol.json').exists()), str(path.parent))
        member = entry.get('member_id', entry['seed'])
        identifier = f"{source}:{member}:{entry.get('checkpoint_tag', 'selected')}"
        records.append(dict(partner_id=identifier, kind='learned', source_run_id=source,
                            source_member_id=member, payload_sha256=entry['payload_sha256'],
                            model_path=entry['model_path']))
    return records


def validate_heldout_self_play(pool):
    """Require the declared six independent, completed self-play final policies."""
    entries = pool.get('teammates', [])
    if (pool.get('purpose') != 'heldout_self_play' or pool.get('method') != 'fcp'
            or pool.get('count') != 6 or len(entries) != 6):
        raise ValueError('Held-out evaluation requires six independent self-play final policies')
    if (len({entry['member_seed'] for entry in entries}) != 6
            or len({entry['member_id'] for entry in entries}) != 6):
        raise ValueError('Held-out self-play policies must have distinct training members and seeds')
    for entry in entries:
        metadata = json.loads(project_path(entry['metadata_path']).read_text())
        provenance = metadata.get('provenance', {})
        steps = provenance.get('environment_steps')
        if (entry.get('method') != 'fcp' or entry.get('checkpoint_tag') != 'final'
                or provenance.get('purpose') != 'heldout_self_play'
                or provenance.get('shared_policy_both_seats') is not True
                or type(steps) is not int or steps < 10_000_000):
            raise ValueError('Held-out partner must be a completed >=10M-step self-play final policy')


def build_protocol(args):
    metadata_path = Path(str(args.ego)+'.json')
    metadata = json.loads(metadata_path.read_text())
    if metadata['payload_sha256'] != sha256(args.ego):
        raise ValueError('Ego export checksum mismatch')
    effective = metadata['provenance']['configuration']
    configuration = effective['configuration']
    if configuration['stage'] == 'response_on_heldout_partner':
        raise ValueError('A response model is not a baseline generalization result')
    training_path = project_path(configuration['selected_pool'])
    if effective['input_sha256'][str(training_path)] != sha256(training_path):
        raise ValueError('Training pool differs from ego provenance')
    training = json.loads(training_path.read_text())
    for entry in training['teammates']:
        for field, checksum in (('model_path', 'payload_sha256'), ('metadata_path', 'metadata_sha256')):
            path = project_path(entry[field])
            actual = sha256(path)
            if actual != entry[checksum] or actual != effective['input_sha256'].get(str(path)):
                raise ValueError('Training partner bytes differ from frozen ego provenance')
    frozen = validate_pool(args.pool)
    validate_heldout_self_play(frozen['pool'])
    train_records, test_records = lineage_records(training), lineage_records(frozen['pool'])
    separation = validate_split_lineage(train_records, [], test_records)
    source_paths = [*sorted((ROOT/'hsp_gpu').glob('*.py')), Path(__file__).resolve(),
                    ROOT/'scripts/gpu2_monitor.py', ROOT/'scripts/run_nest_experiment1.py']
    return dict(format='overcooked-heldout-learned-protocol-v1', ego=str(args.ego),
                ego_sha256=sha256(args.ego), ego_metadata_sha256=sha256(metadata_path),
                pool=str(args.pool), partner_seeds=frozen['partner_seeds'], partners=frozen['partners'],
                input_sha256=frozen['input_sha256'], test_partner_lineages=test_records,
                split_checks=separation, evaluation_seed=args.seed,
                execution_configuration={"execution": configuration.get("execution", {})},
                episodes_per_placement=args.episodes_per_placement,
                source_sha256={str(p):sha256(p) for p in source_paths})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ego', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=30001)
    parser.add_argument('--episodes-per-placement', type=int, default=100)
    parser.add_argument('--expected-peak-mib', type=int, default=1536)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args=parser.parse_args()
    for name in ('output','ego','pool'):
        setattr(args,name,project_path(getattr(args,name)))
    args.output.relative_to(ROOT/'outputs')
    if args.output==ROOT/'outputs' or args.episodes_per_placement<100:
        parser.error('Use a dedicated output directory and at least 100 episodes per seat')
    protocol=build_protocol(args)
    if args.check_inputs:
        print(json.dumps({'status':'inputs_verified','split_checks':protocol['split_checks']}));return
    if not args.worker:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError('Use a fresh evaluation output directory')
        atomic_json(args.output/'protocol.json',protocol)
        from scripts.gpu2_monitor import run_monitored
        command=[str(Path(__file__).resolve()),str(args.output),'--ego',str(args.ego),'--pool',str(args.pool),
                 '--seed',str(args.seed),'--episodes-per-placement',str(args.episodes_per_placement),
                 '--expected-peak-mib',str(args.expected_peak_mib),'--worker']
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        run_monitored(args.output/'launches'/stamp,command,args.expected_peak_mib,
                      python=ROOT/'envs/hsp-gpu/bin/python')
        return
    if json.loads((args.output/'protocol.json').read_text())!=protocol:
        raise ValueError('Held-out evaluation inputs or sources changed after admission')
    from hsp_gpu.execution import configure_execution, execution_provenance
    flags=configure_execution(protocol['execution_configuration'])
    from scripts.run_nest_experiment1 import initialize_gpu
    jax,gpu=initialize_gpu(allocator_overhead_mib=768)
    atomic_json(args.output/'execution.json',execution_provenance(protocol['execution_configuration'],flags))
    import jax.numpy as jnp
    from flax import serialization
    from hsp_gpu.ego_checkpoints import load_agent
    from hsp_gpu.checkpoints import load_agent as load_partner
    from hsp_gpu.ego_evaluation import evaluate_ego
    from hsp_gpu.ego_runner import evaluation_by_seat
    with jax.default_device(jax.devices('gpu')[0]):
        ego,params,_=load_agent(args.ego)
        partner,template,_=load_partner(protocol['partners'][0]['path'])
        actors=[serialization.from_bytes(template,Path(entry['path']).read_bytes())['actor'] for entry in protocol['partners']]
        pool=jax.tree.map(lambda *values:jnp.stack(values),*actors)
        result=evaluate_ego(ego,params,partner,pool,protocol['partner_seeds'],seed=args.seed,
                            episodes_per_placement=args.episodes_per_placement)
        result.update(purpose='heldout_self_play_test',training_partner_evaluation=False,
                      partner_lineages=protocol['test_partner_lineages'],split_checks=protocol['split_checks'],
                      by_ego_physical_player=evaluation_by_seat(result),ego_export_sha256=protocol['ego_sha256'],gpu=gpu,
                      interpretation='Evaluation on independently trained self-play final policies; not evidence for all unseen strategies.')
        result['normalization_records'] = learned_evaluation_records(result, protocol['partners'])
        atomic_json(args.output/'evaluation.json',result)
        atomic_json(args.output/'status.json',dict(status='complete',episodes=result['evaluated_episodes']))
        print(json.dumps({k:result[k] for k in ('evaluated_episodes','task_return_mean','delivery_success_rate')}))


if __name__=='__main__':
    main()
