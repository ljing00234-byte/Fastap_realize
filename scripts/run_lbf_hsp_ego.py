"""Monitored LBF HSP recurrent ego; unchanged PPO with game-specific interfaces.

The preflight uses the formal configuration and continues in the same process.
Only compilation is reused; partner parameters remain frozen throughout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_lbf_hsp_population import local, read_json, file_hash, validate_entry
from scripts.run_lbf_hsp import write_json


def build_protocol(config_path):
    """Validate immutable inputs on the host without initializing a game."""
    cfg = read_json(config_path)
    if (cfg['implementation'] != 'lbf-hsp-ego-rnn-v1' or cfg['partner_count'] != 18
            or cfg['partner_sampling'] != 'uniform_per_episode'
            or cfg['partner_action_selection'] != 'stochastic' or cfg['ego_policy_id'] != -1):
        raise ValueError('Unsupported LBF HSP ego protocol')
    stride = cfg['ppo']['num_envs'] * cfg['ppo']['rollout_length']
    if (cfg['total_environment_steps'] <= 0 or cfg['total_environment_steps'] % stride
            or cfg['checkpoint_interval'] < 1 or cfg['preflight_updates'] < 1
            or cfg['ppo']['rollout_length'] % cfg['recurrent_chunk_length']):
        raise ValueError('Invalid formal training/checkpoint/chunk budget')
    population = local(cfg['population_run'])
    frozen = read_json(population / 'protocol.json')
    manifest = read_json(population / 'manifest.json')
    selection = read_json(population / 'selection.json')
    selected = read_json(local(cfg['selected_pool']))
    entries = manifest['candidates']
    if (len(entries) != manifest['expected_candidates'] or len(entries) != 36
            or len({e['candidate_id'] for e in entries}) != 36
            or selected['candidates'] != selection['selected_pool']
            or len(selection['selected_ids']) != 18
            or len(set(selection['selected_ids'])) != 18):
        raise ValueError('Population or selection is incomplete')
    by_id = {e['candidate_id']: e for e in entries}
    ids = selection['selected_ids']
    if len(ids) != 18 or set(ids) != {e['candidate_id'] for e in selected['candidates']}:
        raise ValueError('Expected exactly 18 selected biased partners')
    if cfg['environment'] != frozen['base_config']['environment']:
        raise ValueError('Ego environment differs from the frozen population')
    files = [config_path, population/'protocol.json', population/'manifest.json',
             population/'selection.json', local(cfg['selected_pool'])]
    evaluation_partners = []
    for entry in sorted(entries, key=lambda e:e['candidate_id']):
        validate_entry(entry, frozen)
        if entry != by_id[entry['candidate_id']]:
            raise ValueError('Inconsistent candidate record')
        path = local(entry['agent_paths'][0]); metadata = Path(str(path)+'.json')
        files.extend([path, metadata])
        evaluation_partners.append(dict(candidate_id=entry['candidate_id'], seed=entry['seed'],
            path=str(path.relative_to(ROOT)), payload_sha256=entry['agent_sha256'][0],
            metadata_sha256=entry['agent_metadata_sha256'][0],
            selected_for_training=entry['candidate_id'] in ids))
    lookup = {e['candidate_id']:e for e in evaluation_partners}
    for entry in selected['candidates']:
        if entry != by_id[entry['candidate_id']]:
            raise ValueError('Selection entry is not the frozen population entry')
    sources = [*sorted((ROOT/'lbf_gpu').glob('*.py')),
        ROOT/'hsp_gpu/ego_training.py', ROOT/'hsp_gpu/ego_agents.py', ROOT/'hsp_gpu/training.py',
        ROOT/'hsp_gpu/agents.py', ROOT/'hsp_gpu/rewards.py', ROOT/'hsp_gpu/runner.py',
        ROOT/'hsp_gpu/checkpoints.py', ROOT/'scripts/gpu2_monitor.py',
        ROOT/'scripts/run_nest_experiment1.py', ROOT/'scripts/run_lbf_hsp.py',
        ROOT/'scripts/run_lbf_hsp_population.py', ROOT/'scripts/lbf-env.sh',
        ROOT/'requirements-lbf-gpu.txt', *sorted((ROOT/'tests').glob('test_lbf_gpu_ego*.py')),
        ROOT/'tests/test_hsp_ego_training.py', Path(__file__).resolve()]
    return dict(format=cfg['implementation'], configuration=cfg,
        partners=[lookup[i] for i in ids], evaluation_partners=evaluation_partners,
        input_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in files},
        source_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in sources})


def verify_files(protocol):
    for group in ('input_sha256', 'source_sha256'):
        for path, digest in protocol[group].items():
            if file_hash(local(path)) != digest:
                raise ValueError(f'Frozen source or input changed: {path}')


def refresh_report(run_dir, cfg):
    try:
        from scripts.export_lbf_ego_report import build
        build(run_dir, local(cfg['crossplay_run']), local(cfg['report_output']))
    except Exception as error:
        write_json(run_dir/'report_error.json', dict(error=f'{type(error).__name__}: {error}'))


def worker(args, protocol):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    import jax.numpy as jnp
    import numpy as np
    from lbf_gpu import LBFEnvironment, LBFConfig
    from lbf_gpu.checkpoints import load_agent as load_partner, tree_digest
    from lbf_gpu.ego_agents import EgoAgentConfig, RecurrentLBFAgent
    from lbf_gpu.ego_training import LBFFrozenPoolEgoTrainer
    from lbf_gpu.ego_checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent
    from lbf_gpu.ego_evaluation import build_ego_evaluator
    from hsp_gpu.training import PPOConfig, value_moments
    from hsp_gpu.runner import _finite, _host
    from scripts.run_lbf_hsp_population import gpu_check

    cfg = protocol['configuration']; run = args.run_dir
    write_json(run/'gpu.json', gpu)
    started = time.monotonic()
    with jax.default_device(jax.devices('gpu')[0]):
        write_json(run/'status.json', dict(status='checking'))
        suite = unittest.TestSuite()
        for pattern in ('test_lbf_gpu_ego*.py', 'test_hsp_ego_training.py'):
            suite.addTests(unittest.TestLoader().discover(str(ROOT/'tests'), pattern=pattern))
        with (run/'tests.log').open('w') as stream:
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        checks = dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                      skipped=len(result.skipped), successful=result.wasSuccessful())
        write_json(run/'tests.json', checks)
        if not result.wasSuccessful() or result.skipped or not result.testsRun:
            raise RuntimeError('Ego interface checks failed; see tests.log')
        jax.clear_caches()
        env = LBFEnvironment(LBFConfig.from_dict(cfg['environment']))
        agent = RecurrentLBFAgent(EgoAgentConfig(**cfg['agent']), observation_dim=env.obs_shape[0], action_dim=env.action_dim)
        partner, _, _ = load_partner(local(protocol['partners'][0]['path']))
        actors = [load_partner(local(e['path']))[1]['actor'] for e in protocol['partners']]
        pool = jax.tree.map(lambda *values:jnp.stack(values), *actors)
        del actors
        pool_digest = tree_digest(pool)
        ppo = PPOConfig(**cfg['ppo'])
        trainer = LBFFrozenPoolEgoTrainer(agent, partner, env, ppo, pool,
            shaping_horizon=cfg['shaping_horizon'], recurrent_chunk_length=cfg['recurrent_chunk_length'])
        state = trainer.initialize(jax.random.PRNGKey(cfg['seed']))
        if args.resume:
            state = load_checkpoint(args.resume, state, protocol)
        if tree_digest(state.partner_actor_params) != pool_digest:
            raise ValueError('Checkpoint frozen partner pool differs')
        if any(not isinstance(x,jax.Array) or any(d.platform!='gpu' for d in x.devices()) for x in jax.tree.leaves(state)):
            raise RuntimeError('Numerical training state must reside on GPU')
        initial_digest = tree_digest(trainer.parameters(state))
        target = cfg['total_environment_steps']//ppo.steps_per_update
        if int(state.update_count) > target:
            raise ValueError('Checkpoint exceeds the formal training target')
        start_update = int(state.update_count)
        preflight_endpoint = min(start_update+cfg['preflight_updates'], target)
        durations = []
        replay_validation = None
        write_json(run/'status.json', dict(status='preflight', environment_steps=int(state.environment_steps),
                   target_environment_steps=cfg['total_environment_steps']))

        def snapshot(state, *, preflight=False):
            nonlocal replay_validation
            verify_files(protocol)
            if tree_digest(state.partner_actor_params) != pool_digest:
                raise AssertionError('Frozen partner parameters changed')
            gpu_record = gpu_check(args.expected_peak_mib)
            path = run/'checkpoints'/f'update_{int(state.update_count):06d}.msgpack'
            save_checkpoint(path, state, protocol)
            write_json(run/'latest_checkpoint.json', dict(path=str(path.relative_to(ROOT)),
                update=int(state.update_count), environment_steps=int(state.environment_steps)))
            if preflight or int(state.update_count)==target:
                restored = load_checkpoint(path, state, protocol)
                if tree_digest(restored) != tree_digest(state):
                    raise AssertionError('Checkpoint roundtrip changed recurrent training state')
                if preflight:
                    left, lm = trainer.update(state); right, rm = trainer.update(restored)
                    jax.block_until_ready((left,lm,right,rm))
                    exact_fields = ('env_state','observations','role_flip','partner_indices','rnn_masks','rng',
                        'update_count','environment_steps','episode_task_returns','episode_training_returns',
                        'partner_actor_params','partner_episode_counts','partner_task_return_sums','partner_success_counts')
                    exact = {k:tree_digest(getattr(left,k))==tree_digest(getattr(right,k)) for k in exact_fields}
                    numerically_equal = all(np.allclose(np.asarray(a),np.asarray(b),rtol=1e-6,atol=1e-6)
                        for a,b in zip(jax.tree.leaves((left,lm)),jax.tree.leaves((right,rm)),strict=True))
                    replay_validation = dict(exact_environment_rng_and_assignments=exact,
                        bitwise_exact=tree_digest((left,lm))==tree_digest((right,rm)),
                        numerical_equivalence=all(exact.values()) and numerically_equal,
                        extra_diagnostic_environment_steps=2*ppo.steps_per_update)
                    write_json(run/'checkpoint_replay.json', replay_validation)
                    if not replay_validation['numerical_equivalence']:
                        raise AssertionError('Checkpoint replay changed next update')
                    del left,right,lm,rm
                mean,var = value_moments(state.train_state.value_norm,ppo.value_norm_epsilon,ppo.value_norm_variance_floor)
                export = run/'agents'/('ego_preflight.msgpack' if preflight and int(state.update_count)<target else 'ego.msgpack')
                export_agent(export, trainer.parameters(state), agent, provenance=protocol,
                    value_normalization=dict(enabled=ppo.use_value_norm,mean=float(mean),variance=float(var)))
                loaded_agent,params,_ = load_agent(export)
                if tree_digest(params)!=tree_digest(trainer.parameters(state)):
                    raise AssertionError('Standalone ego export changed parameters')
                h,_=agent.initial_carry((ppo.num_envs,)); obs=state.observations[:,0]; mask=jnp.ones((ppo.num_envs,))
                a=agent.policy(trainer.parameters(state),obs,h,mask); b=loaded_agent.policy(params,obs,h,mask)
                if tree_digest(a)!=tree_digest(b): raise AssertionError('Export changed actor inference')
                if int(state.update_count)>start_update and tree_digest(trainer.parameters(state))==initial_digest:
                    raise AssertionError('Ego parameters did not change during training')
                write_json(run/'validation.json', dict(all_state_arrays_on_gpu=True,
                    frozen_partner_unchanged=True,checkpoint_roundtrip=True,export_roundtrip=True,
                    ego_parameters_changed=tree_digest(trainer.parameters(state))!=initial_digest,
                    replay_equivalent=replay_validation,environment_steps=int(state.environment_steps),
                    gpu_check=gpu_record))
                del restored,params
            return path

        if start_update == target:
            snapshot(state)
        while int(state.update_count)<target:
            before=time.monotonic(); state,metrics=trainer.update(state); jax.block_until_ready((state,metrics))
            elapsed=time.monotonic()-before
            if not _finite((trainer.parameters(state),metrics)): raise FloatingPointError('Nonfinite ego update')
            update,steps=int(state.update_count),int(state.environment_steps)
            if update>start_update+1: durations.append(elapsed)
            recent=float(np.mean(durations[-100:])) if durations else None
            row=dict(update=update,environment_steps=steps,target_environment_steps=cfg['total_environment_steps'],
                target_updates=target,update_seconds=elapsed,first_update_includes_compile=update==start_update+1,
                estimated_remaining_seconds=(target-update)*recent if recent else None,metrics=_host(metrics))
            with (run/'metrics.jsonl').open('a') as stream: stream.write(json.dumps(row,allow_nan=False)+'\n')
            write_json(run/'progress.json',row)
            if update<=start_update+3 or update%100==0: print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
            if update==preflight_endpoint or update%cfg['checkpoint_interval']==0 or update==target:
                snapshot(state,preflight=update==preflight_endpoint)
                write_json(run/'status.json',dict(status='training',environment_steps=steps,
                    target_environment_steps=cfg['total_environment_steps'],preflight_passed=True))
                if update==preflight_endpoint or update%2500==0 or update==target: refresh_report(run,cfg)

        write_json(run/'status.json',dict(status='evaluating',environment_steps=int(state.environment_steps)))
        loaded,params,meta=load_agent(run/'agents/ego.msgpack')
        evaluate=build_ego_evaluator(env,loaded,partner,episodes_per_role=cfg['final_eval_episodes_per_role'])
        candidates=[]
        for entry in protocol['evaluation_partners']:
            _,partner_params,_=load_partner(local(entry['path']))
            measured=evaluate(params,partner_params,seed=cfg['evaluation_seed'])
            record={**measured,'candidate_id':entry['candidate_id'],'selected_for_training':entry['selected_for_training']}
            write_json(run/'evaluation_cells'/f"{entry['candidate_id']}.json",record)
            candidates.append(record)
        groups={}
        for name,flag in (('selected',True),('unselected',False)):
            summaries=[e['summary'] for e in candidates if e['selected_for_training']==flag]
            count=sum(x['n_episodes'] for x in summaries); successes=sum(x['successful_episodes'] for x in summaries)
            groups[name]=dict(partner_count=len(summaries),n_episodes=count,successful_episodes=successes,
                success_rate=successes/count,mean_food_collected=sum(x['mean_food_collected']*x['n_episodes'] for x in summaries)/count,
                mean_team_return=sum(x['mean_team_return']*x['n_episodes'] for x in summaries)/count)
        verify_files(protocol)
        evaluation=dict(format='lbf-hsp-ego-evaluation-v1',candidates=candidates,group_summaries=groups,
            training_environment_steps=int(state.environment_steps),seed=cfg['evaluation_seed'],
            episodes_per_role=cfg['final_eval_episodes_per_role'],evaluation_uses_reloaded_exports=True,
            ego_export_sha256=file_hash(run/'agents/ego.msgpack'),all_arrays_on_gpu=True)
        write_json(run/'evaluation.json',evaluation)
        write_json(run/'status.json',dict(status='complete',target_complete=True,
            environment_steps=int(state.environment_steps),seconds=time.monotonic()-started,convergence_verified=False))
        refresh_report(run,cfg)
        print(json.dumps(dict(status='complete',environment_steps=int(state.environment_steps))),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/lbf_hsp_ego_biased18.json')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--expected-peak-mib',type=int,choices=(1536,),default=1536)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();args.run_dir=local(args.run_dir);args.config=local(args.config)
    if ROOT/'outputs' not in args.run_dir.parents: parser.error('Use a dedicated project outputs directory')
    if args.resume:args.resume=local(args.resume)
    protocol=build_protocol(args.config)
    if args.check_inputs:
        print(json.dumps(dict(partners=len(protocol['partners']),evaluation_partners=len(protocol['evaluation_partners']),
            target_steps=protocol['configuration']['total_environment_steps'])));return
    if os.environ.get('FASTAP_ROOT')!=str(ROOT): raise RuntimeError('Source scripts/lbf-env.sh first')
    for key in ('TMPDIR','XDG_CACHE_HOME','CUDA_CACHE_PATH','JAX_COMPILATION_CACHE_DIR','PYTHONPYCACHEPREFIX'):
        if ROOT not in Path(os.environ.get(key,'')).resolve().parents: raise RuntimeError(f'{key} must stay in project')
    if args.worker:
        if read_json(args.run_dir/'protocol.json')!=protocol:raise ValueError('Inputs changed after GPU admission')
        try:worker(args,protocol)
        except BaseException as e:
            write_json(args.run_dir/'status.json',dict(status='failed',error=f'{type(e).__name__}: {e}'));raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):raise ValueError('Use a fresh segment directory; resume preserves the original checkpoint')
    if shutil.disk_usage(ROOT).free<5*1024**3:raise RuntimeError('Insufficient project disk space')
    if args.resume:
        metadata=read_json(str(args.resume)+'.json')
        if metadata['configuration']!=protocol or metadata['payload_sha256']!=file_hash(args.resume):
            raise ValueError('Resume checkpoint protocol/checksum changed')
    write_json(args.run_dir/'protocol.json',protocol)
    write_json(args.run_dir/'status.json',dict(status='waiting_for_gpu_admission'))
    command=[str(Path(__file__).resolve()),str(args.run_dir),'--config',str(args.config),'--worker',
             '--expected-peak-mib',str(args.expected_peak_mib)]
    if args.resume:command+=['--resume',str(args.resume)]
    from scripts.gpu2_monitor import run_monitored
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    try:run_monitored(args.run_dir/'launches'/stamp,command,args.expected_peak_mib,python=ROOT/'envs/jaxaht/bin/python')
    except BaseException as e:
        write_json(args.run_dir/'status.json',dict(status='failed',error=f'{type(e).__name__}: {e}'));raise


if __name__=='__main__':main()
