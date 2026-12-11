"""Host runner for a source-verified script's independently trained response."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from .runner import _finite, _host
from .ego_runner import RollingPartnerMonitor, evaluation_by_seat, validation_selection_score


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");temporary.replace(path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(run_dir,args,protocol):
    import jax
    from .agents import AgentConfig
    from .ego_agents import RecurrentHSPAgent
    from .environment import HSPEnvironment
    from .official_scripts import GPUOfficialScript
    from .script_response_training import ScriptResponseTrainer
    from .training import PPOConfig,value_moments
    from .ego_checkpoints import save_checkpoint,load_checkpoint,export_agent,load_agent
    from .checkpoints import tree_digest,fingerprint
    from .ego_evaluation import evaluate_ego
    from .script_evaluation import ScriptEgoEvaluator,evaluate_ego_against_scripts
    from .evaluation_protocol import script_evaluation_records

    if jax.default_backend()!="gpu":raise RuntimeError("Script response requires monitored GPU")
    cfg=protocol["configuration"];ppo=PPOConfig(**cfg["ppo"])
    env=HSPEnvironment(horizon=cfg["horizon"])
    ego=RecurrentHSPAgent(AgentConfig(**cfg["agent"]),env.obs_shape,env.action_dim)
    script=GPUOfficialScript(protocol["script_name"])
    trainer=ScriptResponseTrainer(ego,script,env,ppo,shaping_horizon=cfg["shaping_horizon"],
        recurrent_chunk_length=cfg["recurrent_chunk_length"],
        gradient_accumulation_chunks=cfg["execution"]["gradient_accumulation_chunks"],
        compact_rollout_observations=cfg["execution"]["compact_rollout_observations"])
    state=trainer.initialize(jax.random.PRNGKey(cfg["seed"]))
    effective=dict(configuration=cfg,script_name=protocol["script_name"],
        input_sha256=protocol["input_sha256"],source_sha256=protocol["source_sha256"])
    endpoint=args.updates if args.updates is not None else protocol["target_updates"]
    best=None
    if args.resume:
        state=load_checkpoint(args.resume,state,effective)
        metadata=json.loads(Path(str(args.resume)+".json").read_text())
        best=metadata.get("response_best_selection")
        if best and best["update"]>int(state.update_count):raise ValueError("Selection snapshot is newer than checkpoint")
    if int(state.update_count)>=endpoint:raise ValueError("Checkpoint already reached this endpoint")
    for leaf in jax.tree.leaves(state):
        if not isinstance(leaf,jax.Array) or any(d.platform!="gpu" for d in leaf.devices()):
            raise AssertionError("Response state contains non-GPU arrays")
    started=time.monotonic()
    write_json(run_dir/"status.json",dict(status="training",script=protocol["script_name"],
        target_environment_steps=cfg["total_environment_steps"],executable_environment_steps=protocol["executable_environment_steps"],
        convergence_verified=False,best_response_optimality_verified=False))
    monitor=RollingPartnerMonitor([protocol["script_name"]],cfg["monitoring"]["rolling_window_updates"])
    evaluator=ScriptEgoEvaluator(ego,script,env)
    validation=cfg["validation"]
    while int(state.update_count)<endpoint:
        before=time.monotonic();state,metrics=trainer.update(state);jax.block_until_ready((state,metrics))
        seconds=time.monotonic()-before
        if not _finite((trainer.parameters(state),metrics)):raise FloatingPointError("Nonfinite response update")
        host=_host(metrics)
        if host["script_contract_failures"] or host["observation_storage_max_error"]:
            raise AssertionError("Script action contract or observation storage failed")
        update,steps=int(state.update_count),int(state.environment_steps)
        row=dict(update=update,environment_steps=steps,update_seconds=seconds,metrics=host,
            rolling_partner_metrics=monitor.append(host),target_environment_steps=cfg["total_environment_steps"])
        with (run_dir/"metrics.jsonl").open("a") as stream:stream.write(json.dumps(row,allow_nan=False)+"\n")
        write_json(run_dir/"progress.json",row)
        evaluate_now=update%validation["interval_updates"]==0 or update==endpoint
        checkpoint=run_dir/"checkpoints"/f"update_{update:06d}.msgpack"
        if evaluate_now:
            previous_rng=tree_digest(state.rng)
            result=evaluate_ego(ego,trainer.parameters(state),script,state.partner_actor_params,[0],
                seed=validation["seed"],episodes_per_placement=validation["episodes_per_placement"],
                chunk_size=validation["chunk_size"],evaluator=evaluator)
            if previous_rng!=tree_digest(state.rng):raise AssertionError("Validation changed training RNG")
            result.update(purpose="empirical_response_checkpoint_validation",script_name=protocol["script_name"],
                by_ego_physical_player=evaluation_by_seat(result),training_environment_steps=steps,
                interpretation="Validation against one verified script; not a proven optimal response.")
            path=run_dir/"validation_evaluations"/f"update_{update:06d}.json";write_json(path,result)
            score=validation_selection_score(result)
            if best is None or score>tuple(best["selection_score"]):
                mean,var=value_moments(state.train_state.value_norm,ppo.value_norm_epsilon,ppo.value_norm_variance_floor)
                model=run_dir/"agents"/f"response_best_update_{update:06d}.msgpack"
                export_agent(model,trainer.parameters(state),ego,
                    provenance=dict(protocol_sha256=fingerprint(protocol),configuration=effective,script_name=protocol["script_name"],
                        selected_update=update,selected_environment_steps=steps,selection="validation_native_task_return",empirical_response=True),
                    value_normalization=dict(enabled=ppo.use_value_norm,mean=float(mean),variance=float(var)))
                best=dict(export=str(model),export_sha256=file_sha(model),metadata_sha256=file_sha(str(model)+".json"),
                    update=update,environment_steps=steps,selection_score=list(score),validation_path=str(path),validation_seed=validation["seed"])
            write_json(run_dir/"best_checkpoint.json",best)
        if update%cfg["checkpoint_interval"]==0 or evaluate_now or update==endpoint:
            metadata=save_checkpoint(checkpoint,state,effective)
            metadata["response_best_selection"]=best
            write_json(Path(str(checkpoint)+".json"),metadata)
            write_json(run_dir/"latest_checkpoint.json",dict(path=str(checkpoint),update=update,environment_steps=steps))
        if update<=3 or update%10==0:
            print(json.dumps(dict(update=update,environment_steps=steps,task_return=host["completed_episode_task_return_mean"],
                shaping_return=host["completed_episode_shaping_return_mean"],seconds=seconds)),flush=True)
    restored=load_checkpoint(checkpoint,state,effective)
    if tree_digest(restored)!=tree_digest(state):raise AssertionError("Script carry/optimizer/RNG checkpoint roundtrip failed")
    del restored
    if best is None:raise AssertionError("Endpoint must produce a validation-selected response")
    model=Path(best["export"])
    if file_sha(model)!=best["export_sha256"] or file_sha(str(model)+".json")!=best["metadata_sha256"]:
        raise ValueError("Selected response was modified")
    selected,params,_=load_agent(model)
    jax.clear_caches()
    report=evaluate_ego_against_scripts(selected,params,[protocol["script_name"]],
        {protocol["script_name"]:protocol["parity_report"]},seed=cfg["evaluation_seed"],
        episodes_per_placement=cfg["final_eval_episodes_per_placement"],chunk_size=4)
    report.update(purpose="empirical_response_final_test",selection=best,protocol_sha256=fingerprint(protocol),
        environment_steps=int(state.environment_steps),target_environment_steps=cfg["total_environment_steps"],
        checkpoint_roundtrip=True,convergence_verified=False,best_response_optimality_verified=False)
    report["ego_export_sha256"]=best["export_sha256"]
    records=script_evaluation_records(report,{protocol["script_name"]:protocol["parity_report"]},
        response_run=dict(target_environment_steps=cfg["total_environment_steps"],
            environment_steps=int(state.environment_steps),selected_environment_steps=best["environment_steps"],
            convergence_verified=False))
    report["normalization_records"]=records
    write_json(run_dir/"evaluation.json",report)
    write_json(run_dir/"empirical_response_records.json",records)
    write_json(run_dir/"status.json",dict(status="complete",target_complete=int(state.update_count)==protocol["target_updates"],
        target_environment_steps=cfg["total_environment_steps"],environment_steps=int(state.environment_steps),
        selected_environment_steps=best["environment_steps"],checkpoint=str(checkpoint),export=str(model),
        checkpoint_roundtrip=True,script_carry_saved=True,seconds=time.monotonic()-started,
        convergence_verified=False,best_response_optimality_verified=False))
