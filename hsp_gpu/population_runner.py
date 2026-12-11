"""Host orchestration for monitored MEP/FCP population generation."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

from .checkpoints import fingerprint
from .population_manifest import entry_for_export, select_checkpoints, write_pool, upstream_candidate_save
from .runner import _finite, _host, write_json


def run(run_dir, args, protocol):
    import jax
    import jax.numpy as jnp
    from .agents import AgentConfig, HSPAgent
    from .environment import HSPEnvironment
    from .training import PPOConfig, value_moments
    from .population_training import SharedPolicyPopulationTrainer
    from .checkpoints import save_checkpoint, load_checkpoint, export_agent, tree_digest

    if jax.default_backend() != "gpu":
        raise RuntimeError("Population simulation, inference and learning require monitored GPU")
    requested=protocol["configuration"]
    cfg=PPOConfig(**requested["ppo"])
    env=HSPEnvironment(horizon=requested["horizon"])
    agent=HSPAgent(AgentConfig(**requested["agent"]),env.obs_shape,env.action_dim)
    per_member_updates=requested["steps_per_member"]//cfg.steps_per_update
    total_updates=per_member_updates*requested["population_size"]
    endpoint=args.updates if args.updates is not None else total_updates
    trainer=SharedPolicyPopulationTrainer(agent,env,cfg,method=requested["method"],
        member_seeds=requested["member_seeds"],member_target_updates=per_member_updates,
        population_entropy_coefficient=requested["population_entropy_coefficient"],
        shaping_horizon=requested["shaping_horizon"],gradient_microbatch_size=requested["gradient_microbatch_size"],
        gradient_scan_unroll=requested.get("execution",{}).get("gradient_scan_unroll",1))
    state=trainer.initialize()
    effective=dict(configuration=requested,source_sha256=protocol["source_sha256"])
    candidates={str(i+1):[] for i in range(requested["population_size"])}
    histories={str(i+1):[] for i in range(requested["population_size"])}

    def export_member(current, member, member_steps, model_path):
        policy=jax.tree.map(lambda x:x[member-1],current.policies)
        mean,var=value_moments(policy.value_norm,cfg.value_norm_epsilon,cfg.value_norm_variance_floor)
        provenance=dict(method=requested["method"],member_id=member,
            member_seed=requested["member_seeds"][member-1],environment_steps=member_steps,
            purpose=requested.get("purpose","training_pool"),
            protocol_sha256=fingerprint(protocol),source_sha256=protocol["source_sha256"],
            shared_policy_both_seats=True,port_not_upstream_exact=True,
            full_transition_parity_verified=False,gpu_numerical_parity_verified=False)
        export_agent(model_path,policy.parameters(),agent,role=0,
            weights=jnp.asarray([0.]*13+[1.]),provenance=provenance,
            value_normalization=dict(enabled=cfg.use_value_norm,mean=float(mean),variance=float(var)))

    if args.resume:
        state=load_checkpoint(args.resume,state,effective)
        snapshot=Path(str(args.resume)+".candidates.json")
        metadata=json.loads(Path(str(args.resume)+".json").read_text())
        if hashlib.sha256(snapshot.read_bytes()).hexdigest()!=metadata["candidate_snapshot_sha256"]:
            raise ValueError("Resume checkpoint candidate history checksum mismatch")
        saved=json.loads(snapshot.read_text())
        candidates,histories=saved["candidates"],saved["return_history"]
        for i in range(requested["population_size"]):
            maximum=int(state.member_updates[i])*cfg.steps_per_update
            if any(r["environment_steps"]>maximum for r in candidates[str(i+1)]):
                raise ValueError("Candidate history extends beyond checkpoint member counters")
            if any(r["environment_steps"]>maximum for r in histories[str(i+1)]):
                raise ValueError("Return history extends beyond checkpoint member counters")
    if int(state.update_count)>=endpoint:
        raise ValueError("Resume state has already reached this endpoint")
    for leaf in jax.tree.leaves(state):
        if not isinstance(leaf,jax.Array) or any(d.platform!="gpu" for d in leaf.devices()):
            raise AssertionError("Population state contains non-GPU arrays")
    if getattr(args,"action","train")=="profile":
        write_json(run_dir/"status.json",dict(status="compiling_memory_profile",method=requested["method"]))
        started=time.monotonic()
        jax.block_until_ready(state)
        memory=trainer._compiled_update.lower(state).compile().memory_analysis()
        if memory is None:
            raise RuntimeError("Compiler memory estimate is unavailable; training is not admitted")
        sizes={name:int(getattr(memory,name)) for name in (
            "argument_size_in_bytes","output_size_in_bytes","temp_size_in_bytes","alias_size_in_bytes")}
        device_bytes=sizes["argument_size_in_bytes"]+sizes["output_size_in_bytes"]+sizes["temp_size_in_bytes"]-sizes["alias_size_in_bytes"]
        peak=int(os.environ["FASTAP_EXPECTED_PEAK_MIB"])
        overhead=int(os.environ["FASTAP_ALLOCATOR_OVERHEAD_MIB"])
        allocator_bytes=(peak-overhead)*1024**2
        profile=dict(format="overcooked-population-compiler-memory-v1",method=requested["method"],
            sizes=sizes,estimated_execution_device_bytes=device_bytes,
            allocator_budget_bytes=allocator_bytes,memory_margin_mib=128,expected_process_peak_mib=peak,
            within_compiler_budget=device_bytes+128*1024**2<=allocator_bytes,
            executed_training_updates=0,runtime_peak_verified=False,
            caveat="Compilation excludes CUDA context and may omit runtime workspace; live monitoring remains required.")
        write_json(run_dir/"memory_profile.json",profile)
        write_json(run_dir/"status.json",dict(status="profile_complete",method=requested["method"],
            within_compiler_budget=profile["within_compiler_budget"],environment_steps=0,
            seconds=time.monotonic()-started))
        print(json.dumps(profile),flush=True)
        return
    write_json(run_dir/"status.json",dict(status="training",method=requested["method"],
        target_environment_steps=total_updates*cfg.steps_per_update,convergence_verified=False))
    started=time.monotonic();durations=[]
    while int(state.update_count)<endpoint:
        before=time.monotonic()
        state,metrics=trainer.update(state);jax.block_until_ready((state,metrics))
        elapsed=time.monotonic()-before
        if not _finite((state.policies,metrics)):
            raise FloatingPointError("Nonfinite population state or metrics")
        host=_host(metrics)
        if not host["observation_storage_exact"]:
            raise AssertionError("Native observation encoding was not lossless")
        member=int(host["member_index"])+1;member_update=int(host["member_update"])
        if durations:recent=sum(durations[-20:])/len(durations[-20:])
        else:recent=None
        durations.append(elapsed)
        row=dict(update=int(state.update_count),environment_steps=int(state.environment_steps),
            update_seconds=elapsed,first_update_includes_compile=len(durations)==1,
            estimated_remaining_seconds=(endpoint-int(state.update_count))*recent if recent else None,metrics=host)
        with (run_dir/"metrics.jsonl").open("a") as stream:stream.write(json.dumps(row,allow_nan=False)+"\n")
        write_json(run_dir/"progress.json",row)
        histories[str(member)].append(dict(environment_steps=int(host["member_environment_steps"]),
            task_return=float(host["task_return"])))
        # The author saves the entire MEP population on its global schedule;
        # FCP uses the single-member SP schedule. Resume checkpoints below do
        # not become extra selectable policy candidates.
        if upstream_candidate_save(requested["method"],global_update_index=int(state.update_count)-1,
                member_update_index=member_update-1,total_updates=total_updates,
                member_target_updates=per_member_updates,population_size=requested["population_size"]):
            saved_members=range(1,requested["population_size"]+1) if requested["method"]=="mep" else [member]
            for saved_member in saved_members:
                saved_update=int(state.member_updates[saved_member-1]);saved_steps=saved_update*cfg.steps_per_update
                previous=candidates[str(saved_member)]
                if previous and previous[-1]["environment_steps"]==saved_steps:
                    continue  # Same actor bytes/official version would be overwritten upstream.
                target=run_dir/"members"/f"member_{saved_member:02d}"/f"update_{saved_update:06d}.msgpack"
                export_member(state,saved_member,saved_steps,target)
                latest=histories[str(saved_member)]
                previous.append(dict(environment_steps=saved_steps,model_path=str(target),
                    task_return=latest[-1]["task_return"] if latest else None,
                    source_global_update_index=int(state.update_count)-1))
            write_json(run_dir/"candidates.json",candidates)
            write_json(run_dir/"return_history.json",histories)
        if int(state.update_count)%requested["checkpoint_interval"]==0 or int(state.update_count)==endpoint:
            checkpoint=run_dir/"checkpoints"/f"update_{int(state.update_count):06d}.msgpack"
            metadata=save_checkpoint(checkpoint,state,effective)
            snapshot=Path(str(checkpoint)+".candidates.json")
            write_json(snapshot,dict(candidates=candidates,return_history=histories))
            metadata["candidate_snapshot_sha256"]=hashlib.sha256(snapshot.read_bytes()).hexdigest()
            write_json(Path(str(checkpoint)+".json"),metadata)
            write_json(run_dir/"latest_checkpoint.json",dict(path=str(checkpoint),update=int(state.update_count),
                environment_steps=int(state.environment_steps),member_updates=_host(state.member_updates)))
        if int(state.update_count)<=3 or int(state.update_count)%12==0:
            print(json.dumps({k:v for k,v in row.items() if k!="metrics"},allow_nan=False),flush=True)
    restored=load_checkpoint(checkpoint,state,effective)
    if tree_digest(restored)!=tree_digest(state):
        raise AssertionError("Full population checkpoint roundtrip changed state")
    del restored
    complete=int(state.update_count)==total_updates
    manifest=None
    if complete:
        entries=[];selection={}
        for member in range(1,requested["population_size"]+1):
            chosen,rule=select_checkpoints(candidates[str(member)],histories[str(member)])
            if requested.get("purpose")=="heldout_self_play":
                chosen={"final":chosen["final"]}
            selection[str(member)]=dict(rule=rule,checkpoints=chosen)
            for tag,candidate in chosen.items():
                entries.append(entry_for_export(candidate["model_path"],method=requested["method"],
                    member_id=member,member_seed=requested["member_seeds"][member-1],
                    checkpoint_tag=tag,identifier=len(entries)+1))
        manifest=run_dir/"selected_pool.json"
        write_pool(manifest,entries,method=requested["method"],sources=[run_dir/"protocol.json",run_dir/"candidates.json",run_dir/"return_history.json"],
            selection=selection,purpose=requested.get("purpose","training_pool"))
    write_json(run_dir/"validation.json",dict(checkpoint_roundtrip=True,all_state_arrays_on_gpu=True,
        observation_storage_exact=True,source_sha256=protocol["source_sha256"],
        optimizer_value_norm_rng_member_counters_in_checkpoint=True,gpu_numerical_parity_verified=False))
    write_json(run_dir/"status.json",dict(status="complete",target_complete=complete,
        method=requested["method"],environment_steps=int(state.environment_steps),
        member_environment_steps=_host(state.member_updates*cfg.steps_per_update),
        checkpoint=str(checkpoint),selected_pool=str(manifest) if manifest else None,
        seconds=time.monotonic()-started,convergence_verified=False))
    print(json.dumps(dict(status="complete",target_complete=complete,selected_pool=str(manifest) if manifest else None)),flush=True)
