"""Train one empirical response against a parity-verified GPU official script."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hsp_gpu.population_manifest import project_path,sha256
from hsp_gpu.evaluation_protocol import validate_artifacts,digest

SCRIPTS=("place_onion_in_pot","deliver_soup","place_onion_and_deliver_soup","random3_only_onion_to_middle")
REFERENCE_COMMIT="79be728dafaa6217cc15d285525bb4dc149bdeda"


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");temporary.replace(path)


def build_protocol(config_path,script_name,parity_report,*,root=ROOT):
    config_path=project_path(config_path,root);parity_report=project_path(parity_report,root)
    cfg=json.loads(config_path.read_text())
    if cfg.get("implementation")!="overcooked-script-response-v1" or script_name not in SCRIPTS:
        raise ValueError("Unsupported script response implementation or script")
    if cfg["horizon"]!=400 or cfg["total_environment_steps"]<10_000_000 or cfg["final_eval_episodes_per_placement"]<100:
        raise ValueError("Response requires >=10M steps and >=100 evaluation episodes per seat")
    if cfg["validation"]["seed"]==cfg["evaluation_seed"] or cfg["validation"]["interval_updates"]<1:
        raise ValueError("Independent periodic validation is required")
    if cfg["validation"]["episodes_per_placement"]<1 or not 1<=cfg["validation"]["chunk_size"]<=4:
        raise ValueError("Invalid bounded validation episode/chunk count")
    if cfg["checkpoint_interval"]<1 or cfg["recurrent_chunk_length"]<1 or cfg["shaping_horizon"]<=0:
        raise ValueError("Invalid checkpoint/recurrent/shaping setting")
    ppo=cfg["ppo"];batch=ppo["num_envs"]*ppo["rollout_length"]
    if ppo["rollout_length"]!=400 or ppo["num_minibatches"]!=1 or not ppo["random_roles"]:
        raise ValueError("Response must train complete episodes in both physical seats with one PPO minibatch")
    expected_epochs={300:15,64:5}.get(ppo["num_envs"])
    if expected_epochs is None or ppo["update_epochs"]!=expected_epochs:
        raise ValueError("Use the official 300/15 setting or explicit 64/5 resource fallback")
    chunks=batch//cfg["recurrent_chunk_length"]
    accumulation=cfg["execution"]["gradient_accumulation_chunks"]
    if accumulation<1 or chunks%accumulation or ppo["rollout_length"]%cfg["recurrent_chunk_length"]:
        raise ValueError("Invalid recurrent gradient partition")
    entry=dict(partner_id=f"script:{script_name}",kind="official_script",script_name=script_name,
        reference_commit=REFERENCE_COMMIT,gpu_adapter_verified=True,adapter_parity_report=str(parity_report))
    validate_artifacts([entry],root)
    evidence=json.loads(parity_report.read_text())
    identity=digest(dict(script_name=script_name,reference_commit=REFERENCE_COMMIT,
                         adapter_source_sha256=evidence["adapter_source_sha256"]))
    sources=[root/"hsp_gpu"/name for name in ("script_response_training.py","script_response_runner.py",
        "ego_training.py","ego_agents.py","ego_checkpoints.py","ego_evaluation.py","script_evaluation.py",
        "official_scripts.py","environment.py","training.py","rewards.py","evaluation_protocol.py")]
    sources += [root/"scripts/run_overcooked_script_response.py",root/"scripts/gpu2_monitor.py",root/"scripts/hsp-env.sh"]
    updates=math.ceil(cfg["total_environment_steps"]/batch)
    return dict(format=cfg["implementation"],configuration=cfg,script_name=script_name,
        parity_report=str(parity_report),script_identity_sha256=identity,
        input_sha256={str(config_path):sha256(config_path),str(parity_report):sha256(parity_report)},
        source_sha256={str(path):sha256(path) for path in sources},target_updates=updates,
        executable_environment_steps=updates*batch,rounding="ceil to complete updates and meet minimum response budget",
        excess_environment_steps=updates*batch-cfg["total_environment_steps"],
        empirical_response=True,best_response_optimality_verified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/overcooked_script_response.json")
    parser.add_argument("--script",choices=SCRIPTS,required=True)
    parser.add_argument("--parity-report",type=Path,required=True)
    parser.add_argument("--updates",type=int)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check-inputs",action="store_true")
    parser.add_argument("--expected-peak-mib",type=int,default=1536)
    parser.add_argument("--allocator-overhead-mib",type=int,default=768)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args();args.run_dir=project_path(args.run_dir);args.run_dir.relative_to(ROOT/"outputs")
    if args.run_dir==ROOT/"outputs":parser.error("Use a dedicated output directory")
    args.config=project_path(args.config);args.parity_report=project_path(args.parity_report)
    if args.resume:args.resume=project_path(args.resume)
    protocol=build_protocol(args.config,args.script,args.parity_report)
    if args.updates is not None and not 1<=args.updates<=protocol["target_updates"]:parser.error("Invalid update endpoint")
    if args.expected_peak_mib<args.allocator_overhead_mib+256:parser.error("Insufficient allocator budget")
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified",script=args.script,target_updates=protocol["target_updates"],
            executable_environment_steps=protocol["executable_environment_steps"],empirical_response=True)))
        return
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):raise ValueError("Use a fresh output directory, including for resume")
        write_json(args.run_dir/"protocol.json",protocol)
        write_json(args.run_dir/"status.json",dict(status="waiting_for_gpu_admission"))
        command=[str(Path(__file__).resolve()),str(args.run_dir),"--config",str(args.config),"--script",args.script,
            "--parity-report",str(args.parity_report),"--expected-peak-mib",str(args.expected_peak_mib),
            "--allocator-overhead-mib",str(args.allocator_overhead_mib),"--worker"]
        if args.updates is not None:command += ["--updates",str(args.updates)]
        if args.resume:command += ["--resume",str(args.resume)]
        from scripts.gpu2_monitor import run_monitored
        try:
            run_monitored(args.run_dir/"launches"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                command,args.expected_peak_mib,python=ROOT/"envs/hsp-gpu/bin/python")
        except BaseException as exc:
            write_json(args.run_dir/"status.json",dict(status="failed",error=f"{type(exc).__name__}: {exc}"));raise
        return
    try:
        if json.loads((args.run_dir/"protocol.json").read_text())!=protocol:raise ValueError("Response inputs changed after admission")
        from hsp_gpu.execution import configure_execution, execution_provenance
        flags = configure_execution(protocol["configuration"])
        from scripts.run_nest_experiment1 import initialize_gpu
        jax,gpu=initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
        write_json(args.run_dir/"gpu.json",gpu)
        write_json(args.run_dir/"execution.json",execution_provenance(protocol["configuration"],flags))
        with jax.default_device(jax.devices("gpu")[0]):
            from hsp_gpu.script_response_runner import run
            run(args.run_dir,args,protocol)
    except BaseException as exc:
        write_json(args.run_dir/"status.json",dict(status="failed",error=f"{type(exc).__name__}: {exc}"));raise


if __name__=="__main__":main()
