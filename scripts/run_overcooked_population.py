"""Checked, monitored GPU generation of a MEP or FCP self-play population."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hsp_gpu.population_manifest import compose_hsp_pool,project_path,sha256


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temporary.replace(path)


def build_protocol(config_path):
    config_path=project_path(config_path)
    cfg=json.loads(config_path.read_text())
    if cfg.get("implementation")!="overcooked-population-gpu-v1" or cfg.get("method") not in ("mep","fcp"):
        raise ValueError("Unsupported population implementation/method")
    if cfg.get("layout")!="random3" or cfg.get("horizon")!=400:
        raise ValueError("This population runner is scoped to Counter Circuit, 400 steps")
    if cfg["population_size"]!=len(cfg["member_seeds"]) or len(set(cfg["member_seeds"]))!=cfg["population_size"]:
        raise ValueError("Each population member needs an independent seed")
    if any(not isinstance(seed,int) or isinstance(seed,bool) or not 0<=seed<2**32 for seed in cfg["member_seeds"]):
        raise ValueError("Member seeds must be uint32 integers")
    purpose=cfg.get("purpose","training_pool")
    if purpose=="heldout_self_play":
        if cfg["method"]!="fcp" or cfg["population_size"]!=6 or cfg["member_seeds"]!=list(range(11001,11007)):
            raise ValueError("Held-out self-play requires six independent seeds 11001..11006")
    elif purpose=="training_pool":
        if cfg["population_size"]!=12 or cfg["member_seeds"]!=list(range(1,13)):
            raise ValueError("Baseline training populations require 12 members with seeds 1..12")
    else:
        raise ValueError("Unsupported population purpose")
    if cfg["steps_per_member"]!=10_000_000:
        raise ValueError("Production protocol requires 10M joint steps per member")
    ppo=cfg["ppo"];batch=ppo["num_envs"]*ppo["rollout_length"]
    if (ppo["num_envs"]!=100 or ppo["rollout_length"]!=400 or ppo["update_epochs"]!=15
            or ppo["num_minibatches"]!=1 or cfg["shaping_horizon"]!=100_000_000):
        raise ValueError("Population S1 must retain official 100×400, 15 epochs, 1 minibatch, 100M shaping")
    if (ppo["learning_rate"]!=5e-4 or ppo["critic_learning_rate"]!=5e-4
            or ppo["entropy_coefficient"]!=.01 or cfg["checkpoint_interval"]<1):
        raise ValueError("Population optimizer configuration differs from the requested protocol")
    if cfg["population_entropy_coefficient"]!=(.01 if cfg["method"]=="mep" else 0.):
        raise ValueError("MEP uses population entropy .01; FCP uses none")
    if cfg["gradient_microbatch_size"]<=0 or batch*2%cfg["gradient_microbatch_size"]:
        raise ValueError("Gradient microbatch size must partition the shared two-seat buffer")
    unroll=cfg.get("execution",{}).get("gradient_scan_unroll",1)
    if type(unroll) is not int or unroll<1:
        raise ValueError("Gradient scan unroll must be a positive integer")
    sources=[ROOT/"hsp_gpu"/name for name in ("population_training.py","population_runner.py","population_manifest.py",
        "training.py","agents.py","deterministic_conv.py","execution.py",
        "environment.py","rewards.py","layouts.py","checkpoints.py")]
    sources += [Path(__file__).resolve(),ROOT/"scripts/gpu2_monitor.py",ROOT/"scripts/hsp-env.sh",
        ROOT/"scripts/run_nest_experiment1.py",ROOT/"requirements-hsp-gpu-env-lock.txt",
        ROOT/"third_party/HSP/hsp/algorithms/population/mep.py",
        ROOT/"third_party/HSP/hsp/runner/shared/overcooked_runner.py",
        ROOT/"third_party/HSP/hsp/scripts/train_overcooked_mep_stage_1.sh",
        ROOT/"third_party/HSP/hsp/scripts/train_overcooked_sp.sh",
        ROOT/"third_party/HSP/hsp/scripts/extract_mep_S1_models.py",
        ROOT/"third_party/HSP/hsp/scripts/extract_sp_S1_models.py"]
    updates=cfg["steps_per_member"]//batch
    return dict(format=cfg["implementation"],configuration=cfg,
        config_sha256=sha256(config_path),source_sha256={str(p):sha256(p) for p in sources},
        requested_steps_per_member=cfg["steps_per_member"],actual_steps_per_member=updates*batch,
        dropped_remainder_per_member=cfg["steps_per_member"]%batch,
        target_updates=updates*cfg["population_size"],target_joint_environment_steps=updates*batch*cfg["population_size"],
        samples_per_update=batch*2,shared_policy_both_seats=True,
        population_reward="alpha * -log(arithmetic mean population action probability)" if cfg["method"]=="mep" else "none",
        gpu_numerical_parity_verified=False,full_transition_parity_verified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/overcooked_mep_population.json")
    parser.add_argument("--action",choices=("train","profile"),default="train")
    parser.add_argument("--updates",type=int,help="Stop after this cumulative population update count; does not change configuration")
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check-inputs",action="store_true")
    parser.add_argument("--expected-peak-mib",type=int,default=1536)
    parser.add_argument("--allocator-overhead-mib",type=int,default=768)
    parser.add_argument("--compose-hsp",action="store_true")
    parser.add_argument("--biased-pool",type=Path)
    parser.add_argument("--mep-pool",type=Path)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args();args.run_dir=project_path(args.run_dir)
    args.run_dir.relative_to(ROOT/"outputs")
    if args.run_dir==ROOT/"outputs":parser.error("Use a dedicated output directory")
    if args.compose_hsp:
        if not args.biased_pool or not args.mep_pool:parser.error("Composition requires both source pools")
        destination=args.run_dir/"selected_pool.json"
        if destination.exists():raise ValueError("Refusing to overwrite an existing frozen pool")
        result=compose_hsp_pool(args.biased_pool,args.mep_pool,destination)
        print(json.dumps(dict(status="composed",path=str(destination),count=result["count"])))
        return
    args.config=project_path(args.config)
    protocol=build_protocol(args.config)
    if args.updates is not None and not 1<=args.updates<=protocol["target_updates"]:
        parser.error("Invalid cumulative population endpoint")
    if args.resume:args.resume=project_path(args.resume)
    if args.expected_peak_mib<args.allocator_overhead_mib+256:parser.error("At least256MiB allocator space is required")
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified",method=protocol["configuration"]["method"],
            target_joint_environment_steps=protocol["target_joint_environment_steps"],
            samples_per_update=protocol["samples_per_update"],dropped_remainder_per_member=protocol["dropped_remainder_per_member"])))
        return
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):raise ValueError("Use a fresh output directory, including on resume")
        atomic_json(args.run_dir/"protocol.json",protocol)
        atomic_json(args.run_dir/"status.json",dict(status="waiting_for_gpu_admission"))
        command=[str(Path(__file__).resolve()),str(args.run_dir),"--config",str(args.config),"--worker",
            "--action",args.action,
            "--expected-peak-mib",str(args.expected_peak_mib),"--allocator-overhead-mib",str(args.allocator_overhead_mib)]
        if args.updates is not None:command += ["--updates",str(args.updates)]
        if args.resume:command += ["--resume",str(args.resume)]
        from scripts.gpu2_monitor import run_monitored
        try:
            run_monitored(args.run_dir/"launches"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                command,args.expected_peak_mib,python=ROOT/"envs/hsp-gpu/bin/python")
        except BaseException as exc:
            atomic_json(args.run_dir/"status.json",dict(status="failed",error=f"{type(exc).__name__}: {exc}"));raise
        return
    try:
        if json.loads((args.run_dir/"protocol.json").read_text())!=protocol:
            raise ValueError("Population source changed between admission and worker start")
        from hsp_gpu.execution import configure_execution, execution_provenance
        flags = configure_execution(protocol["configuration"])
        from scripts.run_nest_experiment1 import initialize_gpu
        jax,gpu=initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
        atomic_json(args.run_dir/"gpu.json",gpu)
        atomic_json(args.run_dir/"execution.json",execution_provenance(protocol["configuration"],flags))
        with jax.default_device(jax.devices("gpu")[0]):
            from hsp_gpu.population_runner import run
            run(args.run_dir,args,protocol)
    except BaseException as exc:
        atomic_json(args.run_dir/"status.json",dict(status="failed",error=f"{type(exc).__name__}: {exc}"));raise


if __name__=="__main__":main()
