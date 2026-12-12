"""Host-validated, GPU2-monitored LBF FCP generation from12 shared self-play policies."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.population_manifest import sha256, project_path
from lbf_gpu.config import LBFConfig
from lbf_gpu.fcp_runner import write


def build_protocol(config_path):
    config_path = project_path(config_path)
    cfg = json.loads(config_path.read_text())
    if (cfg.get("implementation") != "lbf-fcp-population-v1" or cfg.get("method") != "fcp"
            or cfg.get("population_size") != 12 or cfg.get("member_seeds") != list(range(1, 13))
            or cfg.get("steps_per_member") != 10_000_000):
        raise ValueError("LBF FCP requires12 independent self-play policies, seeds1..12,10M steps each")
    environment = LBFConfig.from_dict(cfg["environment"])
    if environment != LBFConfig():
        raise ValueError("Retain the verified7x7 two-agent three-food cooperative LBF task and100-step horizon")
    ppo = cfg["ppo"]
    if tuple(ppo[key] for key in ("num_envs", "rollout_length", "update_epochs", "num_minibatches")) != (100, 400, 15, 1):
        raise ValueError("Keep100environments,400rollout,15epochs and1minibatch")
    if (ppo["learning_rate"] != 5e-4 or ppo["critic_learning_rate"] != 5e-4
            or ppo["entropy_coefficient"] != .01 or cfg.get("dense_shaping") is not False
            or cfg.get("population_entropy_coefficient") != 0.):
        raise ValueError("Retain the configured FCP PPO and native-only LBF task reward")
    batch = ppo["num_envs"] * ppo["rollout_length"]
    chunk = cfg["gradient_microbatch_size"]
    if type(chunk) is not int or chunk <= 0 or batch * 2 % chunk:
        raise ValueError("Gradient accumulation must partition the full shared PPO minibatch")
    if cfg["evaluation_episodes_per_role"] < 100 or cfg["checkpoint_interval"] < 1:
        raise ValueError("Require at least100 final evaluation episodes per seat and positive checkpoint cadence")
    if cfg.get("observation_storage") != "float32" or cfg.get("execution") != {"deterministic_kernels": True}:
        raise ValueError("LBF signed observations require float32; retain deterministic execution settings")
    source_paths = sorted((ROOT / "lbf_gpu").glob("*.py")) + [ROOT / relative for relative in (
        "hsp_gpu/population_training.py", "hsp_gpu/population_manifest.py", "hsp_gpu/training.py",
        "hsp_gpu/agents.py", "hsp_gpu/deterministic_conv.py", "hsp_gpu/rewards.py", "hsp_gpu/contracts.py",
        "hsp_gpu/runner.py", "hsp_gpu/checkpoints.py", "hsp_gpu/execution.py",
        "scripts/gpu2_monitor.py", "scripts/run_nest_experiment1.py", "scripts/lbf-env.sh",
        "requirements-lbf-gpu.txt", "scripts/run_lbf_fcp_population.py",
        "tests/test_lbf_gpu_environment.py", "tests/test_lbf_fcp_population.py",
        "third_party/HSP/hsp/scripts/train_overcooked_sp.sh", "third_party/HSP/hsp/scripts/extract_sp_S1_models.py")]
    updates = cfg["steps_per_member"] // batch
    return dict(format=cfg["implementation"], configuration=cfg, config_sha256=sha256(config_path),
        source_sha256={str(path): sha256(path) for path in source_paths}, updates_per_member=updates,
        target_updates=updates * 12, target_environment_steps=updates * batch * 12,
        dropped_steps_per_member=cfg["steps_per_member"] % batch, samples_per_update=batch * 2,
        environment_horizon=environment.horizon, ppo_rollout_length=ppo["rollout_length"],
        optimizer="Inherited SharedPolicyPopulationTrainer._optimize without replacement",
        scope="LBF adaptation of the existing FCP GPU implementation; no official HSP LBF pipeline exists.")


def check_storage():
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/lbf-env.sh before GPU launch")
    for variable in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
        project_path(Path(os.environ.get(variable, "/")))
    if shutil.disk_usage(ROOT).free < 5 * 1024**3:
        raise RuntimeError("Less than5GiB of project disk space remains")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lbf_fcp/population.json")
    parser.add_argument("--action", choices=("check", "profile", "train"), default="train")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--expected-peak-mib", type=int, default=3000)
    parser.add_argument("--allocator-overhead-mib", type=int, default=768)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir, args.config = project_path(args.run_dir), project_path(args.config)
    args.run_dir.relative_to(ROOT / "outputs")
    if args.run_dir == ROOT / "outputs" or args.expected_peak_mib < args.allocator_overhead_mib + 256:
        parser.error("Use a dedicated run and sufficient monitored allocator budget")
    if args.resume:
        args.resume = project_path(args.resume)
    protocol = build_protocol(args.config)
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified", target_updates=protocol["target_updates"],
            target_environment_steps=protocol["target_environment_steps"], environment_horizon=protocol["environment_horizon"],
            samples_per_update=protocol["samples_per_update"])))
        return
    check_storage()
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Use a fresh output directory, including for resume")
        write(args.run_dir / "protocol.json", protocol)
        write(args.run_dir / "status.json", dict(status="waiting_for_gpu_admission"))
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--config", str(args.config), "--action", args.action,
            "--expected-peak-mib", str(args.expected_peak_mib), "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
        if args.resume:
            command += ["--resume", str(args.resume)]
        from scripts.gpu2_monitor import run_monitored
        try:
            run_monitored(args.run_dir / "launches" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                          command, args.expected_peak_mib, python=ROOT / "envs/jaxaht/bin/python")
        except BaseException as exc:
            write(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    try:
        if json.loads((args.run_dir / "protocol.json").read_text()) != protocol:
            raise ValueError("Source/config changed between admission and worker startup")
        from hsp_gpu.execution import configure_execution, execution_provenance
        flags = configure_execution(protocol["configuration"])
        from scripts.run_nest_experiment1 import initialize_gpu
        jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
        write(args.run_dir / "gpu.json", gpu)
        write(args.run_dir / "execution.json", execution_provenance(protocol["configuration"], flags))
        from lbf_gpu.fcp_runner import run
        with jax.default_device(jax.devices("gpu")[0]):
            run(args.run_dir, args, protocol)
    except BaseException as exc:
        write(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
