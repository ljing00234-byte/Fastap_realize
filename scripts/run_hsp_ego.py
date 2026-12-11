"""Monitored recurrent ego training against the frozen selected HSP population."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FORMAT = "hsp-gpu-ego-rnn-v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def project_path(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    return path


def build_protocol(config_path):
    """Read-only provenance checks; no JAX, simulation or GPU initialization."""
    config_path = project_path(config_path)
    config = json.loads(config_path.read_text())
    if (config["implementation"] != FORMAT or config["stage"] not in
            ("ego_on_frozen_hsp_s1_biased18", "ego_on_frozen_overcooked_population", "response_on_heldout_partner")
            or config["layout"] != "random3" or config["horizon"] != 400):
        raise ValueError("Unsupported ego implementation, stage or environment")
    if (config["partner_sampling"] != "uniform_per_episode" or config["partner_action_selection"] != "stochastic"
            or config["ego_policy_id"] != -1 or config["critic_extra_channels"] != 2):
        raise ValueError("Unsupported partner sampling, inference or privileged critic convention")
    ppo = config["ppo"]
    steps_per_update = ppo["num_envs"] * ppo["rollout_length"]
    rounding = config.get("budget_rounding", "exact")
    if (rounding not in ("exact", "floor_full_rollouts")
            or config["total_environment_steps"] < steps_per_update
            or rounding == "exact" and config["total_environment_steps"] % steps_per_update
            or ppo["rollout_length"] % config["recurrent_chunk_length"]
            or config["checkpoint_interval"] < 1 or config["shaping_horizon"] <= 0):
        raise ValueError("Invalid training/chunk/checkpoint budget")
    pool_path = project_path(ROOT / config["selected_pool"])
    pool = json.loads(pool_path.read_text())
    if pool.get("format") == "hsp-gpu-frozen-pool-v1":
        return build_population_protocol(config_path, config, pool_path)
    if (pool["format"] != "hsp-gpu-selected-biased-pool-v1" or pool["count"] != config["partner_count"]
            or len(pool["teammates"]) != pool["count"] or pool["includes_mep"]):
        raise ValueError("This experiment requires the selected biased-only pool")
    selection_path = project_path(pool_path.parent / pool["source_selection"])
    selection = json.loads(selection_path.read_text())
    manifest_path = project_path(selection["manifest_path"])
    if sha256(manifest_path) != selection["manifest_sha256"]:
        raise ValueError("Population manifest differs from selected-pool provenance")
    seeds = [entry["seed"] for entry in pool["teammates"]]
    if seeds != selection["selected_seeds"] or len(set(seeds)) != len(seeds):
        raise ValueError("Selected pool order/membership mismatch")
    files = {str(path): sha256(path) for path in (config_path, pool_path, selection_path, manifest_path)}
    models = []
    architecture = None
    for entry in pool["teammates"]:
        model = project_path(entry["model_path"])
        metadata_path = project_path(entry["metadata_path"])
        metadata = json.loads(metadata_path.read_text())
        if (entry["role"] != 0 or metadata["role"] != 0
                or metadata["format"] != "hsp-gpu-s1-v1-agent"
                or sha256(model) != entry["payload_sha256"]
                or metadata["payload_sha256"] != entry["payload_sha256"]
                or sha256(metadata_path) != entry["metadata_sha256"]):
            raise ValueError(f"Frozen partner metadata/checksum mismatch: seed {entry['seed']}")
        signature = {k: metadata[k] for k in ("agent_config", "observation_shape", "action_dim")}
        if architecture is not None and signature != architecture:
            raise ValueError("Frozen partner architectures differ")
        architecture = signature
        files[str(model)], files[str(metadata_path)] = entry["payload_sha256"], entry["metadata_sha256"]
        models.append(dict(seed=entry["seed"], path=str(model), metadata_path=str(metadata_path),
                           payload_sha256=entry["payload_sha256"], metadata_sha256=entry["metadata_sha256"]))
    sources = sorted((ROOT / "hsp_gpu").glob("*.py")) + [Path(__file__).resolve(),
               ROOT / "scripts/gpu2_monitor.py", ROOT / "scripts/run_nest_experiment1.py",
               ROOT / "scripts/hsp-env.sh", ROOT / "requirements-hsp-gpu-env-lock.txt"]
    return dict(format=FORMAT, configuration=config, partner_seeds=seeds, partners=models,
                partner_architecture=architecture, input_sha256=files,
                source_sha256={str(path): sha256(path) for path in sources})


def build_population_protocol(config_path, config, pool_path):
    """Validate generated baseline pools without importing GPU frameworks."""
    from hsp_gpu.population_manifest import validate_frozen_pool
    validated = validate_frozen_pool(pool_path)
    # The population module supplies checksummed actors in evaluator order.
    pool = validated["pool"]
    if pool.get("purpose") == "heldout_self_play" and config.get("stage") != "response_on_heldout_partner":
        raise ValueError("Held-out evaluation partners cannot become a baseline ego training pool")
    if pool["count"] != config["partner_count"]:
        raise ValueError("Frozen population size differs from ego configuration")
    if config["stage"] == "response_on_heldout_partner" and (
            pool["count"] != 1 or pool.get("purpose") != "response_reference"):
        raise ValueError("Response training requires an explicitly isolated single-partner pool")
    if pool.get("purpose") == "response_reference" and config["stage"] != "response_on_heldout_partner":
        raise ValueError("Response-reference partners cannot enter baseline ego training")
    sources = sorted((ROOT / "hsp_gpu").glob("*.py")) + [Path(__file__).resolve(),
               ROOT / "scripts/gpu2_monitor.py", ROOT / "scripts/run_nest_experiment1.py",
               ROOT / "scripts/hsp-env.sh", ROOT / "requirements-hsp-gpu-env-lock.txt"]
    return dict(format=FORMAT, configuration=config,
                partner_seeds=[p["seed"] for p in validated["partners"]],
                partners=validated["partners"], partner_architecture=validated["partner_architecture"],
                input_sha256={str(config_path): sha256(config_path), **validated["input_sha256"]},
                source_sha256={str(path): sha256(path) for path in sources})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hsp_ego_counter_circuit_biased18.json")
    parser.add_argument("--action", choices=("check", "test", "profile", "train"), default="train")
    parser.add_argument("--updates", type=int, help="Cumulative segment endpoint; does not alter the scientific target")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, default=768)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--test-patterns", nargs="+", help="GPU test modules for --action test only")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.test_patterns and (args.action != "test" or any(
            not p.startswith("test_") or not p.endswith(".py") or "/" in p or "\\" in p
            for p in args.test_patterns)):
        parser.error("Use project test_*.py module names with --action test")
    args.run_dir = project_path(args.run_dir)
    args.run_dir.relative_to(ROOT / "outputs")
    if args.run_dir == ROOT / "outputs":
        parser.error("Use a dedicated output directory")
    args.config = project_path(args.config)
    if args.resume is not None:
        args.resume = project_path(args.resume)
    if args.expected_peak_mib < args.allocator_overhead_mib + 256:
        parser.error("JAX allocator must retain at least 256 MiB")
    protocol = build_protocol(args.config)
    configuration = protocol["configuration"]
    target = configuration["total_environment_steps"] // (configuration["ppo"]["num_envs"] * configuration["ppo"]["rollout_length"])
    if args.updates is None:
        args.updates = 20 if args.action == "check" else target
    if not 1 <= args.updates <= target or args.action == "check" and args.updates > 20:
        parser.error("Invalid cumulative update endpoint")
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified", partner_seeds=protocol["partner_seeds"],
                              target_environment_steps=configuration["total_environment_steps"],
                              source_files=len(protocol["source_sha256"]), input_files=len(protocol["input_sha256"]))))
        return
    if not args.worker:
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Use a fresh output directory; resume into a new segment directory")
        atomic_json(args.run_dir / "protocol.json", protocol)
        atomic_json(args.run_dir / "status.json", dict(status="waiting_for_gpu_admission", action=args.action))
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--config", str(args.config),
                   "--action", args.action, "--updates", str(args.updates), "--worker",
                   "--expected-peak-mib", str(args.expected_peak_mib),
                   "--allocator-overhead-mib", str(args.allocator_overhead_mib)]
        if args.resume is not None:
            command += ["--resume", str(args.resume)]
        if args.test_patterns:
            command += ["--test-patterns", *args.test_patterns]
        from scripts.gpu2_monitor import run_monitored
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        try:
            run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                          python=ROOT / "envs/hsp-gpu/bin/python")
        except BaseException as exc:
            atomic_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    if json.loads((args.run_dir / "protocol.json").read_text()) != protocol:
        raise ValueError("Sources or inputs changed between admission and GPU worker startup")
    try:
        from hsp_gpu.execution import configure_execution, execution_provenance
        flags = configure_execution(protocol["configuration"])
        from scripts.run_nest_experiment1 import initialize_gpu
        jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
        atomic_json(args.run_dir / "gpu.json", gpu)
        atomic_json(args.run_dir / "execution.json", execution_provenance(protocol["configuration"], flags))
        with jax.default_device(jax.devices("gpu")[0]):
            from hsp_gpu.ego_runner import run
            run(args.run_dir, args, protocol)
    except BaseException as exc:
        atomic_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
