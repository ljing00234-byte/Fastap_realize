"""Monitored HSP S1 LBF training/resume; PPO is shared with the existing HSP port."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def provenance(args):
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/lbf-env.sh first")
    for variable in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
        if ROOT not in Path(os.environ.get(variable, "")).resolve().parents:
            raise RuntimeError(f"{variable} must be inside the project")
    files = [*sorted((ROOT / "lbf_gpu").glob("*.py")), *sorted((ROOT / "tests").glob("test_lbf_gpu_*.py")),
             ROOT / "hsp_gpu/training.py", ROOT / "hsp_gpu/rewards.py", ROOT / "scripts/gpu2_monitor.py",
             ROOT / "scripts/run_nest_experiment1.py", ROOT / "scripts/lbf-env.sh", Path(__file__),
             args.config, ROOT / "requirements-lbf-gpu.txt"]
    settings = json.loads(args.config.read_text())
    requested = args.target_steps or settings["total_environment_steps"]
    stride = settings["ppo"]["num_envs"] * settings["ppo"]["rollout_length"]
    execution = dict(requested_target_environment_steps=requested,
                     effective_target_environment_steps=math.ceil(requested / stride) * stride,
                     resume_from=str(args.resume.relative_to(ROOT)) if args.resume else None,
                     resume_payload_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest() if args.resume else None,
                     resume_metadata_sha256=hashlib.sha256(Path(str(args.resume) + ".json").read_bytes()).hexdigest() if args.resume else None)
    return dict(config=settings, execution=execution,
                source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                hsp_source_commit="79be728dafaa6217cc15d285525bb4dc149bdeda",
                implementation_scope="LBF interface adaptation of the existing HSP Stage 1 JAX port")


def run_checks(run_dir):
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_lbf_gpu_*.py")
    with (run_dir / "tests.log").open("w") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    record = dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  skipped=len(result.skipped), successful=result.wasSuccessful())
    write_json(run_dir / "tests.json", record)
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        raise RuntimeError("LBF checks failed; see tests.log")
    return record


def worker(args, protocol):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    import numpy as np
    from hsp_gpu.training import PPOConfig, value_moments
    from lbf_gpu import LBFConfig, LBFEnvironment
    from lbf_gpu.agents import AgentConfig, LBFAgent
    from lbf_gpu.checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent, tree_digest
    from lbf_gpu.evaluation import build_evaluator
    from lbf_gpu.rewards import RewardConfig
    from lbf_gpu.training import LBFS1Trainer

    with jax.default_device(jax.devices("gpu")[0]):
        write_json(args.run_dir / "status.json", dict(status="checking_interfaces"))
        checks = run_checks(args.run_dir)
        jax.clear_caches()
        if args.check_only:
            write_json(args.run_dir / "status.json", dict(status="checks_complete", tests=checks))
            return
        write_json(args.run_dir / "status.json", dict(status="initializing_training", tests=checks))
        settings = protocol["config"]
        config = PPOConfig(**settings["ppo"])
        env = LBFEnvironment(LBFConfig.from_dict(settings["environment"]))
        agent = LBFAgent(AgentConfig(**settings["agent"]), observation_dim=env.obs_shape[0],
                         critic_dim=2*env.obs_shape[0], action_dim=env.action_dim)
        trainer = LBFS1Trainer(agent, env, config, RewardConfig(**settings["reward"]))
        state = trainer.initialize(jax.random.PRNGKey(settings["seed"]))
        if args.resume:
            state = load_checkpoint(args.resume, state, settings)
        initial_steps, initial_update = int(state.environment_steps), int(state.update_count)
        leaves = jax.tree.leaves(state)
        if any(any(device.platform != "gpu" for device in leaf.devices()) for leaf in leaves):
            raise RuntimeError("All training state must reside on GPU")
        write_json(args.run_dir / "runtime.json", dict(
            started_at_utc=datetime.now(timezone.utc).isoformat(), physical_gpu=2, gpu_uuid=gpu["uuid"],
            expected_peak_mib=args.expected_peak_mib, shared_budget_mib=int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
            backend=jax.default_backend(), all_training_state_on_gpu=True,
            packages={p: version(p) for p in ("jax", "jaxlib", "flax", "optax", "jumanji", "numpy")},
            initial_environment_steps=initial_steps, initial_update_count=initial_update,
            execution=protocol["execution"],
            expanded_ppo=asdict(config), environment_spec=env.spec, tests=checks))
        short_evaluate = build_evaluator(env, agent, episodes_per_role=16, include_controls=False)
        target_steps = args.target_steps or settings["total_environment_steps"]
        target_updates = math.ceil(target_steps / config.steps_per_update)
        if int(state.update_count) >= target_updates:
            raise ValueError("Target must exceed the restored checkpoint step count")
        initial_digest = [tree_digest(p) for p in trainer.parameters(state)]
        initial_evaluation = short_evaluate(trainer.parameters(state), seed=20261212)
        write_json(args.run_dir / "evaluation_initial.json", initial_evaluation)
        started = time.monotonic()
        first_update = int(state.update_count)
        with (args.run_dir / "metrics.jsonl").open("a", buffering=1) as stream:
            while int(state.update_count) < target_updates:
                update_started = time.monotonic()
                state, metrics = trainer.update(state)
                host = jax.device_get(metrics)
                record = {k: np.asarray(v).tolist() for k, v in host.items()}
                if any(not np.isfinite(np.asarray(v)).all() for v in host.values()):
                    raise FloatingPointError("Nonfinite training metric")
                record.update(update_seconds=time.monotonic()-update_started,
                              elapsed_seconds=time.monotonic()-started,
                              time_utc=datetime.now(timezone.utc).isoformat())
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                update = int(state.update_count)
                status = dict(status="training", update=update, target_updates=target_updates,
                              environment_steps=int(state.environment_steps), elapsed_seconds=record["elapsed_seconds"],
                              last_update_seconds=record["update_seconds"],
                              task_return=record["completed_episode_task_return_mean"])
                write_json(args.run_dir / "status.json", status)
                if update == first_update+1 or update % 10 == 0:
                    print(json.dumps(status), flush=True)
                if update % settings["evaluation_interval_updates"] == 0 or update == target_updates:
                    if any(not np.isfinite(np.asarray(x)).all() for x in jax.device_get(jax.tree.leaves(state.train_states))):
                        raise FloatingPointError("Nonfinite policy or optimizer state")
                    save_checkpoint(args.run_dir / f"checkpoint_{int(state.environment_steps)}.msgpack", state, settings)
                    evaluation = short_evaluate(trainer.parameters(state), seed=20261212)
                    write_json(args.run_dir / f"evaluation_{int(state.environment_steps)}.json", evaluation)
        final_checkpoint = args.run_dir / "checkpoint_final.msgpack"
        save_checkpoint(final_checkpoint, state, settings)
        reloaded = load_checkpoint(final_checkpoint, state, settings)
        if tree_digest(state) != tree_digest(reloaded):
            raise AssertionError("Training checkpoint reload differs")
        exported = []
        for role, name in enumerate(("biased_teammate", "adaptive_partner")):
            mean, variance = value_moments(state.train_states[role].value_norm, config.value_norm_epsilon,
                                          config.value_norm_variance_floor)
            path = args.run_dir / f"{name}.msgpack"
            export_agent(path, trainer.parameters(state)[role], agent, role=name,
                         provenance=dict(protocol=protocol, environment_steps=int(state.environment_steps)),
                         value_normalization=dict(enabled=True, mean=float(mean), var=float(variance)))
            restored_agent, restored_parameters, _ = load_agent(path)
            if tree_digest(restored_parameters) != tree_digest(trainer.parameters(state)[role]):
                raise AssertionError("Exported policy reload differs")
            exported.append(restored_parameters)
        write_json(args.run_dir / "status.json", dict(status="evaluating_frozen_exports", environment_steps=int(state.environment_steps)))
        evaluate = build_evaluator(env, restored_agent, episodes_per_role=settings["evaluation_episodes_per_role"], include_controls=True)
        result = evaluate(tuple(exported), seed=20261213)
        result.update(environment_steps=int(state.environment_steps), training_seed=settings["seed"],
                      initial_environment_steps=initial_steps,
                      new_environment_steps=int(state.environment_steps)-initial_steps,
                      requested_target_environment_steps=target_steps,
                      evaluation_uses_reloaded_exports=True, checkpoint_reload_exact=True,
                      parameter_changed=[initial_digest[r] != tree_digest(exported[r]) for r in (0, 1)],
                      training_elapsed_seconds=time.monotonic()-started,
                      training_elapsed_seconds_scope="current invocation including checkpoints/evaluation; excludes earlier training and checks",
                      convergence_claim=False, official_lbf_reproduction=False)
        write_json(args.run_dir / "evaluation_final.json", result)
        if provenance(args) != protocol:
            raise RuntimeError("Training source/config changed during the run")
        write_json(args.run_dir / "status.json", dict(status="complete", environment_steps=int(state.environment_steps),
                                                      evaluation_complete=True, tests=checks))
        print(json.dumps(dict(status="complete", environment_steps=int(state.environment_steps))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lbf_hsp_first_teammate.json")
    parser.add_argument("--expected-peak-mib", type=int, choices=(1536,), default=1536)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--target-steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("run_dir", "config", "resume"):
        path = getattr(args, name)
        if path is not None:
            path = path.resolve()
            path.relative_to(ROOT)
            setattr(args, name, path)
    if ROOT / "outputs" not in args.run_dir.parents:
        parser.error("Use a fresh directory within project outputs")
    if args.target_steps is not None and args.target_steps <= 0:
        parser.error("--target-steps must be positive")
    protocol = provenance(args)
    if args.worker:
        if json.loads((args.run_dir / "protocol.json").read_text()) != protocol:
            raise RuntimeError("Inputs changed after admission")
        try:
            worker(args, protocol)
        except BaseException as exc:
            write_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Output directory must be empty")
    if shutil.disk_usage(ROOT).free < 1024**3:
        raise RuntimeError("Insufficient project SSD space")
    write_json(args.run_dir / "protocol.json", protocol)
    write_json(args.run_dir / "storage.json", dict(root=str(ROOT), free_bytes=shutil.disk_usage(ROOT).free,
                                                  tmp=os.environ["TMPDIR"], cache=os.environ["XDG_CACHE_HOME"]))
    from scripts.gpu2_monitor import run_monitored
    command = [str(Path(__file__).resolve()), str(args.run_dir), "--config", str(args.config),
               "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
    if args.check_only:
        command.append("--check-only")
    if args.target_steps:
        command += ["--target-steps", str(args.target_steps)]
    if args.resume:
        command += ["--resume", str(args.resume)]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                  python=ROOT / "envs/jaxaht/bin/python")


if __name__ == "__main__":
    main()
