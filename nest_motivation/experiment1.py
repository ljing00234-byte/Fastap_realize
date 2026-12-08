"""Train 16 specialist and four shared partners, then evaluate all 320 pairings.

Launch through scripts/run_nest_experiment1.py so CUDA identity and the shared
project memory budget are checked before JAX initializes. A single seed is a
pilot, and a trained specialist is only an empirical best-response estimate.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

import jax
import numpy as np
from flax import serialization

from .ppo import PPOConfig, PartnerTrainer


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ExperimentConfig:
    ppo: PPOConfig = PPOConfig()
    seed: int = 7
    partner_ids: tuple = tuple(range(20))
    eval_episodes: int = 100
    validation_episodes: int = 16
    checkpoint_interval_steps: int = 1_000_000
    log_interval_updates: int = 25
    validation_json: str | None = None
    resume: bool = False
    evaluate_only: bool = False
    smoke: bool = False
    retain_policy_checkpoints: bool = False


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_bytes(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(value)
    temporary.replace(path)


def partner_label(partner_id):
    return (f"BR-S{partner_id // 4 + 1}V{partner_id % 4 + 1}"
            if partner_id < 16 else f"Shared-S{partner_id - 15}")


def training_cells(partner_id):
    return [partner_id] if partner_id < 16 else [(partner_id - 16) * 4 + v for v in range(3)]


def require_monitored_gpu():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    expected = os.environ.get("FASTAP_MONITORED_GPU_UUID", "")
    if not visible.startswith("GPU-") or visible != expected:
        raise RuntimeError("Launch through scripts/run_nest_experiment1.py with the physical GPU 2 monitor")
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError(f"Expected one monitored GPU, got {jax.devices()}")
    return visible


def validate_script_report(path):
    if path is None:
        raise RuntimeError("Pass --validation-json with a successful 16-cell script validation report")
    report_path = Path(path).resolve()
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    report = json.loads(report_path.read_text())
    if report.get("status") != "passed" or report.get("passed_script_count") != 16:
        raise RuntimeError("The 16 scripted teammates have not passed the cooperation check")
    if report.get("script_source_sha256") != script_digest():
        raise RuntimeError("The script validation is stale: scripted policy source has changed")
    returns = report.get("episode_returns", [])
    if len(returns) != 16 or any(not row or any(not math.isfinite(x) or x <= 0 for x in row) for row in returns):
        raise RuntimeError("Every script must have positive return in every validation episode")
    if report.get("horizon") != 400 or report.get("backend") != "gpu":
        raise RuntimeError("Script validation must use the same 400-step GPU environment")
    return {"path": str(report_path), "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "report": report}


def make_environment():
    from jaxmarl.environments.overcooked import Overcooked, overcooked_layouts
    return Overcooked(layout=overcooked_layouts["counter_circuit"], random_reset=False, max_steps=400)


def config_identity(config):
    """Selections and output-only controls may change on resume; the algorithm may not."""
    return {"ppo": asdict(config.ppo), "seed": config.seed,
            "eval_episodes": config.eval_episodes,
            "protocol_version": 2, "script_sha256": script_digest(),
            "implementation_sha256": implementation_digests(),
            "packages": {name: version(name) for name in ("jax", "jaxlib", "flax", "optax", "jaxmarl")}}


def implementation_digests():
    directory = Path(__file__).parent
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("ppo.py", "experiment1.py")}


def script_digest():
    return hashlib.sha256((Path(__file__).parent / "scripts.py").read_bytes()).hexdigest()


def normalize(raw):
    result = [[None for _ in range(20)] for _ in range(16)]
    valid = []
    for row in range(16):
        denominator = raw[row][row]
        valid.append(denominator is not None and math.isfinite(denominator) and denominator > 1e-8)
        if valid[-1]:
            result[row] = [None if value is None else value / denominator for value in raw[row]]
    return result, valid


def write_result(run_dir, config, raw, errors, completed, status):
    normalized, valid = normalize(raw)
    record = {
        "schema_version": 1,
        "updated_at": utc_now(),
        "source": str(run_dir / "crossplay.json"),
        "experiment1": {
            "status": status,
            "seeds": [config.seed],
            "row_labels": [f"S{s + 1}V{v + 1}" for s in range(4) for v in range(4)],
            "column_labels": [partner_label(i) for i in range(20)],
            "raw_returns": raw,
            "normalized_returns": normalized,
            "standard_errors": errors,
            "metadata": {
                "run_dir": str(run_dir), "environment": "Overcooked Counter Circuit",
                "horizon": 400, "training_steps": completed,
                "requested_steps_per_partner": config.ppo.steps_per_partner,
                "eval_episodes": config.eval_episodes, "eval_policy": "stochastic",
                "evaluation_pairing": "Within each script row, all partner columns share episode reset keys and random streams. Different script rows use independent fold_in(script_id) keys. Evaluation seeds differ from training and checkpoint-validation seeds.",
                "single_seed_pilot": True, "convergence_validated": False,
                "valid_reference_rows": valid,
                "normalization_note": "Each row is divided by its own trained specialist's mean sparse return; missing or zero denominators remain null. Ratios above one are retained. These are finite-budget empirical responses, not certified optimal partners.",
                "shared_training_styles": [1, 2, 3], "shared_heldout_style": 4,
                "diagnostic_scope": "Specialists may train on all 16 cells. This is separate from the later ego generalization split.",
                "shaping": "Training only: sum of both agents' original JaxMARL shaped rewards, linearly annealed to zero. Evaluation uses sparse team return only.",
                "reward_unit": "20 points per delivered soup", "script_sha256": script_digest(),
                "implementation_sha256": implementation_digests(),
                "smoke": config.smoke,
            },
        },
    }
    atomic_json(run_dir / "crossplay.json", record)
    return record


def run_experiment(run_dir, config: ExperimentConfig):
    run_dir = Path(run_dir).resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("Experiment output must be inside the project's outputs directory")
    config.ppo.validate()
    if not config.partner_ids or any(i < 0 or i > 19 for i in config.partner_ids):
        raise ValueError("Partner ids must be in 0..19")
    if config.eval_episodes <= 0 or config.validation_episodes <= 0:
        raise ValueError("Evaluation episode counts must be positive")
    if config.checkpoint_interval_steps <= 0 or config.log_interval_updates <= 0:
        raise ValueError("Checkpoint and log intervals must be positive")
    gpu_uuid = require_monitored_gpu()
    # Smoke checks the implementation, not grid validity or scientific conclusions.
    validation = validate_script_report(config.validation_json) if not config.smoke else None
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = config_identity(config)
    config_path = run_dir / "config.json"
    if config_path.exists():
        if not (config.resume or config.evaluate_only):
            raise FileExistsError("Run already exists; use --resume or a new directory")
        previous = json.loads(config_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Resume settings or script source differ from the saved run")
    else:
        if config.evaluate_only:
            raise FileNotFoundError("No existing experiment to evaluate")
        atomic_json(config_path, {"created_at": utc_now(), "identity": identity,
                                  "config": asdict(config), "gpu_uuid": gpu_uuid,
                                  "script_validation": validation})
    from .scripts import build_script_policy
    env = make_environment()
    trainer = PartnerTrainer(env, build_script_policy(env), config.ppo)
    raw = [[None for _ in range(20)] for _ in range(16)]
    errors = [[None for _ in range(20)] for _ in range(16)]
    completed = {}
    result_path = run_dir / "crossplay.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())["experiment1"]
        raw, errors = existing["raw_returns"], existing["standard_errors"]
        completed = existing["metadata"]["training_steps"]
    write_result(run_dir, config, raw, errors, completed, "training")
    start = time.monotonic()

    for partner_id in config.partner_ids:
        label = partner_label(partner_id)
        directory = run_dir / "partners" / label
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "runner.msgpack"
        key = jax.random.fold_in(jax.random.PRNGKey(config.seed), partner_id)
        runner = trainer.initialize(key, np.int32(partner_id))
        jax.block_until_ready(runner)
        if checkpoint.exists():
            if not (config.resume or config.evaluate_only):
                raise FileExistsError(checkpoint)
            runner = serialization.from_bytes(runner, checkpoint.read_bytes())
            runner = jax.device_put(runner)
        elif config.evaluate_only:
            raise FileNotFoundError(checkpoint)
        update_count = int(jax.device_get(runner.update))
        initial_update = update_count
        partner_start = time.monotonic()
        next_checkpoint = ((update_count * config.ppo.steps_per_update) //
                           config.checkpoint_interval_steps + 1) * config.checkpoint_interval_steps
        aggregate = {"episode_return_sum": 0.0, "completed_episodes": 0.0}
        aggregate_updates = 0
        previous_log_time = time.monotonic()

        while not config.evaluate_only and update_count < config.ppo.num_updates:
            runner, statistics = trainer.update(runner, np.int32(partner_id))
            update_count += 1
            # Host synchronization also makes throughput measurements honest.
            metrics = {k: float(v) for k, v in jax.device_get(statistics).items()}
            if not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(f"Nonfinite PPO statistics for {label}: {metrics}")
            for field in aggregate:
                aggregate[field] += metrics[field]
            aggregate_updates += 1
            steps = update_count * config.ppo.steps_per_update
            if update_count % config.log_interval_updates == 0 or update_count == config.ppo.num_updates:
                now = time.monotonic()
                metrics.update(time=utc_now(), partner_id=partner_id, partner_label=label,
                               update=update_count, environment_steps=steps,
                               elapsed_partner_seconds=now - partner_start,
                               steps_per_second=aggregate_updates * config.ppo.steps_per_update / max(now - previous_log_time, 1e-9),
                               episode_mean_return=(aggregate["episode_return_sum"] / aggregate["completed_episodes"]
                                                    if aggregate["completed_episodes"] else None),
                               episodes_in_log_window=int(aggregate["completed_episodes"]))
                with (directory / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(metrics, allow_nan=False) + "\n")
                print(json.dumps({k: metrics[k] for k in ("partner_label", "environment_steps", "steps_per_second", "episode_mean_return")}), flush=True)
                aggregate = {key: 0.0 for key in aggregate}
                aggregate_updates = 0
                previous_log_time = now
                atomic_json(run_dir / "status.json", {"status": "training", "partner": label,
                                                       "partner_id": partner_id, "environment_steps": steps,
                                                       "target_steps": config.ppo.steps_per_partner,
                                                       "time": utc_now(), "gpu_uuid": gpu_uuid})
            if steps >= next_checkpoint or update_count == config.ppo.num_updates:
                atomic_bytes(checkpoint, serialization.to_bytes(jax.device_get(runner)))
                atomic_bytes(directory / "policy.msgpack", serialization.to_bytes(jax.device_get(runner.train_state.params)))
                validation_returns = trainer.evaluate_cells(runner.train_state.params, training_cells(partner_id),
                                                            episodes=config.validation_episodes,
                                                            seed=2_000_000 + config.seed)
                checkpoint_record = {
                    "partner_id": partner_id, "partner_label": label, "environment_steps": steps,
                    "update": update_count, "training_cells": training_cells(partner_id),
                    "time": utc_now(), "validation": validation_returns,
                    "shaping_weight": metrics["shaping_weight"],
                    "learning_rate": metrics["learning_rate"],
                    "checkpoint_selection": "final checkpoint; validation is descriptive only"}
                atomic_json(directory / "checkpoint.json", checkpoint_record)
                with (directory / "validation.jsonl").open("a") as stream:
                    stream.write(json.dumps(checkpoint_record, allow_nan=False) + "\n")
                if config.retain_policy_checkpoints:
                    atomic_bytes(directory / f"policy-{steps}.msgpack",
                                 serialization.to_bytes(jax.device_get(runner.train_state.params)))
                next_checkpoint = (steps // config.checkpoint_interval_steps + 1) * config.checkpoint_interval_steps
                # Keep elapsed time and accumulated steps on the same window.
                # Checkpoint/validation overhead belongs to wall-clock throughput.

        actual_steps = int(jax.device_get(runner.update)) * config.ppo.steps_per_update
        atomic_json(run_dir / "status.json", {"status": "evaluating", "partner": label,
                                               "environment_steps": actual_steps, "time": utc_now()})
        evaluations = trainer.evaluate_cells(runner.train_state.params, range(16),
                                               episodes=config.eval_episodes, seed=3_000_000 + config.seed)
        atomic_json(directory / "evaluation.json", {"partner_id": partner_id, "environment_steps": actual_steps,
                                                     "seed": config.seed, "evaluation_seed": 3_000_000 + config.seed,
                                                     "policy": "stochastic", "cells": evaluations})
        for row, result in evaluations.items():
            raw[row][partner_id] = result["mean"]
            errors[row][partner_id] = result["standard_error"]
        completed[str(partner_id)] = actual_steps
        write_result(run_dir, config, raw, errors, completed, "training")
        print(json.dumps({"partner_complete": label, "steps": actual_steps,
                          "new_steps": (int(jax.device_get(runner.update)) - initial_update) * config.ppo.steps_per_update,
                          "elapsed_seconds": time.monotonic() - partner_start}), flush=True)

    all_trained = all(completed.get(str(i), 0) >= config.ppo.num_updates * config.ppo.steps_per_update
                      for i in range(20))
    status = "complete" if all_trained else "partial"
    result = write_result(run_dir, config, raw, errors, completed, status)
    atomic_json(run_dir / "status.json", {"status": status, "completed_partners": len(completed),
                                           "elapsed_seconds": time.monotonic() - start, "time": utc_now(),
                                           "convergence_validated": False})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--steps-per-partner", type=int, default=10_000_000)
    parser.add_argument("--partners", default="all", help="all or comma-separated ids 0..19")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rollout-length", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--shaping-coefficient", type=float, default=1.0)
    parser.add_argument("--shaping-fraction", type=float, default=0.5)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--validation-episodes", type=int, default=16)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=1_000_000)
    parser.add_argument("--log-interval-updates", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--validation-json", "--script-validation", dest="validation_json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retain-policy-checkpoints", action="store_true")
    args = parser.parse_args(argv)
    partner_ids = tuple(range(20)) if args.partners == "all" else tuple(dict.fromkeys(int(x) for x in args.partners.split(",")))
    ppo = PPOConfig(steps_per_partner=args.steps_per_partner, num_envs=args.num_envs,
                    rollout_length=args.rollout_length, update_epochs=args.update_epochs,
                    num_minibatches=args.num_minibatches, hidden_size=args.hidden_size,
                    learning_rate=args.learning_rate, entropy_coefficient=args.entropy_coefficient,
                    shaping_coefficient=args.shaping_coefficient,
                    shaping_fraction=args.shaping_fraction, eval_batch_size=args.eval_batch_size)
    config = ExperimentConfig(ppo=ppo, seed=args.seed, partner_ids=partner_ids,
                              eval_episodes=args.eval_episodes, validation_episodes=args.validation_episodes,
                              checkpoint_interval_steps=args.checkpoint_interval_steps,
                              log_interval_updates=args.log_interval_updates,
                              validation_json=args.validation_json, resume=args.resume,
                              evaluate_only=args.evaluate_only, smoke=args.smoke,
                              retain_policy_checkpoints=args.retain_policy_checkpoints)
    if args.smoke:
        config = replace(config, ppo=replace(ppo, steps_per_partner=min(ppo.steps_per_partner, 8192),
                                            num_envs=min(ppo.num_envs, 8), rollout_length=min(ppo.rollout_length, 32)),
                         partner_ids=(partner_ids[0],), eval_episodes=min(args.eval_episodes, 4),
                         validation_episodes=min(args.validation_episodes, 4), log_interval_updates=1)
    run_experiment(args.run_dir, config)


if __name__ == "__main__":
    main()
