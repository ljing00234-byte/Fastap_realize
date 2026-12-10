"""Persistent sequential LBF HSP population; reuse compilation, not learning state.

All candidates use the same unchanged S1 PPO implementation. Each candidate
gets independent parameters, Adam, ValueNorm, RNG and game state. Only the
fixed-dimensional hidden utility weights differ. No update is skipped or fused.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_lbf_hsp import run_checks, write_json


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(path):
    path = Path(path)
    path = (ROOT / path if not path.is_absolute() else path).resolve()
    path.relative_to(ROOT)
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def configuration(path):
    config = read_json(path)
    if config.get("format") != "lbf-hsp-population-v1":
        raise ValueError("Unsupported LBF population configuration")
    sides, weights = config["preferred_sides"], config["hidden_weights"]
    if sides != ["north", "south", "west", "east"] or len(set(weights)) != len(weights):
        raise ValueError("Use the fixed N/S/W/E event interface and distinct utility weights")
    if not weights or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("This collection-side population requires positive hidden weights")
    for name in ("repeats_per_utility", "first_training_seed", "steps_per_candidate", "selection_size",
                 "evaluation_episodes_per_role", "expected_peak_mib"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    base = read_json(local(config["base_config"]))
    if config["expected_peak_mib"] != 1536 or config["execution"] != "persistent_sequential":
        raise ValueError("Use one monitored 1536 MiB worker")
    candidates = []
    for side in sides:
        for weight in weights:
            for repeat in range(config["repeats_per_utility"]):
                seed = config["first_training_seed"] + len(candidates)
                candidates.append(dict(candidate_id=f"{side}_w{round(weight*100):02d}_s{seed:03d}",
                                       seed=seed, preferred_side=side, hidden_weight=weight, repeat=repeat))
    if len({c["candidate_id"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate IDs must be unique")
    if not 1 <= config["selection_size"] <= len(candidates) or candidates[-1]["seed"] >= 2**32:
        raise ValueError("Invalid selection size or training seed")
    return config, base, candidates


def protocol(args):
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/lbf-env.sh first")
    for key in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
        if ROOT not in Path(os.environ.get(key, "")).resolve().parents:
            raise RuntimeError(f"{key} must be under the project")
    config, base, candidates = configuration(args.config)
    files = [*sorted((ROOT / "lbf_gpu").glob("*.py")), *sorted((ROOT / "tests").glob("test_lbf_gpu_*.py")),
             ROOT / "hsp_gpu/training.py", ROOT / "hsp_gpu/population_select.py", ROOT / "hsp_gpu/rewards.py",
             ROOT / "scripts/gpu2_monitor.py", ROOT / "scripts/run_nest_experiment1.py",
             ROOT / "scripts/run_lbf_hsp.py", ROOT / "scripts/lbf-env.sh", ROOT / "requirements-lbf-gpu.txt",
             ROOT / "tests/test_lbf_population_queue.py", ROOT / "tests/test_gpu2_monitor.py",
             Path(__file__).resolve(), args.config, local(config["base_config"])]
    stride = base["ppo"]["num_envs"] * base["ppo"]["rollout_length"]
    return dict(format=config["format"], population_config=config, base_config=base, candidates=candidates,
                target_environment_steps=math.ceil(config["steps_per_candidate"]/stride)*stride,
                hsp_source_commit="79be728dafaa6217cc15d285525bb4dc149bdeda",
                source_sha256={str(p.relative_to(ROOT)): file_hash(p) for p in files})


def verify_sources(frozen):
    for path, digest in frozen["source_sha256"].items():
        if file_hash(ROOT / path) != digest:
            raise RuntimeError(f"Frozen population source changed: {path}")


def gpu_check(expected_peak):
    from scripts.gpu2_monitor import snapshot, project_processes, pending_allocations, capacity, RESERVE
    current = snapshot(os.environ["FASTAP_MONITORED_GPU_UUID"])
    processes = project_processes(current, os.getpid())
    used = sum(processes.values())
    pending = pending_allocations(processes)
    cap, _ = capacity(current["free_mib"], used, read_json(ROOT / "outputs/gpu2_budget.json")["budget_mib"])
    own = processes.get(os.getpid(), 0)
    if own > expected_peak or used + pending + RESERVE > cap or current["free_mib"] < pending + RESERVE:
        raise RuntimeError(f"Population worker memory admission no longer holds: own={own}, shared={used}, pending={pending}, cap={cap}")
    return dict(time=current["time"], worker_mib=own, project_mib=used, pending_mib=pending, cap_mib=cap)


@contextmanager
def queue_lock(run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("An active queue already owns this population") from error
        yield


def candidate_config(base, spec, population):
    settings = deepcopy(base)
    settings.update(stage="population_one_biased_adaptive_pair", seed=spec["seed"],
                    total_environment_steps=population["steps_per_candidate"],
                    evaluation_episodes_per_role=population["evaluation_episodes_per_role"],
                    reward=dict(preferred_side=spec["preferred_side"], hidden_weight=spec["hidden_weight"],
                                biased_task_weight=1., adaptive_task_weight=1.),
                    scope="HSP S1 LBF collection-side utility adaptation; independent candidate initialization; unchanged PPO core")
    return settings


def validate_entry(entry, frozen):
    expected = next((s for s in frozen["candidates"] if s["candidate_id"] == entry["candidate_id"]), None)
    if expected is None or any(entry[k] != expected[k] for k in expected):
        raise ValueError("Completed entry disagrees with the frozen candidate schedule")
    if entry["environment_steps"] != frozen["target_environment_steps"]:
        raise ValueError("Candidate has not finished the target")
    if any(len(entry.get(key, [])) != 2 for key in ("agent_paths", "agent_sha256", "agent_metadata_sha256")):
        raise ValueError("Exactly two independently exported roles are required")
    settings = candidate_config(frozen["base_config"], expected, frozen["population_config"])
    candidate_protocol = read_json(local(entry["training_dir"]) / "protocol.json")
    if candidate_protocol.get("candidate") != expected or candidate_protocol.get("config") != settings:
        raise ValueError("Candidate training protocol differs from the frozen settings")
    protocol_path = local(candidate_protocol["population_protocol_path"])
    if read_json(protocol_path) != frozen or file_hash(protocol_path) != candidate_protocol["population_protocol_sha256"]:
        raise ValueError("Candidate refers to a different population protocol")
    for role, (path, digest, metadata_digest) in enumerate(zip(entry["agent_paths"], entry["agent_sha256"], entry["agent_metadata_sha256"], strict=True)):
        path = local(path)
        metadata_path = Path(str(path)+".json")
        metadata = read_json(metadata_path)
        if file_hash(path) != digest or metadata["payload_sha256"] != digest or file_hash(metadata_path) != metadata_digest:
            raise ValueError("Completed candidate export is missing or corrupted")
        if (metadata.get("role") != ("biased_teammate", "adaptive_partner")[role]
                or metadata.get("format") != "lbf-hsp-s1-v1-agent"
                or metadata.get("provenance") != candidate_protocol or metadata.get("contains_optimizer") is not False
                or any(metadata["agent_config"].get(k) != v for k, v in settings["agent"].items())):
            raise ValueError("Agent role, architecture or provenance does not belong to this candidate")
    evaluation_path = local(entry["evaluation_path"])
    if file_hash(evaluation_path) != entry["evaluation_sha256"]:
        raise ValueError("Completed evaluation checksum differs")
    result = read_json(evaluation_path)
    if result["environment_steps"] != entry["environment_steps"] or not result["checkpoint_reload_exact"]:
        raise ValueError("Incomplete training validation")
    population = frozen["population_config"]
    if (result.get("candidate") != expected or result.get("training_seed") != expected["seed"]
            or result.get("seed") != population["evaluation_seed"]
            or result.get("episodes_per_role") != population["evaluation_episodes_per_role"]
            or result.get("all_numerical_arrays_on_gpu") is not True
            or result.get("evaluation_uses_reloaded_exports") is not True):
        raise ValueError("Evaluation does not match the candidate and frozen evaluation protocol")
    for name in ("trained_pair", "candidate_with_noop", "candidate_with_random", "adaptive_with_noop", "adaptive_with_random"):
        condition = result["conditions"][name]
        count = 2*population["evaluation_episodes_per_role"]
        if condition["n_episodes"] != count or len(condition["episodes"]) != count:
            raise ValueError("Incomplete frozen evaluation episodes")
    events = result["events"]
    if (not events["eventpass_matches_quality"] or events.get("all_arrays_on_gpu") is not True
            or events["event_names"] != [f"collect_from_{side}" for side in population["preferred_sides"]]
            or len(events["selection_vector"]) != 4
            or any(not math.isfinite(v) or v < 0 for v in events["selection_vector"])
            or events["selection_vector"] != entry["selection_vector"]):
        raise ValueError("Invalid event-selection evidence")


def resumable_checkpoint(paths, settings, rejection_path):
    """Ignore interrupted two-file writes while retaining their rejection record."""
    valid, rejected = [], []
    for path in paths:
        try:
            metadata = read_json(str(path)+".json")
            if metadata["config"] != settings:
                raise RuntimeError("Checkpoint configuration differs from the frozen candidate")
            if metadata["payload_sha256"] != file_hash(path):
                raise ValueError("Checkpoint payload checksum mismatch")
            valid.append((metadata["environment_steps"], path))
        except (FileNotFoundError, ValueError, KeyError) as error:
            rejected.append(dict(path=str(path), error=f"{type(error).__name__}: {error}"))
    if rejected:
        write_json(rejection_path, dict(rejected_checkpoints=rejected))
    if paths and not valid:
        raise RuntimeError("No valid checkpoint remains; refused to restart a partial candidate silently")
    return max(valid, key=lambda item:item[0])[1] if valid else None


def select_population(run_dir, manifest, frozen):
    from hsp_gpu.population_select import normalize_events, greedy_select
    import numpy as np
    entries = sorted(manifest["candidates"], key=lambda x: x["candidate_id"])
    if len(entries) != len(frozen["candidates"]) or len({e["candidate_id"] for e in entries}) != len(entries):
        raise ValueError("Every candidate must finish before population selection")
    for entry in entries:
        validate_entry(entry, frozen)
    ids = [e["candidate_id"] for e in entries]
    metric = np.asarray([e["selection_vector"] for e in entries])
    normalized, denominator = normalize_events(metric)
    chosen, order = greedy_select(ids, normalized, frozen["population_config"]["selection_size"],
                                  selection_seed=frozen["population_config"]["selection_seed"])
    duplicate_groups = []
    remaining = set(range(len(ids)))
    while remaining:
        first = min(remaining)
        group = [i for i in sorted(remaining) if np.allclose(metric[i], metric[first], rtol=0, atol=1e-12)]
        remaining.difference_update(group)
        if len(group) > 1:
            duplicate_groups.append([ids[i] for i in group])
    result = dict(selected_ids=chosen, selection_order=order, candidate_ids=ids,
                  normalized_event_vectors=normalized.tolist(), normalization_denominator=denominator.tolist(),
                  duplicate_groups=duplicate_groups, selected_pool=[e for e in entries if e["candidate_id"] in chosen],
                  quality_is_not_selection_metric=True,
                  rule="HSP column max + 0.001 normalization; seeded max-sum-L1 greedy over measured LBF collection-side events")
    write_json(run_dir / "selection.json", result)
    write_json(run_dir / "selected_pool.json", dict(format="lbf-hsp-selected-pool-v1", candidates=result["selected_pool"]))


def refresh_report(run_dir, frozen):
    from scripts.export_lbf_population_report import build
    try:
        build(run_dir, local(frozen["population_config"]["report_output"]))
    except Exception as error:
        # A report failure must be visible, but must not discard trained states.
        write_json(run_dir / "report_error.json", dict(error=f"{type(error).__name__}: {error}"))


def worker(args, frozen):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    import numpy as np
    from hsp_gpu.training import PPOConfig, value_moments
    from lbf_gpu import LBFConfig, LBFEnvironment
    from lbf_gpu.agents import AgentConfig, LBFAgent
    from lbf_gpu.checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent, tree_digest
    from lbf_gpu.population_rewards import SideRewardConfig, EVENT_NAMES
    from lbf_gpu.population_training import LBFPopulationTrainer
    from lbf_gpu.population_evaluation import build_population_evaluator
    from lbf_gpu.evaluation import build_evaluator

    config, base, specs = frozen["population_config"], frozen["base_config"], frozen["candidates"]
    with jax.default_device(jax.devices("gpu")[0]):
        write_json(args.run_dir / "status.json", dict(status="checking_interfaces", expected_candidates=len(specs)))
        check_start = time.monotonic()
        checks = run_checks(args.run_dir)
        check_seconds = time.monotonic()-check_start
        jax.clear_caches()  # Once, release test executables; never between candidates.
        env = LBFEnvironment(LBFConfig.from_dict(base["environment"]))
        agent = LBFAgent(AgentConfig(**base["agent"]), env.obs_shape[0], 2*env.obs_shape[0], env.action_dim)
        ppo = PPOConfig(**base["ppo"])
        trainer = LBFPopulationTrainer(agent, env, ppo)
        target_updates = frozen["target_environment_steps"] // ppo.steps_per_update
        evaluate = build_population_evaluator(env, agent, episodes_per_role=config["evaluation_episodes_per_role"])
        short_evaluate = build_evaluator(env, agent, episodes_per_role=16, include_controls=False)
        write_json(args.run_dir / "runtime.json", dict(physical_gpu=2, gpu_uuid=gpu["uuid"], tests=checks,
                   execution="persistent_sequential", checks_once_per_worker=True, core_trainer="hsp_gpu.training.S1Trainer",
                   packages={p:version(p) for p in ("jax", "flax", "optax", "jumanji", "numpy")}))

        # Compare cold and cached execution using precisely the same input.
        # This changes no update algebra, RNG path, batch size or PPO setting.
        probe = trainer.initialize(jax.random.PRNGKey(20261210))
        jax.block_until_ready(probe)
        before = time.monotonic()
        cold_state, cold_metrics = trainer.update(probe)
        jax.block_until_ready((cold_state, cold_metrics))
        cold_seconds = time.monotonic()-before
        warm_seconds = []
        for _ in range(3):
            before = time.monotonic()
            warm_state, warm_metrics = trainer.update(probe)
            jax.block_until_ready((warm_state, warm_metrics))
            warm_seconds.append(time.monotonic()-before)
            if tree_digest((cold_state, cold_metrics)) != tree_digest((warm_state, warm_metrics)):
                raise AssertionError("Cached execution changed the complete training state or metrics")
        speed = dict(execution="persistent_sequential", tests_once=True, checks_seconds=check_seconds,
                     cold_update_seconds=cold_seconds, warm_update_seconds=warm_seconds,
                     warm_update_seconds_median=float(np.median(warm_seconds)),
                     same_input_state_and_metrics_exact=True, ppo_epochs=ppo.update_epochs,
                     num_envs=ppo.num_envs, rollout_length=ppo.rollout_length,
                     estimated_training_only_total_seconds=float(np.median(warm_seconds))*target_updates*len(specs),
                     estimate_excludes_evaluation_io_and_future_resource_changes=True,
                     gpu_check=gpu_check(config["expected_peak_mib"]))
        prior_tests = local(config["reference_run"]) / "tests.log"
        if prior_tests.exists():
            match = re.search(r"Ran \d+ tests in ([0-9.]+)s", prior_tests.read_text())
            if match:
                speed["reference_repeated_checks_seconds_per_candidate"] = float(match[1])
        write_json(args.run_dir / "speed.json", speed)
        del probe, cold_state, cold_metrics, warm_state, warm_metrics

        manifest_path = args.run_dir / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else dict(
            format=config["format"], expected_candidates=len(specs), target_environment_steps=frozen["target_environment_steps"],
            event_names=list(EVENT_NAMES), candidates=[])
        for entry in manifest["candidates"]:
            validate_entry(entry, frozen)
        completed_ids = {e["candidate_id"] for e in manifest["candidates"]}
        if len(completed_ids) != len(manifest["candidates"]):
            raise ValueError("Duplicate entries in population manifest")
        manifest["completed_count"] = len(completed_ids)
        write_json(manifest_path, manifest)
        refresh_report(args.run_dir, frozen)

        for spec in specs:
            if spec["candidate_id"] in completed_ids:
                continue
            verify_sources(frozen)
            admission = gpu_check(config["expected_peak_mib"])
            settings = candidate_config(base, spec, config)
            weights = SideRewardConfig(**settings["reward"]).weights()
            # Initialize each seed afresh. The reusable JIT reads weights from
            # RunnerState, never from a mutated Python-side trainer constant.
            state = trainer.initialize(jax.random.PRNGKey(spec["seed"]), weights=weights)
            candidate_dir = args.run_dir / "candidates" / spec["candidate_id"]
            attempts = sorted(candidate_dir.glob("attempt_*")) if candidate_dir.exists() else []
            checkpoints = list(candidate_dir.glob("attempt_*/checkpoint_*.msgpack")) if attempts else []
            resume_from = None
            if checkpoints:
                resume_from = resumable_checkpoint(checkpoints, settings, candidate_dir / "rejected_checkpoints.json")
                state = load_checkpoint(resume_from, state, settings)
            attempt = candidate_dir / f"attempt_{len(attempts)+1:03d}"
            attempt.mkdir(parents=True)
            initial_steps = int(state.environment_steps)
            start_update = int(state.update_count)
            if start_update > target_updates:
                raise ValueError("Checkpoint exceeds the frozen candidate target")
            for leaf in jax.tree.leaves(state):
                if any(device.platform != "gpu" for device in leaf.devices()):
                    raise RuntimeError("Candidate state must remain entirely on GPU")
            candidate_protocol = dict(candidate=spec, config=settings, population_protocol_path=str(args.run_dir / "protocol.json"),
                                      population_protocol_sha256=file_hash(args.run_dir / "protocol.json"),
                                      initial_environment_steps=initial_steps, resume_from=str(resume_from) if resume_from else None,
                                      gpu_admission=admission, tests_once_file=str(args.run_dir / "tests.json"))
            write_json(attempt / "protocol.json", candidate_protocol)
            initial_digest = [tree_digest(p) for p in trainer.parameters(state)]
            started = time.monotonic()
            with (attempt / "metrics.jsonl").open("w", buffering=1) as stream:
                while int(state.update_count) < target_updates:
                    before = time.monotonic()
                    state, metrics = trainer.update(state)
                    host = jax.device_get(metrics)
                    if any(not np.isfinite(v).all() for v in host.values()):
                        raise FloatingPointError("Nonfinite training metrics")
                    record = {k: np.asarray(v).tolist() for k,v in host.items()}
                    record.update(update_seconds=time.monotonic()-before, elapsed_seconds=time.monotonic()-started)
                    stream.write(json.dumps(record, allow_nan=False)+"\n")
                    update = int(state.update_count)
                    if update == start_update+1 or update % 10 == 0 or update == target_updates:
                        status = dict(status="training", current_candidate=spec, completed_candidates=len(manifest["candidates"]),
                                      expected_candidates=len(specs), environment_steps=int(state.environment_steps),
                                      target_environment_steps=frozen["target_environment_steps"],
                                      current_candidate_elapsed_seconds=record["elapsed_seconds"],
                                      last_update_seconds=record["update_seconds"])
                        write_json(args.run_dir / "status.json", status)
                        if update == start_update+1 or update % 100 == 0:
                            print(json.dumps(status), flush=True)
                    if update % settings["evaluation_interval_updates"] == 0 or update == target_updates:
                        if any(not np.isfinite(x).all() for x in jax.device_get(jax.tree.leaves(state.train_states))):
                            raise FloatingPointError("Nonfinite policy or optimizer state")
                        save_checkpoint(attempt / f"checkpoint_{int(state.environment_steps)}.msgpack", state, settings)
                        evaluated = short_evaluate(trainer.parameters(state), seed=config["evaluation_seed"]-1)
                        write_json(attempt / f"evaluation_{int(state.environment_steps)}.json", evaluated)
                        gpu_check(config["expected_peak_mib"])
            final_checkpoint = attempt / "checkpoint_final.msgpack"
            save_checkpoint(final_checkpoint, state, settings)
            restored = load_checkpoint(final_checkpoint, state, settings)
            if tree_digest(state) != tree_digest(restored):
                raise AssertionError("Final checkpoint reload differs")
            agent_paths, parameters = [], []
            for role, name in enumerate(("biased_teammate", "adaptive_partner")):
                mean, variance = value_moments(state.train_states[role].value_norm, ppo.value_norm_epsilon, ppo.value_norm_variance_floor)
                path = attempt / f"{name}.msgpack"
                export_agent(path, trainer.parameters(state)[role], agent, role=name, provenance=candidate_protocol,
                             value_normalization=dict(enabled=True, mean=float(mean), var=float(variance)))
                _, reloaded, _ = load_agent(path)
                if tree_digest(reloaded) != tree_digest(trainer.parameters(state)[role]):
                    raise AssertionError("Independent export reload differs")
                agent_paths.append(str(path.relative_to(ROOT)))
                parameters.append(reloaded)
            write_json(args.run_dir / "status.json", dict(status="evaluating_frozen_exports", current_candidate=spec,
                       completed_candidates=len(manifest["candidates"]), expected_candidates=len(specs)))
            result = evaluate(tuple(parameters), seed=config["evaluation_seed"])
            result.update(environment_steps=int(state.environment_steps), training_seed=spec["seed"],
                          candidate=spec, initial_environment_steps=initial_steps,
                          new_environment_steps=int(state.environment_steps)-initial_steps,
                          checkpoint_reload_exact=True, evaluation_uses_reloaded_exports=True,
                          training_elapsed_seconds=time.monotonic()-started,
                          parameter_changed=[initial_digest[r]!=tree_digest(parameters[r]) for r in (0,1)],
                          convergence_claim=False, official_lbf_reproduction=False)
            evaluation_path = attempt / "evaluation_final.json"
            write_json(evaluation_path, result)
            quality = {k:v for k,v in result["conditions"]["trained_pair"].items()
                       if k not in ("episodes", "per_placement")}
            quality.update(zero_collection=quality["mean_food_collected"]==0,
                           incomplete_episodes=quality["n_episodes"]-quality["successful_episodes"])
            entry = {**spec, "environment_steps":int(state.environment_steps), "training_dir":str(attempt.relative_to(ROOT)),
                     "agent_paths":agent_paths, "agent_sha256":[file_hash(local(p)) for p in agent_paths],
                     "agent_metadata_sha256":[file_hash(str(local(p))+".json") for p in agent_paths],
                     "evaluation_path":str(evaluation_path.relative_to(ROOT)), "evaluation_sha256":file_hash(evaluation_path),
                     "quality":quality, "selection_vector":result["events"]["selection_vector"], "origin":"fresh_training"}
            validate_entry(entry, frozen)
            manifest["candidates"].append(entry)
            manifest["completed_count"] = len(manifest["candidates"])
            write_json(manifest_path, manifest)
            write_json(attempt / "status.json", dict(status="complete", environment_steps=int(state.environment_steps)))
            refresh_report(args.run_dir, frozen)
            print(json.dumps(dict(completed_candidate=spec["candidate_id"], completed_count=manifest["completed_count"],
                                  success_rate=quality["success_rate"])), flush=True)
            del state, restored, parameters, reloaded
        verify_sources(frozen)
        select_population(args.run_dir, manifest, frozen)
        write_json(args.run_dir / "status.json", dict(status="complete", completed_candidates=len(specs),
                   expected_candidates=len(specs), selected_candidates=config["selection_size"]))
        refresh_report(args.run_dir, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lbf_hsp_population.json")
    parser.add_argument("--expected-peak-mib", type=int, choices=(1536,), default=1536)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir, args.config = local(args.run_dir), local(args.config)
    if ROOT / "outputs" not in args.run_dir.parents:
        parser.error("Population outputs must stay under project outputs/")
    frozen = protocol(args)
    if args.dry_run:
        print(json.dumps(dict(candidates=len(frozen["candidates"]), target_steps=frozen["target_environment_steps"],
                              new_total_steps=len(frozen["candidates"])*frozen["target_environment_steps"],
                              execution=frozen["population_config"]["execution"])))
        return
    if args.worker:
        if read_json(args.run_dir / "protocol.json") != frozen:
            raise RuntimeError("Frozen protocol changed between admission and worker startup")
        try:
            worker(args, frozen)
        except BaseException as error:
            previous = read_json(args.run_dir / "status.json") if (args.run_dir / "status.json").exists() else {}
            write_json(args.run_dir / "status.json", {**previous, "status":"failed", "error":f"{type(error).__name__}: {error}"})
            raise
        return
    existed = args.run_dir.exists() and any(args.run_dir.iterdir())
    if existed and not args.resume:
        parser.error("Use a fresh output directory, or --resume for the exact frozen protocol")
    if args.resume and not (args.run_dir / "protocol.json").exists():
        parser.error("No frozen population exists to resume")
    if shutil.disk_usage(ROOT).free < 5*1024**3:
        raise RuntimeError("Insufficient project SSD space")
    with queue_lock(args.run_dir):
        if existed:
            if read_json(args.run_dir / "protocol.json") != frozen:
                raise RuntimeError("Cannot resume with changed configuration or numerical sources")
        else:
            write_json(args.run_dir / "protocol.json", frozen)
            write_json(args.run_dir / "storage.json", dict(root=str(ROOT), free_bytes=shutil.disk_usage(ROOT).free,
                       tmp=os.environ["TMPDIR"], cache=os.environ["XDG_CACHE_HOME"]))
        from scripts.gpu2_monitor import run_monitored
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--config", str(args.config),
                   "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                      python=ROOT / "envs/jaxaht/bin/python")


if __name__ == "__main__":
    main()
