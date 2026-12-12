"""LBF FCP ego orchestration; PPO/GAE/optimizer remain the existing trainer."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import time

from .fcp_ego_protocol import read, sha256, write_json, verify_files, summarize_evaluation


def run(run_dir, args, protocol):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from .config import LBFConfig
    from .environment import LBFEnvironment
    from .checkpoints import load_agent as load_partner, tree_digest
    from .ego_agents import EgoAgentConfig, RecurrentLBFAgent
    from .ego_training import LBFFrozenPoolEgoTrainer
    from .ego_evaluation import build_ego_evaluator
    from .ego_checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent
    from hsp_gpu.training import PPOConfig, value_moments
    from hsp_gpu.runner import _finite, _host
    from hsp_gpu.ego_runner import RollingPartnerMonitor

    if jax.default_backend() != "gpu":
        raise RuntimeError("LBF simulation, policy inference and training require monitored GPU execution")
    cfg, run_dir = protocol["configuration"], Path(run_dir)
    started = time.monotonic()
    verify_files(protocol)
    env = LBFEnvironment(LBFConfig.from_dict(cfg["environment"]))
    ego = RecurrentLBFAgent(EgoAgentConfig(**cfg["agent"]), env.obs_shape[0], env.action_dim)
    partner, _, _ = load_partner(protocol["partners"][0]["path"])
    actors = [load_partner(entry["path"])[1]["actor"] for entry in protocol["partners"]]
    pool = jax.tree.map(lambda *items: jnp.stack(items), *actors)
    del actors
    pool_digest = tree_digest(pool)
    ppo = PPOConfig(**cfg["ppo"])
    trainer = LBFFrozenPoolEgoTrainer(ego, partner, env, ppo, pool,
        shaping_horizon=cfg["shaping_horizon"], recurrent_chunk_length=cfg["recurrent_chunk_length"],
        gradient_accumulation_chunks=cfg["execution"]["gradient_accumulation_chunks"],
        compact_rollout_observations=False)
    state = trainer.initialize(jax.random.PRNGKey(cfg["seed"]))
    best = None
    if args.resume is not None:
        state = load_checkpoint(args.resume, state, protocol)
        metadata = read(str(args.resume) + ".json")
        snapshot = Path(str(args.resume) + ".selection.json")
        if sha256(snapshot) != metadata.get("selection_sha256"):
            raise ValueError("Resume selection snapshot checksum mismatch")
        best = read(snapshot)
        if best is not None and (best["update"] > int(state.update_count) or best["validation_seed"] != cfg["validation"]["seed"]):
            raise ValueError("Resume selection snapshot is incompatible")
        write_json(run_dir / "resume_audit.json", dict(source_checkpoint=str(args.resume),
            full_state_restored=True, optimizer_value_norm_rng_carry_environment_partner_pool_and_counters_restored=True,
            update=int(state.update_count), environment_steps=int(state.environment_steps)))
    initial_updates = int(state.update_count)
    if initial_updates > protocol["target_updates"]:
        raise ValueError("Checkpoint exceeds the full training budget")
    if tree_digest(state.partner_actor_params) != pool_digest:
        raise ValueError("Restored checkpoint contains a different frozen pool")
    if any(not isinstance(x, jax.Array) or any(d.platform != "gpu" for d in x.devices()) for x in jax.tree.leaves(state)):
        raise RuntimeError("All numerical training state must remain on GPU")
    write_json(run_dir / "runtime.json", dict(native_episode_horizon=env.horizon, ppo_rollout_length=ppo.rollout_length,
        requested_environment_steps=cfg["total_environment_steps"], executable_environment_steps=protocol["actual_environment_steps"],
        budget_remainder_environment_steps=protocol["dropped_remainder_environment_steps"],
        target_updates=protocol["target_updates"], initial_update=initial_updates, frozen_pool_tree_sha256=pool_digest,
        observation_storage="float32 vectors including negative values", dense_shaping=False, convergence_verified=False))

    if args.action == "profile":
        write_json(run_dir / "status.json", dict(status="compiling_memory_profile"))
        jax.block_until_ready(state)
        memory = trainer._compiled_update.lower(state).compile().memory_analysis()
        if memory is None:
            raise RuntimeError("Compiler memory estimate is unavailable")
        sizes = {name: int(getattr(memory, name)) for name in (
            "argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes")}
        execution_bytes = sizes["argument_size_in_bytes"] + sizes["output_size_in_bytes"] + sizes["temp_size_in_bytes"] - sizes["alias_size_in_bytes"]
        allocator = (int(os.environ["FASTAP_EXPECTED_PEAK_MIB"]) - args.allocator_overhead_mib) * 1024 ** 2
        profile = dict(format="lbf-fcp-ego-compiler-memory-v1", sizes=sizes,
            estimated_execution_device_bytes=execution_bytes, allocator_budget_bytes=allocator,
            expected_process_peak_mib=args.expected_peak_mib, memory_margin_mib=128,
            within_compiler_budget=execution_bytes + 128 * 1024 ** 2 <= allocator,
            executed_training_updates=0, runtime_peak_verified=False)
        write_json(run_dir / "memory_profile.json", profile)
        write_json(run_dir / "status.json", dict(status="profile_complete", **profile))
        return

    # The startup check discards diagnostic outputs and does not advance the
    # formal state, its RNG, its shaping clock or its scientific step budget.
    write_json(run_dir / "status.json", dict(status="checking", environment_steps=int(state.environment_steps)))
    initial_digest = tree_digest(state)
    diagnostic_checkpoint = run_dir / "checks" / "input.msgpack"
    save_checkpoint(diagnostic_checkpoint, state, protocol)
    restored = load_checkpoint(diagnostic_checkpoint, state, protocol)
    if tree_digest(restored) != initial_digest:
        raise AssertionError("Full LBF ego checkpoint roundtrip changed training state")
    left, left_metrics = trainer.update(state)
    right, right_metrics = trainer.update(restored)
    jax.block_until_ready((left, right, left_metrics, right_metrics))
    if not _finite((left, left_metrics, right, right_metrics)):
        raise FloatingPointError("Nonfinite startup replay")
    for a, b in zip(jax.tree.leaves((left, left_metrics)), jax.tree.leaves((right, right_metrics)), strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-6)
    exact_fields = ("rng", "env_state", "observations", "partner_indices", "role_flip", "update_count",
                    "environment_steps", "partner_actor_params", "rnn_masks")
    if any(tree_digest(getattr(left, key)) != tree_digest(getattr(right, key)) for key in exact_fields):
        raise AssertionError("Startup replay changed environment, RNG or frozen partner assignments")
    if tree_digest(state) != initial_digest or tree_digest(left.partner_actor_params) != pool_digest:
        raise AssertionError("Startup check modified input state or frozen partners")
    checks = dict(checkpoint_roundtrip=True, next_update_numerical_replay=True,
                  exact_environment_rng_assignments=True, all_state_arrays_on_gpu=True,
                  frozen_partner_unchanged=True, original_training_state_unchanged=True,
                  discarded_diagnostic_environment_steps=2 * ppo.steps_per_update,
                  observation_storage_max_error=float(left_metrics["observation_storage_max_error"]))
    if checks["observation_storage_max_error"] != 0:
        raise AssertionError("LBF observation storage changed native values")
    write_json(run_dir / "startup_checks.json", checks)
    del left, right, left_metrics, right_metrics, restored
    if args.action == "check":
        evaluator = build_ego_evaluator(env, ego, partner, episodes_per_role=2)
        measured = evaluator(trainer.parameters(state), {"actor": jax.tree.map(lambda x: x[0], pool)}, seed=cfg["validation"]["seed"])
        write_json(run_dir / "check_evaluation.json", measured)
        write_json(run_dir / "status.json", dict(status="check_complete", environment_steps=int(state.environment_steps),
            executed_training_updates=0, checks=checks, simulation_inference_training_on_gpu=True))
        return

    validation_evaluator = build_ego_evaluator(env, ego, partner, episodes_per_role=cfg["validation"]["episodes_per_role"])
    final_evaluator = None
    monitor = RollingPartnerMonitor(protocol["partner_ids"], cfg["monitoring"]["rolling_window_updates"])
    durations = deque(maxlen=50)
    initial_ego_digest = tree_digest(trainer.parameters(state))

    def export(current, path, *, selection):
        mean, variance = value_moments(current.train_state.value_norm, ppo.value_norm_epsilon, ppo.value_norm_variance_floor)
        export_agent(path, trainer.parameters(current), ego,
            provenance=dict(protocol=protocol, update=int(current.update_count), environment_steps=int(current.environment_steps),
                            selection=selection, convergence_verified=False),
            value_normalization=dict(enabled=ppo.use_value_norm, mean=float(mean), variance=float(variance)))
        return dict(path=str(path), payload_sha256=sha256(path), metadata_path=str(path) + ".json", metadata_sha256=sha256(str(path) + ".json"))

    def evaluate(parameters, evaluator, *, seed, purpose, update, steps, export_identity=None):
        before_rng = tree_digest(state.rng)
        cells = []
        for index, entry in enumerate(protocol["partners"]):
            actor = jax.tree.map(lambda x: x[index], pool)
            cell = evaluator(parameters, {"actor": actor}, seed=seed)
            cell.update(format="lbf-fcp-recurrent-ego-evaluation-v1",
                        logical_roles={"0": "frozen_fcp_partner", "1": "ego"},
                        partner_id=entry["seed"], member_id=entry["member_id"], checkpoint_tag=entry["checkpoint_tag"],
                        partner_payload_sha256=entry["payload_sha256"])
            cells.append(cell)
        if tree_digest(state.rng) != before_rng:
            raise AssertionError("Evaluation changed training RNG")
        return dict(format="lbf-fcp-ego-pool-evaluation-v1", purpose=purpose, evaluation_seed=seed,
            update=update, training_environment_steps=steps, partners=cells, ego_export=export_identity,
            **summarize_evaluation(cells), all_partners_frozen=True, training_rng_unchanged=True,
            generalization_verified=False, convergence_verified=False,
            interpretation="Training-partner cooperation; full collection is determined by food state, separately for each ego seat.")

    def checkpoint(current):
        path = run_dir / "checkpoints" / f"update_{int(current.update_count):06d}.msgpack"
        metadata = save_checkpoint(path, current, protocol)
        snapshot = Path(str(path) + ".selection.json")
        write_json(snapshot, best)
        metadata["selection_sha256"] = sha256(snapshot)
        write_json(str(path) + ".json", metadata)
        write_json(run_dir / "latest_checkpoint.json", dict(path=str(path), update=int(current.update_count),
                   environment_steps=int(current.environment_steps)))
        return path

    write_json(run_dir / "status.json", dict(status="training", environment_steps=int(state.environment_steps)))
    while int(state.update_count) < protocol["target_updates"]:
        before = time.monotonic()
        state, metrics = trainer.update(state)
        jax.block_until_ready((state, metrics))
        elapsed = time.monotonic() - before
        if not _finite((state.train_state, metrics)):
            raise FloatingPointError("Nonfinite ego update")
        update, steps = int(state.update_count), int(state.environment_steps)
        host = _host(metrics)
        if host["observation_storage_max_error"] != 0 or host["dense_reward_mean"] != 0:
            raise AssertionError("LBF training changed native observations or added dense reward")
        if update > initial_updates + 1:
            durations.append(elapsed)
        row = dict(update=update, environment_steps=steps, target_updates=protocol["target_updates"],
            requested_environment_steps=cfg["total_environment_steps"], executable_target_environment_steps=protocol["actual_environment_steps"],
            update_seconds=elapsed, metrics=host, rolling_partner_metrics=monitor.append(host),
            estimated_remaining_training_seconds=(protocol["target_updates"] - update) * sum(durations) / len(durations) if durations else None)
        with (run_dir / "metrics.jsonl").open("a") as stream:
            import json
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(run_dir / "progress.json", row)
        at_validation = update % cfg["validation"]["interval_updates"] == 0 or update == protocol["target_updates"]
        if at_validation:
            measured = evaluate(trainer.parameters(state), validation_evaluator, seed=cfg["validation"]["seed"],
                purpose="checkpoint_selection_validation", update=update, steps=steps)
            path = run_dir / "validation_evaluations" / f"update_{update:06d}.json"
            write_json(path, measured)
            score = [measured["summary"]["mean_team_return"], measured["summary"]["success_rate"]]
            if best is None or tuple(score) > tuple(best["selection_score"]):
                identity = export(state, run_dir / "agents" / "validation_selected" / f"update_{update:06d}.msgpack",
                                  selection="independent_validation_native_team_return")
                best = dict(update=update, environment_steps=steps, validation_seed=cfg["validation"]["seed"],
                            validation_path=str(path), selection_score=score, ego_export=identity)
            write_json(run_dir / "best_checkpoint.json", best)
            with (run_dir / "validation_metrics.jsonl").open("a") as stream:
                import json
                stream.write(json.dumps(dict(update=update, environment_steps=steps, **measured["summary"],
                    by_ego_physical_agent=measured["by_ego_physical_agent"], validation_path=str(path))) + "\n")
        if update % cfg["checkpoint_interval"] == 0 or at_validation:
            if tree_digest(state.partner_actor_params) != pool_digest:
                raise AssertionError("Frozen partner was changed during optimization")
            checkpoint(state)
        if update <= initial_updates + 3 or update % 16 == 0 or update == protocol["target_updates"]:
            print(dict(update=update, environment_steps=steps, seconds=elapsed,
                       task_return=host["completed_episode_task_return_mean"]), flush=True)

    final_checkpoint = checkpoint(state)
    restored = load_checkpoint(final_checkpoint, state, protocol)
    if tree_digest(restored) != tree_digest(state):
        raise AssertionError("Final checkpoint roundtrip changed state")
    del restored
    identity = export(state, run_dir / "agents" / "ego.msgpack", selection="final_state")
    restored_agent, restored_params, _ = load_agent(identity["path"])
    if tree_digest(restored_params) != tree_digest(trainer.parameters(state)):
        raise AssertionError("Final export roundtrip changed parameters")
    verify_files(protocol)
    write_json(run_dir / "validation.json", dict(all_state_arrays_on_gpu=True, frozen_partner_unchanged=True,
        checkpoint_roundtrip=True, export_roundtrip=True, full_training_state_saved=True,
        ego_parameters_changed=tree_digest(trainer.parameters(state)) != initial_ego_digest,
        environment_steps=int(state.environment_steps), startup_checks=checks))
    write_json(run_dir / "status.json", dict(status="evaluating", environment_steps=int(state.environment_steps)))
    final_evaluator = build_ego_evaluator(env, restored_agent, partner, episodes_per_role=cfg["final_eval_episodes_per_role"])
    measured = evaluate(restored_params, final_evaluator, seed=cfg["evaluation_seed"], purpose="final_state_test",
        update=int(state.update_count), steps=int(state.environment_steps), export_identity=identity)
    write_json(run_dir / "evaluation.json", measured)
    if best is None:
        raise AssertionError("Final validation failed to create a selected checkpoint")
    best_identity = best["ego_export"]
    if sha256(best_identity["path"]) != best_identity["payload_sha256"] or sha256(best_identity["metadata_path"]) != best_identity["metadata_sha256"]:
        raise ValueError("Validation-selected export changed")
    selected_agent, selected_params, _ = load_agent(best_identity["path"])
    selected_evaluator = build_ego_evaluator(env, selected_agent, partner, episodes_per_role=cfg["final_eval_episodes_per_role"])
    measured = evaluate(selected_params, selected_evaluator, seed=cfg["evaluation_seed"], purpose="validation_selected_model_test",
        update=best["update"], steps=best["environment_steps"], export_identity=best_identity)
    measured["selection"] = best
    write_json(run_dir / "evaluation_best.json", measured)
    write_json(run_dir / "status.json", dict(status="complete", target_complete=int(state.update_count) == protocol["target_updates"],
        seed=cfg["seed"], environment_steps=int(state.environment_steps), target_updates=protocol["target_updates"],
        checkpoint=str(final_checkpoint), export=identity["path"], seconds=time.monotonic() - started,
        convergence_verified=False, generalization_verified=False))
