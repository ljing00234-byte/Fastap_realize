"""Persistent monitored LBF FCP population orchestration; no alternate PPO."""
import json
import os
from pathlib import Path
import time

from .fcp_manifest import sha256, upstream_candidate_save, publish_pool


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(run_dir, args, protocol):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from .config import LBFConfig
    from .environment import LBFEnvironment
    from .agents import AgentConfig, LBFAgent
    from .fcp_training import LBFFCPTrainer
    from .checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent, tree_digest
    from .evaluation import build_evaluator
    from hsp_gpu.training import PPOConfig, value_moments
    from hsp_gpu.runner import _host, _finite

    if jax.default_backend() != "gpu":
        raise RuntimeError("LBF FCP requires the monitored GPU")
    native_checks = None
    if args.action == "check":
        import unittest
        tests_root = Path(__file__).resolve().parents[1] / "tests"
        suite = unittest.defaultTestLoader.discover(str(tests_root), pattern="test_lbf_gpu_environment.py")
        with (run_dir / "native_environment_tests.log").open("w") as stream:
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        native_checks = dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                             skipped=len(result.skipped), passed=result.wasSuccessful() and not result.skipped and result.testsRun >= 14)
        write(run_dir / "native_environment_tests.json", native_checks)
        if not native_checks["passed"]:
            raise AssertionError("Native LBF cooperative LOAD, food completion, terminal/autoreset interface checks failed")
        jax.clear_caches()
    requested = protocol["configuration"]
    cfg = PPOConfig(**requested["ppo"])
    env = LBFEnvironment(LBFConfig.from_dict(requested["environment"]))
    agent = LBFAgent(AgentConfig(**requested["agent"]), env.obs_shape[0], 2 * env.obs_shape[0], env.action_dim)
    trainer = LBFFCPTrainer(agent, env, cfg, member_seeds=requested["member_seeds"],
        member_target_updates=protocol["updates_per_member"], gradient_microbatch_size=requested["gradient_microbatch_size"])
    state = trainer.initialize()
    candidates = {str(i): [] for i in range(1, 13)}
    histories = {str(i): [] for i in range(1, 13)}
    effective = dict(configuration=requested, source_sha256=protocol["source_sha256"])
    if args.resume:
        state = load_checkpoint(args.resume, state, effective)
        metadata = json.loads(Path(str(args.resume) + ".json").read_text())
        snapshot = Path(str(args.resume) + ".selection.json")
        if sha256(snapshot) != metadata["selection_sha256"]:
            raise ValueError("LBF population candidate history changed")
        saved = json.loads(snapshot.read_text())
        candidates, histories = saved["candidates"], saved["return_history"]
        for i in range(1, 13):
            steps = int(state.member_updates[i - 1]) * cfg.steps_per_update
            if any(row["environment_steps"] > steps for row in candidates[str(i)] + histories[str(i)]):
                raise ValueError("Resume selection/history extends beyond saved member state")
    if int(state.update_count) > protocol["target_updates"]:
        raise ValueError("Checkpoint exceeds the configured population budget")
    finalizing = int(state.update_count) == protocol["target_updates"]
    if finalizing and args.action != "train":
        raise ValueError("A completed checkpoint can only resume final evaluation/publication")
    if any(not isinstance(x, jax.Array) or any(d.platform != "gpu" for d in x.devices()) for x in jax.tree.leaves(state)):
        raise AssertionError("Population state must remain on GPU")
    if finalizing:
        write(run_dir / "checks.json", dict(status="restored_for_finalization",
            all_state_arrays_on_gpu=True, formal_updates_already_complete=True, executed_training_updates=0))
    else:
        executable = trainer._compiled_update.lower(state).compile()
        memory = executable.memory_analysis()
        if memory is None:
            raise RuntimeError("Compiler memory analysis unavailable")
        estimate = memory.argument_size_in_bytes + memory.output_size_in_bytes + memory.temp_size_in_bytes - memory.alias_size_in_bytes
        allocator = (args.expected_peak_mib - args.allocator_overhead_mib) * 1024**2
        profile = dict(format="lbf-fcp-memory-profile-v1", estimated_execution_device_bytes=int(estimate),
            allocator_budget_bytes=allocator, expected_process_peak_mib=args.expected_peak_mib,
            within_compiler_budget=estimate + 128 * 1024**2 <= allocator,
            runtime_peak_verified=False, executed_training_updates=0)
        write(run_dir / "memory_profile.json", profile)
        if not profile["within_compiler_budget"]:
            raise RuntimeError("LBF FCP compiler estimate exceeds the declared allocator budget")
        if args.action == "profile":
            write(run_dir / "status.json", dict(status="profile_complete", within_compiler_budget=True,
                                                 runtime_peak_verified=False, environment_steps=0))
            return

        # Discarded repeated updates verify the real production shape and restore
        # path before a single official training step is admitted.
        write(run_dir / "status.json", dict(status="checking"))
        initial_digest = tree_digest(state)
        left, lm = executable(state)
        right, rm = executable(state)
        jax.block_until_ready((left, right, lm, rm))
        if not _finite((left, right, lm, rm)) or not bool(lm["finite_rollout"]):
            raise AssertionError("Nonfinite LBF rollout/update or invalid native action")
        for a, b in zip(jax.tree.leaves((left, lm)), jax.tree.leaves((right, rm)), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-5, rtol=2e-5)
        for field in ("rngs", "member_updates", "update_count", "environment_steps", "env_states", "observations", "episode_returns"):
            if tree_digest(getattr(left, field)) != tree_digest(getattr(right, field)):
                raise AssertionError("Repeat execution changed environment/RNG/counters")
        smoke_path = run_dir / "checks" / "state.msgpack"
        save_checkpoint(smoke_path, left, effective)
        restored = load_checkpoint(smoke_path, left, effective)
        if tree_digest(restored) != tree_digest(left) or tree_digest(state) != initial_digest:
            raise AssertionError("Full state restoration or discarded-check isolation failed")
        checks = dict(status="passed", production_shape=True, all_state_arrays_on_gpu=True,
            native_environment_checks=native_checks,
            complete_state_roundtrip=True, input_state_unchanged=True, repeated_update_numerical_agreement=True,
            repeated_update_bitwise_exact=tree_digest((left, lm)) == tree_digest((right, rm)),
            observation_storage="float32_signed_native_vector", shared_ppo_optimizer_inherited=True,
            discarded_check_environment_steps=2 * cfg.steps_per_update,
            native_episode_horizon=env.horizon, ppo_rollout_length=cfg.rollout_length)
        write(run_dir / "checks.json", checks)
        del left, right, lm, rm, restored
        if args.action == "check":
            write(run_dir / "status.json", dict(status="check_complete", checks_passed=True, environment_steps=0))
            return

    evaluator = build_evaluator(env, agent, episodes_per_role=requested["evaluation_episodes_per_role"], include_controls=True)
    started, durations = time.monotonic(), []
    write(run_dir / "status.json", dict(status="training", target_environment_steps=protocol["target_environment_steps"]))
    checkpoint = Path(args.resume) if finalizing else None
    while int(state.update_count) < protocol["target_updates"]:
        before = time.monotonic()
        state, metrics = executable(state)
        jax.block_until_ready((state, metrics))
        seconds = time.monotonic() - before
        if not _finite((state.policies, metrics)) or not bool(metrics["finite_rollout"]):
            raise FloatingPointError("Invalid population training state/metrics")
        values = _host(metrics)
        member, member_update = int(values["member_index"]) + 1, int(values["member_update"])
        update, steps = int(state.update_count), int(state.environment_steps)
        durations.append(seconds)
        row = dict(update=update, environment_steps=steps, update_seconds=seconds, metrics=values,
            target_updates=protocol["target_updates"], estimated_remaining_seconds=(protocol["target_updates"] - update) *
            float(np.median(durations[-30:])))
        with (run_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write(run_dir / "progress.json", row)
        histories[str(member)].append(dict(environment_steps=member_update * cfg.steps_per_update,
                                           task_return=float(values["task_return"])))
        if upstream_candidate_save("fcp", global_update_index=update - 1, member_update_index=member_update - 1,
            total_updates=protocol["target_updates"], member_target_updates=protocol["updates_per_member"], population_size=12):
            policy = jax.tree.map(lambda x: x[member - 1], state.policies)
            mean, variance = value_moments(policy.value_norm, cfg.value_norm_epsilon, cfg.value_norm_variance_floor)
            model = run_dir / "members" / f"member_{member:02d}" / f"update_{member_update:06d}.msgpack"
            export_agent(model, policy.parameters(), agent, role="shared_self_play",
                provenance=dict(method="fcp", purpose="training_pool", member_id=member,
                    member_seed=requested["member_seeds"][member - 1], environment=requested["environment"],
                    environment_steps=member_update * cfg.steps_per_update, source_sha256=protocol["source_sha256"],
                    shared_policy_both_seats=True, official_lbf_reproduction=False),
                value_normalization=dict(enabled=cfg.use_value_norm, mean=float(mean), variance=float(variance)))
            candidates[str(member)].append(dict(environment_steps=member_update * cfg.steps_per_update,
                model_path=str(model), task_return=float(values["task_return"])))
            write(run_dir / "candidates.json", candidates)
            write(run_dir / "return_history.json", histories)
        if update % requested["checkpoint_interval"] == 0 or member_update == protocol["updates_per_member"]:
            checkpoint = run_dir / "checkpoints" / f"update_{update:06d}.msgpack"
            metadata = save_checkpoint(checkpoint, state, effective)
            selection = Path(str(checkpoint) + ".selection.json")
            write(selection, dict(candidates=candidates, return_history=histories))
            metadata["selection_sha256"] = sha256(selection)
            write(Path(str(checkpoint) + ".json"), metadata)
            write(run_dir / "latest_checkpoint.json", dict(path=str(checkpoint), update=update,
                environment_steps=steps, member_updates=_host(state.member_updates)))
        if member_update == protocol["updates_per_member"]:
            exported = Path(candidates[str(member)][-1]["model_path"])
            loaded, params, _ = load_agent(exported)
            if tree_digest(params) != tree_digest(trainer.parameters(state, member - 1)):
                raise AssertionError("Export roundtrip changed a population policy")
            evaluated = evaluator((params, params), seed=requested["evaluation_seed"])
            write(run_dir / "evaluations" / f"member_{member:02d}.json", evaluated)
        if update <= 3 or update % 12 == 0:
            print(json.dumps({k: v for k, v in row.items() if k != "metrics"}), flush=True)
    restored = load_checkpoint(checkpoint, state, effective)
    if tree_digest(restored) != tree_digest(state):
        raise AssertionError("Final population checkpoint roundtrip changed state")
    if not all(int(n) == protocol["updates_per_member"] for n in state.member_updates):
        raise AssertionError("Population completed before all members reached their budget")
    # A resumed run may inherit a member checkpoint written just before its
    # evaluation. Complete any missing frozen evaluations before publication.
    evaluation_paths = []
    for member in range(1, 13):
        path = run_dir / "evaluations" / f"member_{member:02d}.json"
        if not path.exists():
            final_export = Path(candidates[str(member)][-1]["model_path"])
            _, parameters, _ = load_agent(final_export)
            write(path, evaluator((parameters, parameters), seed=requested["evaluation_seed"]))
        evaluation_paths.append(path)
    # Finalization-only restores skip the training loop; materialize its
    # checksummed selection snapshot and recovery pointer in this run as well.
    write(run_dir / "candidates.json", candidates)
    write(run_dir / "return_history.json", histories)
    write(run_dir / "latest_checkpoint.json", dict(path=str(checkpoint), update=int(state.update_count),
        environment_steps=int(state.environment_steps), member_updates=_host(state.member_updates)))
    pool = publish_pool(run_dir / "selected_pool.json", candidates, histories, protocol,
                         [run_dir / "protocol.json", run_dir / "candidates.json", run_dir / "return_history.json", *evaluation_paths])
    from .fcp_manifest import validate_pool, ROOT
    published = ROOT / "outputs/lbf_fcp/pools/fcp36.json"
    canonical = {**pool, "source_sha256": {**pool["source_sha256"], str(run_dir / "selected_pool.json"): sha256(run_dir / "selected_pool.json")}}
    if published.exists():
        if json.loads(published.read_text()) != canonical:
            raise ValueError("Refusing to overwrite a different canonical LBF FCP pool")
    else:
        write(published, canonical)
    validate_pool(published)
    write(run_dir / "status.json", dict(status="complete", target_complete=True, pool_count=pool["count"],
        environment_steps=int(state.environment_steps), member_environment_steps=_host(state.member_updates * cfg.steps_per_update),
        selected_pool=str(run_dir / "selected_pool.json"), published_pool=str(published),
        seconds=time.monotonic() - started, convergence_verified=False))
