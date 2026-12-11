"""Host orchestration for one recurrent ego, with immutable partner provenance."""
from __future__ import annotations

import hashlib
import json
import os
from collections import deque
from pathlib import Path
import time

from .runner import _finite, _host, run_checks, write_json


def monitoring_options(configuration):
    """Validate host-side reporting controls without importing a GPU framework."""
    options = dict(configuration.get("validation", {}))
    defaults = dict(interval_updates=0, episodes_per_placement=8, seed=20001, chunk_size=4)
    if set(options) - set(defaults):
        raise ValueError(f"Unknown validation settings: {sorted(set(options) - set(defaults))}")
    defaults.update(options)
    for name in ("interval_updates", "episodes_per_placement", "seed", "chunk_size"):
        value = defaults[name]
        if type(value) is not int or value < (0 if name in ("interval_updates", "seed") else 1):
            raise ValueError(f"Invalid validation {name}")
    if defaults["chunk_size"] > 4:
        raise ValueError("Validation chunk_size must remain within the evaluator memory budget")
    if defaults["interval_updates"] and defaults["seed"] == configuration["evaluation_seed"]:
        raise ValueError("Validation and final test must use different seeds")
    monitor = configuration.get("monitoring", {})
    if set(monitor) - {"rolling_window_updates"}:
        raise ValueError("Unknown monitoring settings")
    window = monitor.get("rolling_window_updates", 20)
    if type(window) is not int or window < 1:
        raise ValueError("rolling_window_updates must be a positive integer")
    return defaults, window


class RollingPartnerMonitor:
    """Episode-weighted recent statistics; absent observations remain null."""

    def __init__(self, partner_ids, window_updates):
        self.partner_ids = list(partner_ids)
        self.window_updates = window_updates
        self.rows = deque(maxlen=window_updates)

    def append(self, metrics):
        fields = ("partner_episode_counts", "partner_task_return_sums",
                  "partner_shaping_return_sums", "partner_success_counts")
        counts = metrics[fields[0]]
        if len(counts) != len(self.partner_ids) or any(len(x) != 2 for x in counts):
            raise ValueError("Partner monitor requires partner×physical-seat statistics")
        # Legacy runs have no separated shaping episode totals. Do not invent
        # zero-valued observations when displaying a resumed history.
        row = {name: metrics.get(name) for name in fields}
        self.rows.append(row)
        rows = []
        for index, partner_id in enumerate(self.partner_ids):
            for seat in (0, 1):
                count = sum(item[fields[0]][index][seat] for item in self.rows)
                task = sum(item[fields[1]][index][seat] for item in self.rows)
                successes = sum(item[fields[3]][index][seat] for item in self.rows)
                known_shaping = all(item[fields[2]] is not None for item in self.rows)
                shaping = sum(item[fields[2]][index][seat] for item in self.rows) if known_shaping else None
                rows.append(dict(partner_id=partner_id, ego_physical_player=seat, episodes=int(count),
                                 task_return_mean=task / count if count else None,
                                 shaping_return_mean=shaping / count if count and known_shaping else None,
                                 delivery_success_rate=successes / count if count else None))
        return dict(window_updates=len(self.rows), maximum_window_updates=self.window_updates,
                    statistics="completed episodes weighted by count", partner_placements=rows)


def evaluation_by_seat(report):
    """Aggregate complete episodes by ego seat, without mixing role numbering."""
    totals = {seat: dict(episodes=0, successful_episodes=0, task_return_sum=0.) for seat in (0, 1)}
    for partner in report["partners"]:
        for placement in partner["placements"].values():
            seat = placement["ego_physical_player"]
            if seat not in totals:
                raise ValueError("Invalid physical ego seat in evaluation")
            returns = placement["task_returns"]
            target = totals[seat]
            target["episodes"] += len(returns)
            target["successful_episodes"] += sum(value >= 20 for value in returns)
            target["task_return_sum"] += sum(returns)
    for target in totals.values():
        count = target["episodes"]
        target["task_return_mean"] = target.pop("task_return_sum") / count if count else None
        target["delivery_success_rate"] = target["successful_episodes"] / count if count else None
    return {str(seat): totals[seat] for seat in (0, 1)}


def validation_selection_score(evaluation):
    """Select on native return, with success rate as a deterministic tie break."""
    return (float(evaluation["task_return_mean"]), float(evaluation["delivery_success_rate"]))


def publish_checkpoint_selection(run_dir, checkpoint, best, update, steps):
    """Publish a resumable pointer only after its selection snapshot is durable."""
    selection_snapshot = Path(str(checkpoint) + ".selection.json")
    write_json(selection_snapshot, best)
    metadata_path = Path(str(checkpoint) + ".json")
    metadata = json.loads(metadata_path.read_text())
    metadata["selection_sha256"] = hashlib.sha256(selection_snapshot.read_bytes()).hexdigest()
    write_json(metadata_path, metadata)
    write_json(run_dir / "latest_checkpoint.json", dict(path=str(checkpoint), update=update, environment_steps=steps))


def rollout_observation_bytes(configuration, observation_shape):
    """Storage lower bound, excluding activations, compiler copies and CUDA."""
    height, width, channels = observation_shape
    transitions = configuration["ppo"]["num_envs"] * configuration["ppo"]["rollout_length"]
    compact = configuration.get("execution", {}).get("compact_rollout_observations", False)
    # Ego observation + centralized critic: two observations and two ID planes.
    channels_stored = 3 * channels if compact else 3 * channels + 2
    return transitions * height * width * channels_stored * (1 if compact else 4)


def run(run_dir, args, protocol):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from flax import serialization
    from .agents import AgentConfig
    from .checkpoints import load_agent as load_partner, tree_digest
    from .ego_agents import RecurrentHSPAgent
    from .ego_training import FrozenPoolEgoTrainer
    from .ego_checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent
    from .environment import HSPEnvironment
    from .training import PPOConfig, value_moments

    if jax.default_backend() != "gpu":
        raise RuntimeError("Ego simulation, inference and learning require GPU")
    requested = protocol["configuration"]
    validation, rolling_window = monitoring_options(requested)
    write_json(run_dir / "status.json", dict(status="checking" if args.action == "check" else "initializing"))
    if args.action == "test":
        os.environ["HSP_POPULATION_GPU_TESTS"] = "1"
        os.environ["HSP_SCRIPT_RESPONSE_GPU_TESTS"] = "1"
        patterns = getattr(args, "test_patterns", None) or ("test_hsp_ego_agents.py", "test_hsp_ego_training.py",
                    "test_overcooked_population.py", "test_overcooked_script_evaluation.py", "test_overcooked_script_response.py")
        results = run_checks(run_dir, patterns=patterns)
        test_sources = {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                        for pattern in patterns for p in (Path(__file__).resolve().parents[1]/"tests").glob(pattern)}
        write_json(run_dir / "status.json", dict(status="gpu_tests_complete", action="test", results=results,
                                                 test_source_sha256=test_sources))
        return
    if args.action == "check":
        run_checks(run_dir, patterns=("test_hsp_ego_agents.py", "test_hsp_ego_training.py"))
    started = time.monotonic()
    env = HSPEnvironment(horizon=requested["horizon"])
    ego = RecurrentHSPAgent(AgentConfig(**requested["agent"]), env.obs_shape, env.action_dim,
                            critic_extra_channels=requested["critic_extra_channels"])
    partner, template, _ = load_partner(protocol["partners"][0]["path"])
    actors = []
    for entry in protocol["partners"]:
        payload = Path(entry["path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry["payload_sha256"]:
            raise ValueError("Frozen partner changed after source validation")
        params = serialization.from_bytes(template, payload)
        actors.append(jax.tree.map(jnp.asarray, params["actor"]))
    pool = jax.tree.map(lambda *values: jnp.stack(values), *actors)
    del actors, template, params
    original_partner_digest = tree_digest(pool)
    ppo = PPOConfig(**requested["ppo"])
    trainer = FrozenPoolEgoTrainer(ego, partner, env, ppo, pool,
                                   shaping_horizon=requested["shaping_horizon"],
                                   recurrent_chunk_length=requested["recurrent_chunk_length"],
                                   gradient_accumulation_chunks=requested.get("execution", {}).get(
                                       "gradient_accumulation_chunks", 0),
                                   compact_rollout_observations=requested.get("execution", {}).get(
                                       "compact_rollout_observations", False))
    state = trainer.initialize(jax.random.PRNGKey(requested["seed"]))
    # Source/pool bytes, rather than an output path or segment endpoint, define
    # the resumable experiment. A short preflight can continue without reset.
    effective = dict(configuration=requested, partner_seeds=protocol["partner_seeds"],
                     input_sha256=protocol["input_sha256"], source_sha256=protocol["source_sha256"])
    if args.resume is not None:
        state = load_checkpoint(args.resume, state, effective)
        # load_checkpoint verifies payload/protocol/counters; record full-state
        # preservation explicitly, including optimizer, ValueNorm and RNG.
        write_json(run_dir / "resume_audit.json", dict(
            source_checkpoint=str(args.resume), full_serialized_state_restored=True,
            restored_fields=list(state.__dataclass_fields__),
            optimizer_states_restored=True, value_norm_restored=True, rng_restored=True,
            shaping_progress_from_environment_steps=True, environment_steps=int(state.environment_steps),
            update_count=int(state.update_count), shaping_horizon=requested["shaping_horizon"]))
    initial_updates = int(state.update_count)
    if initial_updates > args.updates:
        raise ValueError("Resume state is beyond this segment endpoint")
    if tree_digest(state.partner_actor_params) != original_partner_digest:
        raise ValueError("Resume checkpoint contains different frozen partners")
    for leaf in jax.tree.leaves(state):
        if not isinstance(leaf, jax.Array) or any(device.platform != "gpu" for device in leaf.devices()):
            raise AssertionError("Training state contains non-GPU array leaves")
    target_updates = requested["total_environment_steps"] // ppo.steps_per_update
    provenance = dict(configuration=effective, target_updates=target_updates,
                      target_environment_steps=requested["total_environment_steps"],
                      executable_target_environment_steps=target_updates * ppo.steps_per_update,
                      budget_remainder_environment_steps=requested["total_environment_steps"] % ppo.steps_per_update,
                      segment_endpoint_updates=args.updates, resume_from=str(args.resume) if args.resume else None,
                      initial_update_count=initial_updates, frozen_partner_tree_sha256=original_partner_digest,
                      scope=requested.get("scope", "biased18_only_recurrent_ego_not_full_HSP_S2"),
                      convergence_verified=False)
    write_json(run_dir / "config.json", provenance)
    if args.action == "profile":
        write_json(run_dir / "status.json", dict(status="compiling_memory_profile", action="profile"))
        jax.block_until_ready(state)
        compiled = trainer._compiled_update.lower(state).compile()
        memory = compiled.memory_analysis()
        if memory is None:
            raise RuntimeError("Compiler did not provide a memory analysis; do not admit training")
        fields = ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes",
                  "host_argument_size_in_bytes", "host_output_size_in_bytes", "host_temp_size_in_bytes",
                  "host_alias_size_in_bytes", "generated_code_size_in_bytes")
        sizes = {name: int(getattr(memory, name, 0)) for name in fields}
        device_total = (sizes["argument_size_in_bytes"] + sizes["output_size_in_bytes"]
                        + sizes["temp_size_in_bytes"] - sizes["alias_size_in_bytes"])
        peak_mib = int(os.environ["FASTAP_EXPECTED_PEAK_MIB"])
        overhead_mib = int(os.environ.get("FASTAP_ALLOCATOR_OVERHEAD_MIB", args.allocator_overhead_mib))
        margin_mib = 128
        allocator_bytes = (peak_mib - overhead_mib) * 1024 ** 2
        profile = dict(format="hsp-ego-compiler-memory-profile-v1", sizes=sizes,
                       estimated_execution_device_bytes=device_total, memory_margin_mib=margin_mib,
                       expected_process_peak_mib=peak_mib, allocator_overhead_mib=overhead_mib,
                       allocator_budget_bytes=allocator_bytes,
                       rollout_observation_storage_lower_bound_bytes=rollout_observation_bytes(requested, env.obs_shape),
                       within_compiler_budget=device_total + margin_mib * 1024 ** 2 <= allocator_bytes,
                       executed_training_updates=0, runtime_peak_verified=False,
                       caveat="Compiler estimates exclude CUDA context and may omit runtime/library workspace; monitored smoke is still required.")
        write_json(run_dir / "memory_profile.json", profile)
        write_json(run_dir / "status.json", dict(status="profile_complete", action="profile",
                   within_compiler_budget=profile["within_compiler_budget"], environment_steps=0,
                   runtime_peak_verified=False, seconds=time.monotonic() - started))
        print(json.dumps(profile), flush=True)
        return
    write_json(run_dir / "status.json", dict(status="training", action=args.action))
    durations = []
    iteration = 0
    initial_ego_digest = tree_digest(trainer.parameters(state))
    monitor = RollingPartnerMonitor(protocol["partner_seeds"], rolling_window)
    best = None
    if args.resume is not None:
        previous_run = Path(args.resume).parent.parent
        previous_metrics = previous_run / "metrics.jsonl"
        if previous_metrics.exists():
            with previous_metrics.open() as stream:
                history = deque((row for line in stream if line.strip()
                                 if (row := json.loads(line))["update"] <= initial_updates), maxlen=rolling_window)
            for row in history:
                monitor.append(row["metrics"])
        checkpoint_metadata = json.loads(Path(str(args.resume) + ".json").read_text())
        snapshot = Path(str(args.resume) + ".selection.json")
        previous_best = snapshot if snapshot.exists() else previous_run / "best_checkpoint.json"
        if snapshot.exists() and hashlib.sha256(snapshot.read_bytes()).hexdigest() != checkpoint_metadata.get("selection_sha256"):
            raise ValueError("Checkpoint validation-selection snapshot checksum mismatch")
        if previous_best.exists():
            best = json.loads(previous_best.read_text())
            if best is not None and best["validation_seed"] != validation["seed"]:
                raise ValueError("Resume changed the validation selection seed")
            if best is not None and best["update"] > initial_updates:
                raise ValueError("Cannot restore an earlier checkpoint without its historical validation-selection snapshot")
    from .ego_evaluation import RecurrentEgoEvaluator, evaluate_ego
    evaluator = RecurrentEgoEvaluator(ego, partner) if validation["interval_updates"] else None
    while int(state.update_count) < args.updates:
        before = time.monotonic()
        state, metrics = trainer.update(state)
        jax.block_until_ready((state, metrics))
        elapsed = time.monotonic() - before
        if not _finite((trainer.parameters(state), metrics)):
            raise FloatingPointError("Nonfinite ego training parameters or metrics")
        if iteration:
            durations.append(elapsed)
        iteration += 1
        update, steps = int(state.update_count), int(state.environment_steps)
        recent = float(np.mean(durations[-50:])) if durations else None
        host_metrics = _host(metrics)
        if host_metrics["observation_storage_max_error"] != 0:
            raise AssertionError("Compact rollout storage changed observation values")
        row = dict(update=update, environment_steps=steps, target_environment_steps=requested["total_environment_steps"],
                   executable_target_environment_steps=target_updates * ppo.steps_per_update,
                   target_updates=target_updates, segment_endpoint_updates=args.updates, update_seconds=elapsed,
                   first_update_includes_compile=iteration == 1,
                   estimated_remaining_seconds=(target_updates-update)*recent if recent else None,
                   estimated_segment_remaining_seconds=(args.updates-update)*recent if recent else None,
                   metrics=host_metrics, rolling_partner_metrics=monitor.append(host_metrics))
        with (run_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(run_dir / "progress.json", row)
        if iteration <= 3 or update % 10 == 0 or update == args.updates:
            print(json.dumps({key: value for key, value in row.items() if key != "metrics"}), flush=True)
        evaluate_now = bool(validation["interval_updates"] and
                            (update % validation["interval_updates"] == 0 or update == args.updates))
        if update % requested["checkpoint_interval"] == 0 or update == args.updates or evaluate_now:
            if tree_digest(state.partner_actor_params) != original_partner_digest:
                raise AssertionError("A frozen partner was modified during ego training")
            checkpoint = run_dir / "checkpoints" / f"update_{update:06d}.msgpack"
            save_checkpoint(checkpoint, state, effective)
        if evaluate_now:
            rng_digest = tree_digest(state.rng)
            result = evaluate_ego(ego, trainer.parameters(state), partner, pool, protocol["partner_seeds"],
                                  seed=validation["seed"], episodes_per_placement=validation["episodes_per_placement"],
                                  chunk_size=validation["chunk_size"], evaluator=evaluator)
            if tree_digest(state.rng) != rng_digest:
                raise AssertionError("Validation changed the training RNG")
            result.update(purpose="checkpoint_selection_validation", update=update,
                          training_environment_steps=steps, by_ego_physical_player=evaluation_by_seat(result),
                          validation_rng_independent_of_training=True,
                          training_rng_unchanged=True, checkpoint=str(checkpoint))
            validation_path = run_dir / "validation_evaluations" / f"update_{update:06d}.json"
            validation_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(validation_path, result)
            selected = best is None or validation_selection_score(result) > tuple(best["selection_score"])
            if selected:
                mean, variance = value_moments(state.train_state.value_norm, ppo.value_norm_epsilon,
                                               ppo.value_norm_variance_floor)
                best_export = run_dir / "agents" / "validation_selected" / f"update_{update:06d}.msgpack"
                export_agent(best_export, trainer.parameters(state), ego,
                             provenance={**provenance, "selection": "validation_native_task_return",
                                         "selected_update": update, "selected_environment_steps": steps,
                                         "validation_seed": validation["seed"]},
                             value_normalization=dict(enabled=ppo.use_value_norm, mean=float(mean), variance=float(variance)))
                best = dict(checkpoint=str(checkpoint), export=str(best_export), update=update,
                            environment_steps=steps, validation_seed=validation["seed"],
                            validation_path=str(validation_path), selection_score=list(validation_selection_score(result)),
                            export_sha256=hashlib.sha256(best_export.read_bytes()).hexdigest(),
                            export_metadata_sha256=hashlib.sha256(Path(str(best_export) + ".json").read_bytes()).hexdigest(),
                            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            write_json(run_dir / "best_checkpoint.json", best)
            summary = dict(update=update, environment_steps=steps,
                           task_return_mean=result["task_return_mean"], delivery_success_rate=result["delivery_success_rate"],
                           by_ego_physical_player=result["by_ego_physical_player"], selected_as_best=selected,
                           validation_path=str(validation_path), validation_seconds=result["seconds"])
            with (run_dir / "validation_metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(summary, allow_nan=False) + "\n")
            print(json.dumps(dict(validation=summary)), flush=True)
        if update % requested["checkpoint_interval"] == 0 or update == args.updates or evaluate_now:
            publish_checkpoint_selection(run_dir, checkpoint, best, update, steps)

    checkpoint = run_dir / "checkpoints" / f"update_{int(state.update_count):06d}.msgpack"
    if not checkpoint.exists():
        save_checkpoint(checkpoint, state, effective)
    restored = load_checkpoint(checkpoint, state, effective)
    if tree_digest(restored) != tree_digest(state):
        raise AssertionError("Full recurrent checkpoint roundtrip changed state")
    resume_equivalence = None
    if args.action == "check":
        next_a, metrics_a = trainer.update(state)
        next_b, metrics_b = trainer.update(restored)
        jax.block_until_ready((next_a, metrics_a, next_b, metrics_b))
        exact_fields = ("env_state", "observations", "role_flip", "partner_indices", "rnn_masks",
                        "rng", "update_count", "environment_steps", "episode_task_returns",
                        "episode_training_returns", "partner_actor_params", "partner_episode_counts",
                        "partner_task_return_sums", "partner_success_counts")
        exact_state = {name: tree_digest(getattr(next_a, name)) == tree_digest(getattr(next_b, name))
                       for name in exact_fields}
        left_paths, _ = jax.tree_util.tree_flatten_with_path((next_a, metrics_a))
        right_leaves = jax.tree.leaves((next_b, metrics_b))
        differences = []
        for (path, left), right in zip(left_paths, right_leaves, strict=True):
            a, b = np.asarray(left), np.asarray(right)
            if not np.array_equal(a, b):
                differences.append(dict(path=jax.tree_util.keystr(path), shape=list(a.shape),
                    maximum_absolute_difference=float(np.max(np.abs(a.astype(float)-b.astype(float)))),
                    matches_tolerance=bool(np.allclose(a, b, rtol=1e-6, atol=1e-6))))
        resume_equivalence = dict(bitwise_exact=not differences, exact_environment_rng_and_assignments=exact_state,
                                  rtol=1e-6, atol=1e-6, differing_leaves=differences,
                                  numerical_equivalence=all(exact_state.values()) and all(
                                      item["matches_tolerance"] for item in differences))
        write_json(run_dir / "checkpoint_replay.json", resume_equivalence)
        if not resume_equivalence["numerical_equivalence"]:
            raise AssertionError("Checkpoint replay exceeds tolerance or changes environment/RNG/partner identities")
        del next_a, next_b, metrics_a, metrics_b
    del restored
    mean, variance = value_moments(state.train_state.value_norm, ppo.value_norm_epsilon, ppo.value_norm_variance_floor)
    export = run_dir / "agents" / "ego.msgpack"
    export_agent(export, trainer.parameters(state), ego, provenance=provenance,
                 value_normalization=dict(enabled=ppo.use_value_norm, mean=float(mean), variance=float(variance)))
    restored_agent, restored_params, _ = load_agent(export)
    if tree_digest(restored_params) != tree_digest(trainer.parameters(state)):
        raise AssertionError("Export roundtrip changed recurrent ego parameters")
    obs = state.observations[:, 0]
    h = jnp.zeros((ppo.num_envs, requested["agent"]["hidden_size"]))
    masks = jnp.ones((ppo.num_envs,))
    logits, following = ego.policy(trainer.parameters(state), obs, h, masks)
    loaded_logits, loaded_following = restored_agent.policy(restored_params, obs, h, masks)
    np.testing.assert_array_equal(np.asarray(logits), np.asarray(loaded_logits))
    np.testing.assert_array_equal(np.asarray(following), np.asarray(loaded_following))
    ego_changed = tree_digest(trainer.parameters(state)) != initial_ego_digest
    if int(state.update_count) > initial_updates and not ego_changed:
        raise AssertionError("Ego parameters did not change during optimization")
    write_json(run_dir / "validation.json", dict(all_state_arrays_on_gpu=True, frozen_partner_unchanged=True,
               ego_parameters_changed=ego_changed, checkpoint_roundtrip=True, export_roundtrip=True,
               checkpoint_next_update_validation=resume_equivalence, partner_seeds=protocol["partner_seeds"],
               checkpoint_replay_extra_environment_steps=2*ppo.steps_per_update if args.action == "check" else 0,
               total_environment_steps=int(state.environment_steps), source_files=protocol["source_sha256"],
               cumulative_partner_episodes=_host(state.partner_episode_counts)))
    # The policy evaluator imports no trainer and uses a fresh carry per episode.
    jax.clear_caches()
    evaluation = evaluate_ego(restored_agent, restored_params, partner, pool, protocol["partner_seeds"],
                              seed=requested["evaluation_seed"],
                              episodes_per_placement=2 if args.action == "check" else requested["final_eval_episodes_per_placement"])
    from .checkpoints import fingerprint
    metadata_path = Path(str(export) + ".json")
    evaluation.update(ego_export=dict(path=str(export), payload_sha256=hashlib.sha256(export.read_bytes()).hexdigest(),
                       metadata_path=str(metadata_path), metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest()),
                       protocol_sha256=fingerprint(protocol), training_environment_steps=int(state.environment_steps),
                       purpose="final_state_test", by_ego_physical_player=evaluation_by_seat(evaluation))
    if requested["stage"] == "response_on_heldout_partner" and args.action != "check":
        from .evaluation_protocol import learned_evaluation_records
        evaluation["normalization_records"] = learned_evaluation_records(
            evaluation, protocol["partners"], response_run=dict(
                target_environment_steps=requested["total_environment_steps"],
                completed_training_environment_steps=int(state.environment_steps),
                selected_environment_steps=int(state.environment_steps), convergence_verified=False))
    write_json(run_dir / "evaluation.json", evaluation)
    if best is not None:
        best_export = Path(best["export"])
        if (hashlib.sha256(best_export.read_bytes()).hexdigest() != best["export_sha256"]
                or hashlib.sha256(Path(str(best_export) + ".json").read_bytes()).hexdigest()
                   != best["export_metadata_sha256"]):
            raise ValueError("Selected validation model was modified")
        best_agent, best_params, _ = load_agent(best_export)
        best_evaluation = evaluate_ego(best_agent, best_params, partner, pool, protocol["partner_seeds"],
                                      seed=requested["evaluation_seed"],
                                      episodes_per_placement=2 if args.action == "check" else requested["final_eval_episodes_per_placement"])
        metadata_path = Path(str(best_export) + ".json")
        best_evaluation.update(purpose="validation_selected_model_test", selection=best,
                               training_environment_steps=best["environment_steps"],
                               protocol_sha256=fingerprint(protocol),
                               by_ego_physical_player=evaluation_by_seat(best_evaluation),
                               ego_export=dict(path=str(best_export), payload_sha256=best["export_sha256"],
                                               metadata_path=str(metadata_path),
                                               metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest()))
        if requested["stage"] == "response_on_heldout_partner" and args.action != "check":
            best_evaluation["normalization_records"] = learned_evaluation_records(
                best_evaluation, protocol["partners"], response_run=dict(
                    target_environment_steps=requested["total_environment_steps"],
                    completed_training_environment_steps=int(state.environment_steps),
                    selected_environment_steps=best["environment_steps"], convergence_verified=False))
        write_json(run_dir / "evaluation_best.json", best_evaluation)
    write_json(run_dir / "status.json", dict(status="complete", action=args.action,
               target_complete=int(state.update_count) == target_updates,
               planned_environment_steps=requested["total_environment_steps"],
               executable_target_environment_steps=target_updates * ppo.steps_per_update,
               environment_steps=int(state.environment_steps), checkpoint=str(checkpoint), export=str(export),
               seconds=time.monotonic()-started, convergence_verified=False))
    print(json.dumps(dict(status="complete", environment_steps=int(state.environment_steps), export=str(export))), flush=True)
