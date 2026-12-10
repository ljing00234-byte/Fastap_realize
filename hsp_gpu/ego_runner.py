"""Host orchestration for one recurrent ego, with immutable partner provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from .runner import _finite, _host, run_checks, write_json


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
    write_json(run_dir / "status.json", dict(status="checking" if args.action == "check" else "initializing"))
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
                                   recurrent_chunk_length=requested["recurrent_chunk_length"])
    state = trainer.initialize(jax.random.PRNGKey(requested["seed"]))
    # Source/pool bytes, rather than an output path or segment endpoint, define
    # the resumable experiment. A short preflight can continue without reset.
    effective = dict(configuration=requested, partner_seeds=protocol["partner_seeds"],
                     input_sha256=protocol["input_sha256"], source_sha256=protocol["source_sha256"])
    if args.resume is not None:
        state = load_checkpoint(args.resume, state, effective)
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
                      segment_endpoint_updates=args.updates, resume_from=str(args.resume) if args.resume else None,
                      initial_update_count=initial_updates, frozen_partner_tree_sha256=original_partner_digest,
                      scope="biased18_only_recurrent_ego_not_full_HSP_S2", convergence_verified=False)
    write_json(run_dir / "config.json", provenance)
    write_json(run_dir / "status.json", dict(status="training", action=args.action))
    durations = []
    iteration = 0
    initial_ego_digest = tree_digest(trainer.parameters(state))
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
        row = dict(update=update, environment_steps=steps, target_environment_steps=requested["total_environment_steps"],
                   target_updates=target_updates, segment_endpoint_updates=args.updates, update_seconds=elapsed,
                   first_update_includes_compile=iteration == 1,
                   estimated_remaining_seconds=(target_updates-update)*recent if recent else None,
                   metrics=_host(metrics))
        with (run_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(run_dir / "progress.json", row)
        if iteration <= 3 or update % 10 == 0 or update == args.updates:
            print(json.dumps({key: value for key, value in row.items() if key != "metrics"}), flush=True)
        if update % requested["checkpoint_interval"] == 0 or update == args.updates:
            if tree_digest(state.partner_actor_params) != original_partner_digest:
                raise AssertionError("A frozen partner was modified during ego training")
            checkpoint = run_dir / "checkpoints" / f"update_{update:06d}.msgpack"
            save_checkpoint(checkpoint, state, effective)
            write_json(run_dir / "latest_checkpoint.json", dict(path=str(checkpoint), update=update, environment_steps=steps))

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
    from .ego_evaluation import evaluate_ego
    evaluation = evaluate_ego(restored_agent, restored_params, partner, pool, protocol["partner_seeds"],
                              seed=requested["evaluation_seed"],
                              episodes_per_placement=2 if args.action == "check" else requested["final_eval_episodes_per_placement"])
    from .checkpoints import fingerprint
    metadata_path = Path(str(export) + ".json")
    evaluation.update(ego_export=dict(path=str(export), payload_sha256=hashlib.sha256(export.read_bytes()).hexdigest(),
                       metadata_path=str(metadata_path), metadata_sha256=hashlib.sha256(metadata_path.read_bytes()).hexdigest()),
                       protocol_sha256=fingerprint(protocol), training_environment_steps=int(state.environment_steps))
    write_json(run_dir / "evaluation.json", evaluation)
    write_json(run_dir / "status.json", dict(status="complete", action=args.action,
               target_complete=int(state.environment_steps) == requested["total_environment_steps"],
               environment_steps=int(state.environment_steps), checkpoint=str(checkpoint), export=str(export),
               seconds=time.monotonic()-started, convergence_verified=False))
    print(json.dumps(dict(status="complete", environment_steps=int(state.environment_steps), export=str(export))), flush=True)
