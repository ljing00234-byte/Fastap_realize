"""Host orchestration only: explicit update loop, progress, checkpoints and tests.

Environment transitions, action generation, GAE and optimization run on GPU.
This module performs no scientific claim or long-run launch on import.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import unittest

from . import IMPLEMENTATION_VERSION, HSP_SOURCE_COMMIT

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _host(value):
    import jax
    import numpy as np
    def convert(x):
        a = np.asarray(x)
        return a.item() if a.ndim == 0 else a.tolist()
    return jax.tree.map(convert, jax.device_get(value))


def _finite(tree):
    import jax
    import numpy as np
    return all(np.isfinite(np.asarray(x)).all() for x in jax.device_get(jax.tree.leaves(tree)))


def run_checks(run_dir, patterns=None):
    """Run meaningful GPU checks; isolate test executable caches between modules."""
    import jax
    loader = unittest.TestLoader()
    summary = {"tests": 0, "failures": 0, "errors": 0, "details": []}
    for pattern in (patterns or ("test_hsp_agents.py", "test_hsp_environment.py", "test_hsp_training.py", "test_hsp_evaluation.py")):
        suite = loader.discover(str(ROOT / "tests"), pattern=pattern)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        summary["tests"] += result.testsRun
        summary["failures"] += len(result.failures)
        summary["errors"] += len(result.errors)
        summary["details"].extend({"test": str(test), "traceback": trace}
                                  for test, trace in result.failures + result.errors)
        write_json(run_dir / "tests.json", summary)
        if not result.wasSuccessful() or not result.testsRun:
            raise AssertionError(f"GPU checks failed or missing: {pattern}")
        jax.clear_caches()
    return summary


def run(run_dir, args):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from .agents import AgentConfig, HSPAgent
    from .environment import HSPEnvironment
    from .rewards import sample_hidden_weights, EVENT_NAMES
    from .training import PPOConfig, S1Trainer, value_moments, denormalize_values
    from .checkpoints import save_checkpoint, load_checkpoint, export_agent, load_agent, tree_digest, agent_training_value

    if jax.default_backend() != "gpu":
        raise RuntimeError("HSP sampling and learning require the monitored GPU")
    started = time.monotonic()
    run_dir.mkdir(parents=True, exist_ok=True)
    tests = run_checks(run_dir) if args.action == "check" else None
    requested = json.loads(args.config.read_text())
    if requested["implementation"] != IMPLEMENTATION_VERSION or requested["layout"] != "random3":
        raise ValueError("Unsupported HSP implementation or layout")
    if requested["stage"] != "stage1_one_biased_adaptive_pair" or requested["horizon"] != 400:
        raise ValueError("This runner implements only the 400-step Counter Circuit S1 pair")
    agent_settings = dict(requested["agent"])
    ppo_settings = dict(requested["ppo"])
    bounded = args.action in ("smoke", "check")
    if bounded:
        ppo_settings.update(num_envs=4, rollout_length=16, update_epochs=2, num_minibatches=2)
    config = PPOConfig(**ppo_settings)
    config.validate()
    seed = requested["seed"] if args.seed is None else args.seed
    environment = HSPEnvironment(horizon=requested["horizon"])
    agent = HSPAgent(AgentConfig(**agent_settings), environment.obs_shape, environment.action_dim)
    weights = (sample_hidden_weights(jax.random.PRNGKey(seed + 7000)) if requested["hidden_weights"] is None
               else jnp.asarray(requested["hidden_weights"], jnp.float32))
    trainer = S1Trainer(agent, environment, config, weights)
    effective = {"implementation": IMPLEMENTATION_VERSION, "stage": requested["stage"],
                 "hsp_source_commit": HSP_SOURCE_COMMIT, "layout": "random3", "horizon": environment.horizon,
                 "seed": seed, "agent": asdict(agent.config), "ppo": asdict(config),
                 "hidden_weights": _host(weights), "event_names": list(EVENT_NAMES),
                 "purpose": "bounded_integration_check" if bounded else "stage1_gpu_port_training"}
    budget = config.num_envs * config.rollout_length
    target_updates = (2 if bounded else int(requested["total_environment_steps"] // budget))
    if args.updates is not None:
        target_updates = args.updates
    if target_updates < 1 or bounded and target_updates > 8:
        raise ValueError("Use 1..8 updates for bounded checks; train requires positive updates")
    state = trainer.initialize(jax.random.PRNGKey(seed))
    if args.resume is not None:
        state = load_checkpoint(args.resume, state, effective)
    initial_update_count = int(state.update_count)
    if initial_update_count > target_updates or (initial_update_count == target_updates and
                                                (bounded or args.resume is None)):
        raise ValueError("Checkpoint already reached the requested total update count")
    initial_params = trainer.parameters(state)
    initial_digests = [tree_digest(p) for p in initial_params]
    provenance = {"configuration": effective, "target_updates": target_updates,
                  "target_environment_steps": target_updates * budget,
                  "resume_from": str(args.resume) if args.resume else None,
                  "counts": "one joint environment transition, not the sum of two player observations",
                  "port_not_upstream_exact": True}
    write_json(run_dir / "config.json", provenance)
    write_json(run_dir / "status.json", {"status": "running", "purpose": effective["purpose"]})
    steady_durations = []
    iteration = 0
    while int(state.update_count) < target_updates:
        before = time.monotonic()
        state, metrics = trainer.update(state)
        jax.block_until_ready((state, metrics))
        elapsed = time.monotonic() - before
        if not _finite((trainer.parameters(state), metrics)):
            raise FloatingPointError("Nonfinite HSP parameters or update metrics")
        if iteration > 0:
            steady_durations.append(elapsed)
        iteration += 1
        row = {"update": int(state.update_count), "environment_steps": int(state.environment_steps),
               "target_updates": target_updates, "target_environment_steps": target_updates * budget,
               "update_seconds": elapsed, "first_update_includes_compile": iteration == 1,
               "estimated_remaining_seconds": ((target_updates - int(state.update_count)) * float(np.mean(steady_durations[-10:]))
                                                 if steady_durations else None), "metrics": _host(metrics)}
        with (run_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(run_dir / "progress.json", row)
        print(json.dumps(row, allow_nan=False), flush=True)
        if int(state.update_count) % requested["checkpoint_interval"] == 0 or int(state.update_count) == target_updates:
            save_checkpoint(run_dir / "checkpoints" / f"update_{int(state.update_count):06d}.msgpack", state, effective)

    checkpoint = run_dir / "checkpoints" / f"update_{int(state.update_count):06d}.msgpack"
    # A completed checkpoint can be recovered into a fresh directory after an
    # interruption during model export, without performing an extra PPO update.
    if not checkpoint.exists():
        save_checkpoint(checkpoint, state, effective)
    restored = load_checkpoint(checkpoint, state, effective)
    if tree_digest(restored) != tree_digest(state):
        raise AssertionError("Training checkpoint roundtrip changed state")
    checkpoint_next_step = None
    if bounded:
        # Both computations start from the same saved state. Neither validation
        # update is promoted into the exported scientific training checkpoint.
        a, ma = trainer.update(state)
        b, mb = trainer.update(restored)
        jax.block_until_ready((a, ma, b, mb))
        for left, right in zip(jax.tree.leaves((a, ma)), jax.tree.leaves((b, mb))):
            np.testing.assert_allclose(np.asarray(left), np.asarray(right), rtol=1e-6, atol=1e-6)
        checkpoint_next_step = True
    exports = []
    final_params = trainer.parameters(state)
    # Parameter-only loading provides the same inference interface without a
    # trainer instance or optimizer state in the exported file.
    observations = state.observations[:, 0]
    for role, params in enumerate(final_params):
        export_path = run_dir / "agents" / f"role_{role}.msgpack"
        norm_state = state.train_states[role].value_norm
        mean, variance = value_moments(norm_state, config.value_norm_epsilon, config.value_norm_variance_floor)
        norm_metadata = {"enabled": config.use_value_norm, "mean": float(mean), "variance": float(variance)}
        export_agent(export_path, params, agent, role=role, weights=weights[role], provenance=provenance,
                     value_normalization=norm_metadata)
        reloaded_agent, reloaded, metadata = load_agent(export_path)
        np.testing.assert_array_equal(np.asarray(agent.policy(params, observations)),
                                      np.asarray(reloaded_agent.policy(reloaded, observations)))
        critic_observations = jnp.concatenate([observations, state.observations[:, 1]], axis=-1)
        value = agent.value(params, critic_observations)
        expected_value = (denormalize_values(value, norm_state, config.value_norm_epsilon,
                                            config.value_norm_variance_floor) if config.use_value_norm else value)
        actual_value = agent_training_value(reloaded_agent.value(reloaded, critic_observations), metadata)
        np.testing.assert_allclose(np.asarray(actual_value), np.asarray(expected_value), rtol=1e-6, atol=1e-6)
        exports.append({"role": role, "path": str(export_path), "inference_roundtrip_equal": True,
                        "value_scale_roundtrip_equal": True,
                        "parameters_changed": tree_digest(params) != initial_digests[role]})
    if bounded and not all(x["parameters_changed"] for x in exports):
        raise AssertionError("One role did not update")
    array_leaves = [x for x in jax.tree.leaves(state) if isinstance(x, jax.Array)]
    if not array_leaves or any(any(d.platform != "gpu" for d in x.devices()) for x in array_leaves):
        raise AssertionError("Training state is not on GPU")
    report = {"status": "complete", "purpose": effective["purpose"], "hsp_stage": "S1_single_pair",
              "update_count": int(state.update_count), "environment_steps": int(state.environment_steps),
              "initial_update_count": initial_update_count,
              "updates_this_run": int(state.update_count) - initial_update_count,
              "validation_extra_updates": 2 if bounded else 0, "tests": tests,
              "validation_extra_environment_steps": 2 * budget if bounded else 0,
              "checkpoint_roundtrip_equal": True, "checkpoint_next_step_equal": checkpoint_next_step,
              "agents": exports, "gpu_state_leaves_checked": len(array_leaves),
              "all_state_on_gpu": True, "seconds": time.monotonic() - started,
              "convergence_verified": False, "full_hsp_reproduction_complete": False,
              "source_config": str(args.config), "checkpoint": str(checkpoint)}
    write_json(run_dir / "result.json", report)
    write_json(run_dir / "status.json", report)
    print(json.dumps(report), flush=True)
    return report
