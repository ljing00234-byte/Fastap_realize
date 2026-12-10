"""Check the independent LBF interface on physical GPU 2, without training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lbf_gpu.config import LBFConfig


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_inputs(args):
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/lbf-env.sh before running this check")
    for variable in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR",
                     "PYTHONPYCACHEPREFIX", "MPLCONFIGDIR"):
        path = Path(os.environ.get(variable, "")).resolve()
        if ROOT not in path.parents:
            raise RuntimeError(f"{variable} must point inside the project")
    config = LBFConfig.from_dict(json.loads(args.config.read_text()))
    files = [*sorted((ROOT / "lbf_gpu").glob("*.py")), Path(__file__), args.config,
             ROOT / "scripts/lbf-env.sh", ROOT / "scripts/gpu2_monitor.py",
             ROOT / "scripts/run_nest_experiment1.py", ROOT / "requirements-lbf-gpu.txt",
             ROOT / "tests/test_lbf_gpu_environment.py"]
    return dict(config=config.to_dict(), source_sha256={str(p.resolve()): sha256(p) for p in files},
                runtime_python=str(ROOT / "envs/jaxaht/bin/python"))


def worker(args, protocol):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    with jax.default_device(jax.devices("gpu")[0]):
        import jax.numpy as jnp
        import numpy as np
        from lbf_gpu import LBFEnvironment
        import jumanji.environments.routing.lbf.env as native_module

        write_json(args.run_dir / "status.json", dict(status="checking_environment"))
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_lbf_gpu_environment.py")
        with (args.run_dir / "tests.log").open("w") as stream:
            checked = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        test_record = dict(tests_run=checked.testsRun, failures=len(checked.failures),
                           errors=len(checked.errors), skipped=len(checked.skipped),
                           successful=checked.wasSuccessful())
        write_json(args.run_dir / "tests.json", test_record)
        if not checked.wasSuccessful() or checked.testsRun == 0 or checked.skipped:
            raise AssertionError("LBF contract checks failed or did not run; see tests.log")
        jax.clear_caches()
        env = LBFEnvironment(LBFConfig.from_dict(protocol["config"]))

        @jax.jit
        def rollout(key):
            key, reset_key = jax.random.split(key)
            observations, states = jax.vmap(env.reset)(jax.random.split(reset_key, args.batch_size))
            initial = states

            def step(carry, _):
                key, observations, states = carry
                key, action_key, step_key = jax.random.split(key, 3)
                actions = jax.random.categorical(action_key, jnp.where(observations.action_mask, 0., -jnp.inf)).astype(jnp.int32)
                result = jax.vmap(env.step_and_reset)(jax.random.split(step_key, args.batch_size), states, actions)
                records = dict(team_reward=result.team_reward, agent_rewards=result.agent_rewards,
                               terminated=result.terminated, truncated=result.truncated,
                               invalid_actions=result.info["invalid_actions"],
                               newly_eaten=result.info["newly_eaten"], next_step_count=result.observation.step_count,
                               finite=jnp.all(jnp.isfinite(result.observation.agents_view)) &
                                      jnp.all(jnp.isfinite(result.team_reward)))
                return (key, result.observation, result.state), records

            (_, final_observations, final), records = jax.lax.scan(
                step, (key, observations, states), None, length=args.steps)
            return initial, final, final_observations, records

        started = time.monotonic()
        output = rollout(jax.random.PRNGKey(args.seed))
        jax.block_until_ready(output)
        first_seconds = time.monotonic() - started
        before = time.monotonic()
        replay = rollout(jax.random.PRNGKey(args.seed))
        jax.block_until_ready(replay)
        steady_seconds = time.monotonic() - before
        arrays = jax.tree.leaves((output, replay))
        if not arrays or any(not isinstance(x, jax.Array) or any(d.platform != "gpu" for d in x.devices()) for x in arrays):
            raise AssertionError("Environment state/observations/rewards must remain on GPU")
        for left, right in zip(jax.tree.leaves(output), jax.tree.leaves(replay), strict=True):
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
        initial, final, observations, records = jax.device_get(output)
        if not records["finite"].all() or records["invalid_actions"].any():
            raise AssertionError("Nonfinite output or invalid action in masked-action rollout")
        done = records["terminated"] | records["truncated"]
        if not np.all(records["next_step_count"][done] == 0):
            raise AssertionError("Explicit auto-reset failed at an episode boundary")
        reduction = np.mean if env.config.team_reward_reduction == "mean" else np.sum
        np.testing.assert_allclose(records["team_reward"], reduction(records["agent_rewards"], axis=-1), rtol=1e-6, atol=1e-7)

        def board(state, index):
            return dict(grid_size=env.config.grid_size,
                        agents=[dict(id=int(i), position=pos.tolist(), level=int(level))
                                for i, pos, level in zip(state.agents.id[index], state.agents.position[index], state.agents.level[index], strict=True)],
                        foods=[dict(id=int(i), position=pos.tolist(), level=int(level), eaten=bool(eaten))
                               for i, pos, level, eaten in zip(state.food_items.id[index], state.food_items.position[index],
                                                              state.food_items.level[index], state.food_items.eaten[index], strict=True)])

        source_dir = Path(native_module.__file__).parent
        engine_files = [source_dir / name for name in ("env.py", "generator.py", "observer.py", "utils.py", "types.py", "constants.py")]
        report = dict(status="passed", scope="environment_interface_validation_only", trained_agents=False,
                      checked_at_utc=datetime.now(timezone.utc).isoformat(), spec=env.spec,
                      tests=test_record, seed=args.seed, batch_size=args.batch_size, rollout_steps=args.steps,
                      environment_steps_per_rollout=args.batch_size * args.steps,
                      repeated_rollouts=2, total_probe_environment_steps=2 * args.batch_size * args.steps,
                      first_rollout_seconds_including_compile=first_seconds, steady_rollout_seconds=steady_seconds,
                      backend=jax.default_backend(), physical_gpu=2, gpu_uuid=gpu["uuid"],
                      shared_budget_mib=int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
                      expected_peak_mib=args.expected_peak_mib, gpu_array_leaves_checked=len(arrays),
                      all_arrays_on_gpu=True, same_key_replay_exact=True, all_outputs_finite=True,
                      completed_episodes=int(done.sum()), successful_episodes=int(records["terminated"].sum()),
                      collected_food_items=int(records["newly_eaten"].sum()),
                      random_policy_is_not_a_learned_teammate=True,
                      initial_board=board(initial, 0), final_board=board(final, 0),
                      observation_shape=list(observations.agents_view.shape),
                      packages={name: version(name) for name in ("jax", "jaxlib", "jumanji", "chex", "flax", "numpy", "setuptools")},
                      environment_source_sha256={str(p): sha256(p) for p in engine_files},
                      adapter_protocol=protocol,
                      limitations=["Checks concern the game interface, not learned cooperation or convergence.",
                                   "The dynamics use Jumanji 1.1.0; full parity with the original CPU lbforaging has not been established.",
                                   "The default JaxAHT-style mean reward differs by agent count from summing native rewards.",
                                   "The module supplies no HSP, BRDiv, TrajeDi, or NEST training algorithm."])
        if verify_inputs(args) != protocol:
            raise RuntimeError("Adapter sources or configuration changed during the check")
        write_json(args.run_dir / "probe.json", report)
        write_json(args.run_dir / "status.json", dict(status="complete", checks_passed=True, trained_agents=False))
        print(json.dumps({k: report[k] for k in ("status", "tests", "physical_gpu", "batch_size", "rollout_steps",
                                                "all_arrays_on_gpu", "same_key_replay_exact", "trained_agents")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lbf_gpu_7x7.json")
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--expected-peak-mib", type=int, default=1536, choices=(1536,))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("run_dir", "config"):
        path = getattr(args, name).resolve()
        path.relative_to(ROOT)
        setattr(args, name, path)
    if ROOT / "outputs" not in args.run_dir.parents:
        parser.error("Use a dedicated project outputs directory")
    if not 1 <= args.batch_size <= 32 or not 1 <= args.steps <= 4096 or not 0 <= args.seed < 2**32:
        parser.error("Use 1..32 environments, 1..4096 steps and a uint32 seed")
    protocol = verify_inputs(args)
    if args.worker:
        if json.loads((args.run_dir / "protocol.json").read_text()) != protocol:
            raise RuntimeError("Inputs changed between admission and worker startup")
        try:
            worker(args, protocol)
        except BaseException as exc:
            write_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error("Choose a fresh output directory")
    if shutil.disk_usage(ROOT).free < 256 * 1024**2:
        raise RuntimeError("Insufficient project SSD space for validation outputs")
    write_json(args.run_dir / "protocol.json", protocol)
    write_json(args.run_dir / "storage.json", dict(project_root=str(ROOT), free_bytes=shutil.disk_usage(ROOT).free,
               temporary=os.environ["TMPDIR"], cache=os.environ["XDG_CACHE_HOME"], python=protocol["runtime_python"]))
    from scripts.gpu2_monitor import run_monitored
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    command = [str(Path(__file__).resolve()), str(args.run_dir), "--config", str(args.config),
               "--seed", str(args.seed), "--batch-size", str(args.batch_size), "--steps", str(args.steps),
               "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
    try:
        run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                      python=ROOT / "envs/jaxaht/bin/python")
    except BaseException as exc:
        write_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
