"""Run pinned official JaxAHT inside the project's shared physical GPU 2 budget."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/JaxAHT"
PINNED_COMMIT = "87a9e44b9b4c24167905b462f7bf0e3fc554346b"
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu


def verify_checkout():
    actual = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if actual != PINNED_COMMIT:
        raise RuntimeError(f"JaxAHT commit differs: {actual}")
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "diff", "HEAD", "--"], text=True):
        raise RuntimeError("Tracked official JaxAHT sources were modified")
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use the separate envs/jaxaht Python 3.11 environment")


def probe(run_dir, jax):
    import copy

    import numpy as np
    from omegaconf import OmegaConf

    from envs import make_env

    official_check = runpy.run_path(str(UPSTREAM / "scripts/verify_install.py"))
    if official_check["main"]() != 0:
        raise RuntimeError("Official device/linear-algebra verification failed")
    task_path = UPSTREAM / "teammate_generation/configs/task/overcooked-v1/counter_circuit.yaml"
    task = OmegaConf.to_container(OmegaConf.load(task_path), resolve=True)
    env = make_env(task["ENV_NAME"], copy.deepcopy(task["ENV_KWARGS"]))
    count = 8

    @jax.jit
    def rollout(key):
        key, reset_key = jax.random.split(key)
        obs, state = jax.vmap(env.reset)(jax.random.split(reset_key, count))
        initial = state

        def step(carry, _):
            key, state = carry
            key, action_key, step_key = jax.random.split(key, 3)
            actions = jax.random.randint(action_key, (2, count), 0, 6)
            _following, state, rewards, dones, info = jax.vmap(env.step)(
                jax.random.split(step_key, count), state,
                {agent: actions[i] for i, agent in enumerate(env.agents)})
            return (key, state), {"done": dones["__all__"], "base_return": info["base_return"],
                                 "reward": rewards[env.agents[0]]}

        (_, final), records = jax.lax.scan(step, (key, state), None, length=400)
        return obs, initial, final, records

    observation, _initial, _final, records = jax.device_get(rollout(jax.random.PRNGKey(7)))
    if not np.asarray(records["done"])[-1].all():
        raise RuntimeError("Official environment did not finish the 400-step probe episodes")
    if not np.isfinite(records["reward"]).all() or not np.isfinite(records["base_return"]).all():
        raise RuntimeError("Nonfinite rewards in the environment probe")
    report = {"status": "passed", "purpose": "bounded_environment_and_device_check_not_training",
              "official_repository": "https://github.com/LARG/jax-aht", "official_commit": PINNED_COMMIT,
              "python": sys.version.split()[0], "backend": jax.default_backend(),
              "devices": [str(x) for x in jax.devices()], "physical_gpu": 2,
              "gpu_uuid": os.environ["FASTAP_MONITORED_GPU_UUID"],
              "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]),
              "preallocation": os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"],
              "host_callbacks_enabled": True,
              "packages": {x: version(x) for x in ("jax", "jaxlib", "flax", "optax", "jaxmarl", "jax-aht")},
              "task": task, "task_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
              "effective_random_reset": bool(env.env.random_reset),
              "observation_shapes": {k: list(v.shape) for k, v in observation.items()},
              "episodes": count, "horizon": 400, "environment_steps": count * 400,
              "all_episodes_terminated": True,
              "base_returns": np.asarray(records["base_return"])[-1].tolist(),
              "official_20gb_all_algorithm_smoke_skipped": True}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--stage", default="probe", choices=("probe", "test", "plan", "benchmark", "check-brdiv", "brdiv", "trajedi",
                                                           "ego-brdiv", "ego-trajedi", "ego-union"))
    parser.add_argument("--expected-peak-mib", type=int, default=8192)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("All JaxAHT outputs must stay in project outputs/")
    verify_checkout()
    if args.stage == "plan":
        # Configuration composition only: no device initialization or training.
        sys.path.insert(0, str(UPSTREAM))
        from jaxaht_integration.pipeline import main as pipeline
        pipeline(["--run-dir", str(run_dir), "--stage", "plan", *extra])
        return
    if not args.worker:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        worker = [str(Path(__file__).resolve()), str(run_dir), "--stage", args.stage,
                  "--expected-peak-mib", str(args.expected_peak_mib), "--worker", *extra]
        run_monitored(run_dir / "launches" / stamp, worker, args.expected_peak_mib,
                      python=ROOT / "envs/jaxaht/bin/python")
        return
    # Bounded benchmarks reserve 768 MiB for the measured CUDA context and
    # library overhead. Their admitted process peak and shared cap are unchanged.
    jax, _ = initialize_gpu(allow_host_callbacks=True,
                          allocator_overhead_mib=768 if args.stage == "benchmark" else 1024)
    sys.path.insert(0, str(UPSTREAM))
    if args.stage == "probe":
        probe(run_dir, jax)
    elif args.stage == "test":
        import pytest
        raise SystemExit(pytest.main(["-q", *(extra or ["tests/test_gpu2_monitor.py"])]))
    elif args.stage == "benchmark":
        from jaxaht_integration.benchmark import main as benchmark
        with jax.default_device(jax.devices("gpu")[0]):
            benchmark(["--run-dir", str(run_dir), *extra])
    elif args.stage == "check-brdiv":
        from jaxaht_integration.functionality import main as check_functionality
        with jax.default_device(jax.devices("gpu")[0]):
            check_functionality(["--run-dir", str(run_dir), *extra])
    else:
        from jaxaht_integration.pipeline import main as pipeline
        with jax.default_device(jax.devices("gpu")[0]):
            pipeline(["--run-dir", str(run_dir), "--stage", args.stage, *extra])


if __name__ == "__main__":
    main()
