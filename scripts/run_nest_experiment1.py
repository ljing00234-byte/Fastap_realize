"""Launch NEST experiment 1 through the shared physical GPU 2 budget monitor."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored, snapshot


def initialize_gpu(*, allow_host_callbacks=False, allocator_overhead_mib=1024):
    expected = os.environ.get("FASTAP_MONITORED_GPU_UUID")
    if not expected or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise RuntimeError("Use this script's monitored parent launcher")
    state = snapshot(expected)
    peak = int(os.environ["FASTAP_EXPECTED_PEAK_MIB"])
    if allocator_overhead_mib < 768:
        raise ValueError("Keep at least 768 MiB outside the JAX allocator")
    # Leave room for the CUDA context and allocations outside the JAX BFC pool.
    pool_mib = max(256, peak - allocator_overhead_mib)
    os.environ["FASTAP_ALLOCATOR_OVERHEAD_MIB"] = str(allocator_overhead_mib)
    fraction = pool_mib / state["total_mib"]
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
    os.environ["XLA_CLIENT_MEM_FRACTION"] = str(fraction)
    # Official JaxAHT PPO prints progress via jax.debug.callback. Its host
    # callback needs a CPU backend; CUDA remains first and the default device.
    os.environ["JAX_PLATFORMS"] = "cuda,cpu" if allow_host_callbacks else "cuda"
    import jax
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("Expected physical GPU 2 as the only JAX device")
    return jax, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--action", choices=("probe", "validate", "test", "train", "evaluate", "diagnose"), default="train")
    parser.add_argument("--expected-peak-mib", type=int, default=8192)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("Experiment outputs must stay inside this project's outputs/")
    if not args.worker:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        worker = [str(Path(__file__).resolve()), str(run_dir), "--action", args.action,
                  "--expected-peak-mib", str(args.expected_peak_mib), "--worker", *extra]
        run_monitored(run_dir / "launches" / stamp, worker, args.expected_peak_mib,
                      python=ROOT / "envs/nest/bin/python")
        return
    jax, state = initialize_gpu()
    if args.action == "probe":
        import jax.numpy as jnp
        from jaxmarl.environments.overcooked import Overcooked
        from jaxmarl.environments.overcooked.layouts import overcooked_layouts
        env = Overcooked(layout=overcooked_layouts["counter_circuit"], max_steps=400)
        obs, env_state = jax.jit(env.reset)(jax.random.PRNGKey(0))
        output = jax.jit(env.step)(jax.random.PRNGKey(1), env_state,
                                   {"agent_0": jnp.int32(4), "agent_1": jnp.int32(4)})
        jax.block_until_ready(output)
        report = {"status": "gpu_environment_probe_passed", "jax_version": jax.__version__,
                  "devices": [str(device) for device in jax.devices()],
                  "physical_index": 2, "uuid": state["uuid"],
                  "observation_shapes": {key: list(value.shape) for key, value in obs.items()},
                  "expected_peak_mib": args.expected_peak_mib,
                  "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"])}
        (run_dir / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    elif args.action == "validate":
        from nest_motivation.validation import main as validate
        validate([str(run_dir), *extra])
    elif args.action == "test":
        import pytest
        selected = extra or ["tests/test_nest_ppo.py", "tests/test_nest_scripts.py", "tests/test_gpu2_monitor.py"]
        raise SystemExit(pytest.main(["-q", *selected]))
    elif args.action == "diagnose":
        from nest_motivation.diagnostics import main as diagnose
        diagnose(["--output-dir", str(run_dir), *extra])
    else:
        from nest_motivation.experiment1 import main as experiment
        experiment([str(run_dir), *(["--evaluate-only"] if args.action == "evaluate" else []), *extra])
        if "--smoke" not in extra and (run_dir / "crossplay.json").exists():
            subprocess.run([sys.executable, "-B", str(ROOT / "reports/nest-motivation/export_results.py"),
                            str(run_dir / "crossplay.json"), "--output-dir", str(run_dir / "report")],
                           check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
