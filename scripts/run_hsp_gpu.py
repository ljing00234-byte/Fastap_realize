"""Monitored HSP S1 GPU port launcher; defaults to bounded integration checks."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--action", choices=("check", "smoke", "train"), default="smoke")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hsp_counter_circuit_s1.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int, help="Total desired updates, including restored updates")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--expected-peak-mib", type=int)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.config = args.config.resolve()
    if ROOT / "outputs" not in args.run_dir.parents:
        raise ValueError("Run output must remain inside project outputs/")
    if ROOT not in args.config.parents or not args.config.is_file():
        raise ValueError("Use an existing project-local configuration file")
    if args.resume is not None:
        args.resume = args.resume.resolve()
        if ROOT / "outputs" not in args.resume.parents:
            raise ValueError("Resume checkpoints must remain in project outputs/")
    if args.expected_peak_mib is None:
        args.expected_peak_mib = 8192 if args.action == "train" else 1536
    if not args.worker:
        # A fresh destination prevents mixing unrelated runs or silently
        # overwriting existing metrics. Resume always writes to a new run.
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Choose a fresh output directory, including when resuming")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--action", args.action,
                   "--config", str(args.config), "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
        for name in ("seed", "updates", "resume"):
            value = getattr(args, name)
            if value is not None:
                command.extend(["--" + name, str(value)])
        run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                      python=ROOT / "envs/hsp-gpu/bin/python")
        return
    try:
        jax, _ = initialize_gpu()
        from hsp_gpu.runner import run
        with jax.default_device(jax.devices("gpu")[0]):
            run(args.run_dir, args)
    except BaseException as exc:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "status.json").write_text(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        raise


if __name__ == "__main__":
    main()
