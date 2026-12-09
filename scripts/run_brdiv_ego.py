"""Train an ego with frozen BRDiv teammates under the shared GPU 2 monitor."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--action", choices=("train", "evaluate", "test"), default="train")
    parser.add_argument("--expected-peak-mib", type=int, default=8192)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("Ego outputs must stay inside this project's outputs/")
    if not args.worker:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        worker = [str(Path(__file__).resolve()), str(run_dir), "--action", args.action,
                  "--expected-peak-mib", str(args.expected_peak_mib), "--worker", *extra]
        run_monitored(run_dir / "launches" / stamp, worker, args.expected_peak_mib,
                      python=ROOT / "envs/nest/bin/python")
        return
    initialize_gpu()
    if args.action == "test":
        import pytest
        raise SystemExit(pytest.main(["-q", *(extra or ["tests/test_brdiv_ego.py",
                                                       "tests/test_nest_ppo.py",
                                                       "tests/test_gpu2_monitor.py"])]))
    from nest_motivation.brdiv_ego_experiment import main as experiment
    experiment([str(run_dir), *(["--evaluate-only"] if args.action == "evaluate" else []), *extra])


if __name__ == "__main__":
    main()
