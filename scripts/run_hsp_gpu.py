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
    parser.add_argument("--action", choices=("check", "smoke", "train", "evaluate"), default="smoke")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hsp_counter_circuit_s1.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int, help="Total desired updates, including restored updates")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--agent-dir", type=Path, help="Directory containing independently exported role_0/role_1 models")
    parser.add_argument("--eval-episodes", type=int, default=8, help="Episodes per physical placement and evaluation condition")
    parser.add_argument("--check-evaluator", action="store_true", help="Run GPU evaluation contract tests before evaluating")
    parser.add_argument("--expected-peak-mib", type=int)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768, 1024), default=1024,
                        help="Reserved memory outside the JAX pool; total monitored budget is unchanged")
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
    if args.action == "evaluate":
        if args.agent_dir is None:
            parser.error("--action evaluate requires --agent-dir")
        args.agent_dir = args.agent_dir.resolve()
        if ROOT / "outputs" not in args.agent_dir.parents:
            raise ValueError("Agent exports must remain in project outputs/")
        if not 1 <= args.eval_episodes <= 128:
            parser.error("--eval-episodes must be between 1 and 128")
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
        command.extend(["--allocator-overhead-mib", str(args.allocator_overhead_mib)])
        if args.check_evaluator:
            command.append("--check-evaluator")
        for name in ("seed", "updates", "resume", "agent_dir", "eval_episodes"):
            value = getattr(args, name)
            if value is not None:
                command.extend(["--" + name.replace("_", "-"), str(value)])
        run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                      python=ROOT / "envs/hsp-gpu/bin/python")
        return
    try:
        jax, _ = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
        with jax.default_device(jax.devices("gpu")[0]):
            if args.action == "evaluate":
                if args.check_evaluator:
                    from hsp_gpu.runner import run_checks
                    run_checks(args.run_dir, patterns=("test_hsp_evaluation.py",))
                from hsp_gpu.evaluation import evaluate_pair
                paths = [args.agent_dir / f"role_{role}.msgpack" for role in range(2)]
                result = evaluate_pair(paths, seed=10007 if args.seed is None else args.seed,
                                       episodes_per_placement=args.eval_episodes)
                (args.run_dir / "evaluation.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                (args.run_dir / "status.json").write_text(json.dumps({"status": "complete", "action": "evaluate"}) + "\n")
                print(json.dumps({"status": "complete", "report": str(args.run_dir / "evaluation.json")}), flush=True)
            else:
                from hsp_gpu.runner import run
                run(args.run_dir, args)
    except BaseException as exc:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "status.json").write_text(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        raise


if __name__ == "__main__":
    main()
