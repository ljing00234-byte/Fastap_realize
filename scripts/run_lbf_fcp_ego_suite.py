"""Run the three complete LBF FCP ego seeds sequentially after population generation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lbf_gpu.fcp_ego_protocol import build_protocol, local, read, sha256, validate_completed, write_json


def build_suite(profile_run, expected_peak):
    protocols = {str(seed): build_protocol(ROOT / f"configs/lbf_fcp/ego_seed{seed}.json") for seed in (1, 2, 3)}
    baseline = deepcopy(protocols["1"]["configuration"])
    baseline.pop("seed")
    for seed, protocol in protocols.items():
        settings = deepcopy(protocol["configuration"])
        if settings.pop("seed") != int(seed) or settings != baseline:
            raise ValueError("LBF ego configurations must differ only in training seed")
    profile_run = local(profile_run)
    status, profile = read(profile_run / "status.json"), read(profile_run / "memory_profile.json")
    if (status.get("status") != "profile_complete" or profile.get("within_compiler_budget") is not True
            or profile.get("executed_training_updates") != 0 or profile.get("expected_process_peak_mib") != expected_peak
            or read(profile_run / "protocol.json") != protocols["1"]):
        raise ValueError("A matching successful seed1 compiler profile is required")
    return dict(format="lbf-fcp-ego-sequential-suite-v1", seeds=[1, 2, 3], seed_count=3,
                protocols=protocols, profile_run=str(profile_run), expected_peak_mib=expected_peak,
                controller_source_sha256=sha256(__file__), physical_gpu_index=2,
                profile_sha256={str(profile_run / name): sha256(profile_run / name)
                    for name in ("protocol.json", "memory_profile.json", "status.json")},
                actual_environment_steps_per_seed=99_960_000, total_actual_environment_steps=299_880_000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_dir", type=Path)
    parser.add_argument("--profile-run", required=True, type=Path)
    parser.add_argument("--expected-peak-mib", type=int, default=3000)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    run = local(args.suite_dir)
    run.relative_to(ROOT / "outputs")
    if run == ROOT / "outputs":
        parser.error("Use a dedicated suite output directory")
    frozen = build_suite(args.profile_run, args.expected_peak_mib)
    if args.check_inputs:
        print(dict(status="inputs_verified", seeds=[1, 2, 3], total_actual_environment_steps=299_880_000))
        return
    from scripts.run_lbf_fcp_ego import check_storage
    check_storage()
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "protocol.json", frozen)
    status = dict(status="running", controller_pid=os.getpid(), seeds=[1, 2, 3], seed_count=3,
                  completed_seeds=[], active_seed=None, results={})
    write_json(run / "status.json", status)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal{signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    child = None
    from scripts.gpu2_monitor import guarded_worker_command
    try:
        for seed in (1, 2, 3):
            if build_suite(args.profile_run, args.expected_peak_mib) != frozen:
                raise ValueError("Frozen suite source, inputs or profile changed")
            seed_run = run / f"seed_{seed}"
            command = ["-u", "-B", str(ROOT / "scripts/run_lbf_fcp_ego.py"), str(seed_run),
                       "--config", str(ROOT / f"configs/lbf_fcp/ego_seed{seed}.json"), "--action", "train",
                       "--expected-peak-mib", str(args.expected_peak_mib)]
            status.update(active_seed=seed, active_run=str(seed_run), started_at=datetime.now(timezone.utc).isoformat())
            write_json(run / "status.json", status)
            with (run / f"seed_{seed}.log").open("x") as log:
                child = subprocess.Popen(guarded_worker_command(ROOT / "envs/jaxaht/bin/python", command),
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                status["active_monitored_launcher_pid"] = child.pid
                write_json(run / "status.json", status)
                code = child.wait()
            if code:
                raise RuntimeError(f"Ego seed{seed} failed with returncode{code}; later seeds remain unstarted")
            status["results"][str(seed)] = validate_completed(seed_run, frozen["protocols"][str(seed)])
            status["completed_seeds"].append(seed)
            status.update(active_seed=None, active_monitored_launcher_pid=None)
            write_json(run / "status.json", status)
            child = None
        status.update(status="complete", completed_seed_count=3, completed_environment_steps=299_880_000,
                      finished_at=datetime.now(timezone.utc).isoformat())
    except BaseException as error:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
        status.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(run / "status.json", status)
        raise
    write_json(run / "status.json", status)


if __name__ == "__main__":
    main()
