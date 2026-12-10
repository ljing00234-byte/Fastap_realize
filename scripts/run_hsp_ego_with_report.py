"""Run the monitored ego trainer, then fill HTML only after final evaluation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hsp_ego_counter_circuit_biased18.json")
    args = parser.parse_args()
    run_dir, resume, config = (p.resolve() for p in (args.run_dir, args.resume, args.config))
    for path in (run_dir, resume, config):
        path.relative_to(ROOT)
    python = str(ROOT / "envs/hsp-gpu/bin/python")
    command = [python, "-B", str(ROOT / "scripts/run_hsp_ego.py"), str(run_dir),
               "--config", str(config), "--action", "train", "--resume", str(resume)]
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)
    status = json.loads((run_dir / "status.json").read_text())
    if status.get("status") != "complete" or status.get("target_complete") is not True:
        raise RuntimeError("Formal training did not reach its target; HTML results remain unfilled")
    result = subprocess.run([python, "-B", str(ROOT / "scripts/export_hsp_ego_report.py"),
                             "--ego-run-dir", str(run_dir), "--config", str(config)], cwd=ROOT, check=False)
    (run_dir / "html_report_status.json").write_text(json.dumps(
        dict(returncode=result.returncode, path=str(ROOT / "reports/hsp-ego/index.html")), indent=2) + "\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
