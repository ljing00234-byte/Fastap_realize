"""Launch one LBF FCP recurrent ego through the existing physical-GPU2 monitor."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lbf_gpu.fcp_ego_protocol import build_protocol, local, read, write_json


def check_storage():
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/lbf-env.sh before GPU execution")
    for variable in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
        path = Path(os.environ.get(variable, "")).resolve()
        if ROOT not in path.parents:
            raise RuntimeError(f"{variable} must refer to a project-local cache or temporary directory")
    if shutil.disk_usage(ROOT).free < 5 * 1024 ** 3:
        raise RuntimeError("Keep at least5GiB SSD space before starting LBF ego execution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lbf_fcp/ego_seed1.json")
    parser.add_argument("--action", choices=("check", "profile", "train"), default="train")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--expected-peak-mib", type=int, default=3000)
    parser.add_argument("--allocator-overhead-mib", type=int, default=768)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--check-config", action="store_true", help="Validate settings before the frozen FCP pool exists")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir, args.config = local(args.run_dir), local(args.config)
    args.run_dir.relative_to(ROOT / "outputs")
    if args.run_dir == ROOT / "outputs" or args.expected_peak_mib < args.allocator_overhead_mib + 256:
        parser.error("Use a dedicated output directory and sufficient allocator budget")
    if args.resume is not None:
        args.resume = local(args.resume)
    if args.check_config:
        from lbf_gpu.fcp_ego_protocol import validate_configuration
        print(dict(status="configuration_verified", **validate_configuration(read(args.config))))
        return
    protocol = build_protocol(args.config)
    if args.check_inputs:
        print(dict(status="inputs_verified", partner_count=len(protocol["partners"]),
                   target_updates=protocol["target_updates"], actual_environment_steps=protocol["actual_environment_steps"]))
        return
    check_storage()
    if not args.worker:
        # Registration must be added only after the active Overcooked suite has
        # ended; changing its frozen monitor now would invalidate that suite.
        if "scripts/run_lbf_fcp_ego.py" not in (ROOT / "scripts/gpu2_monitor.py").read_text():
            raise RuntimeError("Register this LBF launcher in GPU2 pending reservations after the Overcooked suite ends")
        if args.run_dir.exists() and any(args.run_dir.iterdir()):
            raise ValueError("Use a fresh output directory, including for a resumed segment")
        write_json(args.run_dir / "protocol.json", protocol)
        write_json(args.run_dir / "status.json", dict(status="waiting_for_gpu_admission", action=args.action))
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--config", str(args.config),
                   "--action", args.action, "--expected-peak-mib", str(args.expected_peak_mib),
                   "--allocator-overhead-mib", str(args.allocator_overhead_mib), "--worker"]
        if args.resume is not None:
            command.extend(("--resume", str(args.resume)))
        from scripts.gpu2_monitor import run_monitored
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        try:
            run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                          python=ROOT / "envs/jaxaht/bin/python")
        except BaseException as error:
            write_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(error).__name__}: {error}"))
            raise
        return
    try:
        if read(args.run_dir / "protocol.json") != protocol:
            raise ValueError("Sources or inputs changed between GPU admission and worker startup")
        from hsp_gpu.execution import configure_execution, execution_provenance
        flags = configure_execution(protocol["configuration"])
        from scripts.run_nest_experiment1 import initialize_gpu
        jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
        write_json(args.run_dir / "gpu.json", gpu)
        write_json(args.run_dir / "execution.json", execution_provenance(protocol["configuration"], flags))
        with jax.default_device(jax.devices("gpu")[0]):
            from lbf_gpu.fcp_ego_runner import run
            run(args.run_dir, args, protocol)
    except BaseException as error:
        write_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(error).__name__}: {error}"))
        raise


if __name__ == "__main__":
    main()
