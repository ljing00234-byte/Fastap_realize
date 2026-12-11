"""Monitored frozen-ego evaluation against action-verified official GPU scripts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.evaluation_protocol import validate_artifacts, script_evaluation_records
from hsp_gpu.layouts import HSP_COMMIT

NAMES = ("place_onion_in_pot", "deliver_soup", "place_onion_and_deliver_soup", "random3_only_onion_to_middle")


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def protocol(args):
    metadata = Path(str(args.ego) + ".json")
    record = json.loads(metadata.read_text())
    if record["payload_sha256"] != file_sha(args.ego):
        raise ValueError("Ego payload checksum differs from export metadata")
    evidence = {name: str(args.parity_dir / f"{name}.json") for name in args.scripts}
    entries = [dict(partner_id=f"script:{name}", kind="official_script", script_name=name,
                    reference_commit=HSP_COMMIT, gpu_adapter_verified=True, adapter_parity_report=path)
               for name, path in evidence.items()]
    validate_artifacts(entries, ROOT)
    files = [*sorted((ROOT / "hsp_gpu").glob("*.py")), Path(__file__).resolve(),
             ROOT / "scripts/gpu2_monitor.py", ROOT / "scripts/run_nest_experiment1.py"]
    return dict(format="overcooked-script-evaluation-protocol-v1", ego=str(args.ego),
                ego_payload_sha256=file_sha(args.ego), ego_metadata_sha256=file_sha(metadata),
                parity_reports=evidence, parity_report_sha256={name: file_sha(path) for name, path in evidence.items()},
                scripts=args.scripts, evaluation_seed=args.seed, episodes_per_placement=args.episodes_per_placement,
                execution_configuration={"execution": record.get("provenance", {}).get(
                    "configuration", {}).get("configuration", {}).get("execution", {})},
                source_sha256={str(p.relative_to(ROOT)): file_sha(p) for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ego", type=Path, required=True)
    parser.add_argument("--parity-dir", type=Path, required=True)
    parser.add_argument("--scripts", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--episodes-per-placement", type=int, default=100)
    parser.add_argument("--seed", type=int, default=30001)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("output", "ego", "parity_dir"):
        value = getattr(args, name).resolve()
        value.relative_to(ROOT)
        setattr(args, name, value)
    args.output.relative_to(ROOT / "outputs")
    if args.output == ROOT / "outputs" or args.episodes_per_placement < 100 or len(set(args.scripts)) != len(args.scripts):
        parser.error("Use a dedicated output, >=100 episodes/seat and unique script names")
    current = protocol(args)
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified_no_simulation", scripts=args.scripts,
                              episodes_per_placement=args.episodes_per_placement)))
        return
    if not args.worker:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Use a fresh output directory")
        write_json(args.output / "protocol.json", current)
        from scripts.gpu2_monitor import run_monitored
        command = [str(Path(__file__).resolve()), str(args.output), "--ego", str(args.ego),
                   "--parity-dir", str(args.parity_dir), "--scripts", *args.scripts,
                   "--episodes-per-placement", str(args.episodes_per_placement), "--seed", str(args.seed),
                   "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_monitored(args.output / "launches" / stamp, command, args.expected_peak_mib,
                      python=ROOT / "envs/hsp-gpu/bin/python")
        return
    if json.loads((args.output / "protocol.json").read_text()) != current:
        raise ValueError("Inputs or sources changed between admission and script evaluation")
    from hsp_gpu.execution import configure_execution, execution_provenance
    flags=configure_execution(current['execution_configuration'])
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    write_json(args.output/'execution.json',execution_provenance(current['execution_configuration'],flags))
    with jax.default_device(jax.devices("gpu")[0]):
        from hsp_gpu.ego_checkpoints import load_agent
        from hsp_gpu.script_evaluation import evaluate_ego_against_scripts
        ego, params, _ = load_agent(args.ego)
        report = evaluate_ego_against_scripts(ego, params, args.scripts, current["parity_reports"],
                                               seed=args.seed, episodes_per_placement=args.episodes_per_placement)
        report.update(ego_export_sha256=current["ego_payload_sha256"], gpu=gpu)
        report["normalization_records"] = script_evaluation_records(report, current["parity_reports"])
        write_json(args.output / "evaluation.json", report)
        print(json.dumps({key: report[key] for key in ("evaluated_episodes", "task_return_mean", "delivery_success_rate")}))


if __name__ == "__main__":
    main()
