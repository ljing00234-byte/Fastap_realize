"""Pure-host normalization of saved ego results by empirical responses.

This command does not run evaluation or invent missing partner scores. Inputs
must contain actual >=100 per-episode returns for every partner and physical
seat. An early validation-selected response checkpoint is acceptable only when
its separate training run has completed the declared >=10M-step budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.evaluation_protocol import normalize_partner_seat, TASK_REWARD_DEFINITION


def records_from_document(value):
    if isinstance(value, list):
        records = value
    elif isinstance(value, dict):
        records = value.get("normalization_records", value.get("empirical_response_records"))
    else:
        records = None
    if not isinstance(records, list) or not records or not all(isinstance(x, dict) for x in records):
        raise ValueError("Input has no saved per-episode normalization records; evaluation must run first")
    return records


def indexed_records(records, label):
    result = {}
    for record in records:
        name, seat = record.get("partner_id"), record.get("ego_physical_player")
        if not isinstance(name, str) or not name or type(seat) is not int or seat not in (0, 1):
            raise ValueError(f"{label} has invalid partner ID or physical seat")
        key = (name, seat)
        if key in result:
            raise ValueError(f"Duplicate {label} record: {key}; select a response using validation, not final-test scores")
        result[key] = record
    if not result:
        raise ValueError(f"No {label} records; evaluation must run first")
    for name, _ in result:
        if (name, 0) not in result or (name, 1) not in result:
            raise ValueError(f"{label} lacks one physical seat for partner {name}")
    return result


def normalize_records(ego_records, response_records):
    ego, response = indexed_records(ego_records, "ego"), indexed_records(response_records, "response")
    if set(ego) != set(response):
        missing = sorted(set(ego) - set(response))
        extra = sorted(set(response) - set(ego))
        raise ValueError(f"Partner/seat sets must match exactly; missing responses={missing}, extra responses={extra}")
    if any(not isinstance(record.get("ego_export_sha256"), str)
           or not record["ego_export_sha256"].strip() for record in ego.values()):
        raise ValueError("Every ego record must identify its evaluated ego checkpoint with ego_export_sha256")
    exports = {record["ego_export_sha256"] for record in ego.values()}
    if len(exports) != 1:
        raise ValueError("One normalization output must refer to one ego checkpoint; do not pool different training seeds")
    normalized = [normalize_partner_seat(ego[key], response[key]) for key in sorted(ego)]
    by_seat = {}
    for seat in (0, 1):
        rows = [row for row in normalized if row["ego_physical_player"] == seat]
        defined = [row["normalized_task_return"] for row in rows if row["normalized_task_return"] is not None]
        by_seat[str(seat)] = dict(partners=len(rows), defined_normalizations=len(defined),
            undefined_partner_ids=[row["partner_id"] for row in rows if row["normalized_task_return"] is None],
            mean_partner_normalized_task_return=mean(defined) if defined else None,
            aggregation="Unweighted mean of defined per-partner ratios; undefined denominators are listed, not replaced by zero.")
    return dict(format="overcooked-empirical-response-normalization-v1",
                task_reward_definition=TASK_REWARD_DEFINITION,
                ego_export_sha256=next(iter(exports)),
                records=normalized, by_ego_physical_player=by_seat,
                best_response_optimality_verified=False,
                all_response_convergence_verified=all(row["response_convergence_verified"] for row in normalized),
                interpretation="Native task-return ratios to independently trained empirical responses, "
                               "matched by partner bytes/source, physical ego seat and evaluation RNG. "
                               "These estimates are not guarantees of optimal response performance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON result file under the project directory")
    parser.add_argument("--ego-evaluation", type=Path, action="append", required=True,
                        help="Saved evaluation.json with normalization_records; repeat for learned and script partners")
    parser.add_argument("--response-records", type=Path, nargs="+", required=True,
                        help="Completed empirical_response_records.json files for exactly the same partners")
    parser.add_argument("--check-inputs", action="store_true", help="Validate and calculate in memory without writing")
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT)
    if output.suffix != ".json":
        parser.error("Output must be a .json file")
    paths = [*args.ego_evaluation, *args.response_records]
    resolved = []
    for path in paths:
        path = path.resolve()
        path.relative_to(ROOT)
        if path == output:
            raise ValueError("Output must not overwrite an input")
        resolved.append(path)
    values = [records_from_document(json.loads(path.read_text())) for path in resolved]
    ego_count = len(args.ego_evaluation)
    ego_records = [record for group in values[:ego_count] for record in group]
    response_records = [record for group in values[ego_count:] for record in group]
    result = normalize_records(ego_records, response_records)
    result["input_sha256"] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in resolved}
    if args.check_inputs:
        print(json.dumps(dict(status="saved_evaluations_verified_no_simulation", partner_seat_records=len(result["records"]))))
        return
    if output.exists():
        raise ValueError("Use a new output file to preserve previous normalization results")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(json.dumps(dict(output=str(output), partner_seat_records=len(result["records"]))))


if __name__ == "__main__":
    main()
