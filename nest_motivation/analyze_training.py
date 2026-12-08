"""Offline training diagnostics and conservative cross-seed NEST summaries.

This module uses the Python standard library only. It does not load JAX, initialize
CUDA, train policies, or silently pool evaluation episodes as independent seeds.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
ROWS, COLS = 16, 20
TUNING_SEEDS = {7}
EXPECTED_REPLICATION_SEEDS = {17, 27}


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def matrix():
    return [[None for _ in range(COLS)] for _ in range(ROWS)]


def label(partner):
    return f"BR-S{partner // 4 + 1}V{partner % 4 + 1}" if partner < 16 else f"Shared-S{partner - 15}"


def training_cells(partner):
    return [partner] if partner < 16 else list(range((partner - 16) * 4, (partner - 16) * 4 + 3))


def reject_constant(value):
    raise ValueError(f"Nonfinite JSON constant: {value}")


def read_json(path, hashes, optional=False):
    if not path.exists() and optional:
        return None
    payload = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload, parse_constant=reject_constant)


def read_jsonl(path, hashes, warnings):
    if not path.exists():
        return []
    payload = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(payload).hexdigest()
    lines = payload.decode("utf-8").splitlines()
    records = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line, parse_constant=reject_constant))
        except (ValueError, json.JSONDecodeError):
            if number == len(lines) and not payload.endswith(b"\n"):
                warnings.append(f"Ignored incomplete trailing JSONL record: {path}:{number}")
            else:
                raise ValueError(f"Invalid JSONL record: {path}:{number}") from None
    return records


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def conditions(config):
    """Compare algorithm, code, dependencies and evaluation controls, not paths/seeds."""
    excluded = {"seed", "run_dir", "output_dir", "validation_json", "resume", "evaluate_only",
                "partner_ids", "created_at", "time", "gpu_uuid"}

    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()
                    if key not in excluded and not key.endswith("_path") and not key.endswith("_dir")}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return {"identity": clean(config.get("identity", {})), "config": clean(config.get("config", {}))}


def checkpoint_steps(record):
    value = record.get("environment_steps", record.get("steps"))
    return int(value) if finite(value) and value >= 0 else None


def shaping_weight(record, ppo):
    if finite(record.get("shaping_weight")):
        return record["shaping_weight"]
    steps = checkpoint_steps(record)
    denominator = ppo.get("steps_per_partner", 0) * ppo.get("shaping_fraction", 0)
    if steps is None or denominator <= 0:
        return None
    # The checkpoint follows an update whose shaping was set at its start.
    batch = ppo.get("num_envs", 0) * ppo.get("rollout_length", 0)
    return ppo.get("shaping_coefficient", 1) * max(0, 1 - max(0, steps - batch) / denominator)


def cell_mean(cells, cell):
    entry = cells.get(str(cell), cells.get(cell, {})) if isinstance(cells, dict) else {}
    value = entry.get("mean") if isinstance(entry, dict) else None
    return float(value) if finite(value) else None


def evaluate_stability(partner, history, evaluation, ppo, seed, references):
    by_steps = {checkpoint_steps(row): row for row in history if checkpoint_steps(row) is not None}
    ordered = [by_steps[key] for key in sorted(by_steps)]
    zeros = [row for row in ordered if shaping_weight(row, ppo) == 0]
    selected = zeros[-3:]
    final = evaluation or {}
    final_seed = final.get("evaluation_seed")
    independent = (final_seed is not None and final_seed != seed and final_seed != 2_000_000 + seed)
    final_cells = final.get("cells", {})
    detail = {}
    for cell in training_cells(partner):
        values = [cell_mean(row.get("validation", row.get("cells", {})), cell) for row in selected]
        valid_values = len(values) == 3 and all(value is not None for value in values)
        threshold = 0.8 * references[cell]
        mean = statistics.mean(values) if valid_values else None
        width = max(values) - min(values) if valid_values else None
        tolerance = max(20.0, 0.1 * mean) if mean is not None else None
        final_mean = cell_mean(final_cells, cell)
        reasons = []
        if not valid_values:
            reasons.append("fewer_than_three_complete_zero_shaping_checkpoints")
        elif min(values) <= 0 or min(values) < threshold:
            reasons.append("checkpoint_return_below_positive_reference_threshold")
        if valid_values and width > tolerance:
            reasons.append("checkpoint_range_exceeds_tolerance")
        if not ordered or shaping_weight(ordered[-1], ppo) != 0:
            reasons.append("latest_checkpoint_not_in_zero_shaping_phase")
        if final_mean is None or final_mean <= 0 or final_mean < threshold:
            reasons.append("final_evaluation_below_positive_reference_threshold")
        if not independent:
            reasons.append("independent_final_evaluation_seed_not_established")
        final_steps = checkpoint_steps(final)
        if selected and (final_steps is None or final_steps < checkpoint_steps(selected[-1])):
            reasons.append("final_evaluation_precedes_selected_checkpoint")
        detail[str(cell)] = {
            "passed": not reasons, "reasons": reasons, "handwritten_reference_mean": references[cell],
            "required_mean": threshold, "checkpoint_means": values, "checkpoint_mean": mean,
            "checkpoint_range": width, "allowed_range": tolerance, "final_mean": final_mean,
        }
    return {"passed": all(item["passed"] for item in detail.values()), "training_cells": training_cells(partner),
            "available_checkpoint_count": len(ordered), "zero_shaping_checkpoint_count": len(zeros),
            "selected_steps": [checkpoint_steps(row) for row in selected],
            "selected_learning_rates": [row.get("learning_rate") for row in selected],
            "independent_final_evaluation": independent, "final_evaluation_seed": final_seed,
            "cells": detail}


def curve_summary(records):
    by_update = {row.get("update", row.get("environment_steps")): row for row in records if "entropy" in row}
    rows = list(by_update.values())
    rows.sort(key=lambda row: row.get("environment_steps", 0))
    if not rows:
        return {"logged_windows": 0}
    def values(key):
        return [row[key] for row in rows if finite(row.get(key))]
    entropy, returns = values("entropy"), values("episode_mean_return")
    return {"logged_windows": len(rows), "first_steps": rows[0].get("environment_steps"),
            "last_steps": rows[-1].get("environment_steps"),
            "first_entropy": entropy[0] if entropy else None,
            "minimum_entropy": min(entropy) if entropy else None,
            "last_entropy": entropy[-1] if entropy else None,
            "maximum_window_return": max(returns) if returns else None,
            "final_window_return": returns[-1] if returns else None,
            "note": "Episode return is a window aggregate. Other historical metrics may describe only the final update of a logging window."}


def load_run(run_dir, references, reference_hash):
    hashes, warnings = {}, []
    config = read_json(run_dir / "config.json", hashes)
    seed = config.get("config", {}).get("seed", config.get("identity", {}).get("seed"))
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"Run has no integer training seed: {run_dir}")
    ppo = config.get("config", {}).get("ppo", config.get("identity", {}).get("ppo", {}))
    if not ppo:
        raise ValueError(f"Run has no PPO configuration: {run_dir}")
    source_script_hash = config.get("identity", {}).get("script_sha256")
    if source_script_hash != reference_hash:
        raise ValueError(f"Script implementation does not match the feasibility reference: {run_dir}")
    crossplay = read_json(run_dir / "crossplay.json", hashes, optional=True) or {}
    raw_source = (crossplay.get("experiment1") or {}).get("raw_returns")
    if raw_source is not None and (len(raw_source) != ROWS or any(len(row) != COLS for row in raw_source)):
        raise ValueError(f"Invalid crossplay matrix dimensions: {run_dir}")
    raw = matrix()
    for i in range(ROWS):
        for j in range(COLS):
            if raw_source is not None and finite(raw_source[i][j]):
                raw[i][j] = float(raw_source[i][j])
    status = read_json(run_dir / "status.json", hashes, optional=True)
    partners = {}
    for partner in range(COLS):
        directory = run_dir / "partners" / label(partner)
        history = read_jsonl(directory / "validation.jsonl", hashes, warnings)
        metrics = read_jsonl(directory / "metrics.jsonl", hashes, warnings)
        evaluation = read_json(directory / "evaluation.json", hashes, optional=True)
        if evaluation is not None:
            if evaluation.get("partner_id") != partner or evaluation.get("seed") != seed:
                raise ValueError(f"Evaluation identity mismatch: {directory}")
            for cell in range(ROWS):
                value = cell_mean(evaluation.get("cells", {}), cell)
                if value is not None:
                    if raw[cell][partner] is not None and abs(value - raw[cell][partner]) > 1e-8:
                        raise ValueError(f"Evaluation and crossplay disagree: {directory}, cell {cell}")
                    raw[cell][partner] = value
        partners[str(partner)] = {
            "label": label(partner), "empirical_stability": evaluate_stability(
                partner, history, evaluation, ppo, seed, references),
            "curve_summary": curve_summary(metrics), "validation_history": history,
            "metrics": metrics, "evaluation": evaluation,
        }
    normalized, valid_references, gap_checks = matrix(), [], []
    for cell, row in enumerate(raw):
        own = row[cell]
        candidates = [(value, partner) for partner, value in enumerate(row) if value is not None]
        best, best_partner = max(candidates) if candidates else (None, None)
        ratio = own / best if own is not None and best is not None and best > 0 else None
        candidate_check = ratio is not None and own > 0 and ratio >= 0.8
        stable = partners[str(cell)]["empirical_stability"]["passed"]
        valid = own is not None and own > 0 and stable and candidate_check
        valid_references.append(valid)
        gap_checks.append({"cell": cell, "own_mean": own, "best_observed_mean": best,
                           "best_observed_partner": label(best_partner) if best_partner is not None else None,
                           "candidate_count": len(candidates), "candidate_pool_complete": len(candidates) == COLS,
                           "gap": best - own if best is not None and own is not None else None,
                           "own_over_best": ratio, "candidate_response_threshold_passed": candidate_check,
                           "empirical_stability_passed": stable, "reference_valid": valid,
                           "note": "Best observed response is a lower bound from the evaluated candidate pool, not an optimal-response certificate."})
        if valid:
            normalized[cell] = [None if value is None else value / own for value in row]
    return {"run_dir": str(run_dir), "seed": seed,
            "seed_role": "tuning" if seed in TUNING_SEEDS else "independent_replication",
            "config": config, "training_conditions": conditions(config), "source_hashes": hashes,
            "warnings": warnings, "status": status, "raw_returns": raw,
            "normalized_returns": normalized, "valid_reference_rows": valid_references,
            "specialist_candidate_gaps": gap_checks, "partners": partners}


def aggregate_matrices(runs, key):
    means, errors = matrix(), matrix()
    counts = [[0] * COLS for _ in range(ROWS)]
    for row in range(ROWS):
        for col in range(COLS):
            values = [run[key][row][col] for run in runs]
            counts[row][col] = sum(value is not None for value in values)
            # Never fill a missing seed from another seed or average differing subsets.
            if len(values) and all(value is not None for value in values):
                means[row][col] = statistics.mean(values)
                errors[row][col] = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return means, errors, counts


def report(runs, diagnostics_path):
    seeds = [run["seed"] for run in runs]
    raw, errors, raw_counts = aggregate_matrices(runs, "raw_returns")
    normalized, normalized_errors, normalized_counts = aggregate_matrices(runs, "normalized_returns")
    raw_complete = all(value is not None for row in raw for value in row)
    stability_data_complete = all(
        partner["evaluation"] is not None
        and partner["empirical_stability"]["zero_shaping_checkpoint_count"] >= 3
        and all(len(cell["checkpoint_means"]) == 3
                and all(value is not None for value in cell["checkpoint_means"])
                and cell["final_mean"] is not None
                for cell in partner["empirical_stability"]["cells"].values())
        for run in runs for partner in run["partners"].values())
    complete = raw_complete and stability_data_complete
    stable_count = sum(partner["empirical_stability"]["passed"] for run in runs for partner in run["partners"].values())
    valid_count = sum(sum(run["valid_reference_rows"]) for run in runs)
    all_stable = stable_count == len(runs) * COLS
    tuning = [seed for seed in seeds if seed in TUNING_SEEDS]
    independent = [seed for seed in seeds if seed not in TUNING_SEEDS]
    ppo = runs[0]["config"].get("config", {}).get("ppo", {})
    finding = {
        "zh": (f"已汇总 {len(runs)} 个训练种子；{stable_count}/{len(runs) * COLS} 个伙伴通过经验稳定性门槛，"
               f"{valid_count}/{len(runs) * ROWS} 个专门伙伴满足归一化基准条件。"
               + (f"种子 {tuning} 参与调参；独立复核种子为 {independent}。" if tuning else f"本汇总仅包含独立复核种子 {independent}。")
               + "误差条按训练种子计算。经验稳定不等于最优响应，学习率趋零也可能形成假平台；未据此确认 NEST 动机假设。"),
        "en": (f"Aggregated {len(runs)} training seeds; {stable_count}/{len(runs) * COLS} partners pass the empirical stability gate, "
               f"and {valid_count}/{len(runs) * ROWS} specialists qualify as normalization references. "
               + (f"Seeds {tuning} were used for tuning; independent replication seeds are {independent}. " if tuning else f"Only independent replication seeds {independent} are included. ")
               + "Errors are computed across training seeds. Empirical stability does not certify an optimal response; a decaying learning rate can create a false plateau. These checks do not confirm the NEST motivation claims."),
    }
    return {"schema_version": 1, "updated_at": datetime.now(timezone.utc).isoformat(),
            "source": str(diagnostics_path), "experiment1": {
                "status": "complete" if complete else "partial", "seeds": seeds,
                "row_labels": [f"S{i // 4 + 1}V{i % 4 + 1}" for i in range(ROWS)],
                "column_labels": [label(i) for i in range(COLS)], "raw_returns": raw,
                "normalized_returns": normalized, "standard_errors": errors, "finding": finding,
                "metadata": {
                    "environment": "Overcooked Counter Circuit", "horizon": ppo.get("horizon"),
                    "requested_steps_per_partner": ppo.get("steps_per_partner"),
                    "eval_episodes": runs[0]["config"].get("config", {}).get("eval_episodes"),
                    "standard_error_unit": "across training-seed means; ddof=1; null for one seed",
                    "standard_error_caveat": "The tuning seed is not confirmatory evidence; use the independent-replication report for held-out seed summaries.",
                    "normalized_standard_errors": normalized_errors, "raw_valid_seed_counts": raw_counts,
                    "normalized_valid_seed_counts": normalized_counts,
                    "normalization_note": "Normalize within each seed using its own positive, empirically stable specialist that reaches at least 80% of its best observed candidate response; average ratios only when every requested seed is valid. No cross-seed imputation.",
                    "tuning_seeds": tuning, "independent_replication_seeds": independent,
                    "expected_replication_seeds": sorted(EXPECTED_REPLICATION_SEEDS),
                    "expected_replications_present": EXPECTED_REPLICATION_SEEDS.issubset(independent),
                    "empirical_stability": all_stable, "empirically_stable_partners": stable_count,
                    "convergence_validated": False, "optimal_response_certified": False,
                    "all_specialist_references_valid": valid_count == len(runs) * ROWS,
                    "valid_reference_rows": [all(run["valid_reference_rows"][row] for run in runs) for row in range(ROWS)],
                    "per_seed": [{"seed": run["seed"], "run_dir": run["run_dir"],
                                  "seed_role": run["seed_role"], "valid_reference_rows": run["valid_reference_rows"],
                                  "specialist_candidate_gaps": run["specialist_candidate_gaps"],
                                  "partner_stability": {key: value["empirical_stability"] for key, value in run["partners"].items()}}
                                 for run in runs],
                    "training_conditions_identical": True, "single_seed_pilot": len(runs) == 1,
                    "raw_matrix_complete": raw_complete, "stability_data_complete": stability_data_complete,
                    "smoke": any(run["config"].get("config", {}).get("smoke", False) for run in runs),
                    "interpretation": "Matrix completeness is separate from reference validity, empirical stability, and scientific support.",
                }}, "experiment2": None, "experiment3": None}


def analyze(run_dirs, output_dir, script_validation):
    output_dir = Path(output_dir).resolve()
    outputs = (ROOT / "outputs").resolve()
    if outputs not in output_dir.parents:
        raise ValueError("Output directory must be a subdirectory of this project's outputs/")
    paths = [Path(path).resolve() for path in run_dirs]
    if len(set(paths)) != len(paths) or not paths:
        raise ValueError("Provide distinct run directories")
    hashes = {}
    validation = read_json(Path(script_validation).resolve(), hashes)
    references = validation.get("mean_returns")
    if (validation.get("status") != "passed" or validation.get("passed_script_count") != ROWS
            or not isinstance(references, list) or len(references) != ROWS
            or not all(finite(value) and value > 0 for value in references)
            or not isinstance(validation.get("script_source_sha256"), str)
            or not validation["script_source_sha256"]):
        raise ValueError("Script validation requires 16 finite positive feasibility-reference means")
    runs = [load_run(path, references, validation.get("script_source_sha256")) for path in paths]
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must be distinct; repeated runs of one seed are not independent seeds")
    first = runs[0]["training_conditions"]
    if any(run["training_conditions"] != first for run in runs[1:]):
        raise ValueError("Training/evaluation conditions differ across runs. Aggregate matching configurations separately.")
    diagnostics_path = output_dir / "training-diagnostics.json"
    diagnostics = {"schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
                   "script_validation": str(Path(script_validation).resolve()),
                   "reference_source_hashes": hashes, "reference_means": references,
                   "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "criterion": {"name": "empirical_stability", "zero_shaping_checkpoints": 3,
                                 "minimum_fraction_of_handwritten_reference": 0.8,
                                 "range_tolerance": "max(20, 0.1 * mean of final three checkpoint means)",
                                 "independent_final_evaluation_required": True,
                                 "minimum_fraction_of_best_observed_response": 0.8,
                                 "normalization_requires_stability_and_candidate_response_check": True,
                                 "warning": "A zero-return plateau fails. These empirical gates do not establish an optimal response. Learning-rate decay may create a false plateau."},
                   "training_conditions_identical": True, "runs": runs}
    atomic_json(diagnostics_path, diagnostics)
    combined = report(runs, diagnostics_path)
    atomic_json(output_dir / "report-results.json", combined)
    independent = [run for run in runs if run["seed"] not in TUNING_SEEDS]
    if independent:
        atomic_json(output_dir / "independent-replication-report-results.json", report(independent, diagnostics_path))
    atomic_json(output_dir / "summary.json", {
        "seeds": seeds, "status": combined["experiment1"]["status"],
        "raw_populated_cells": sum(value is not None for row in combined["experiment1"]["raw_returns"] for value in row),
        "normalized_populated_cells": sum(value is not None for row in combined["experiment1"]["normalized_returns"] for value in row),
        "empirically_stable_partners": combined["experiment1"]["metadata"]["empirically_stable_partners"],
        "convergence_validated": False, "diagnostics": str(diagnostics_path)})
    return combined


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--script-validation", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = analyze(args.runs, args.output_dir, args.script_validation)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.exit(2, f"Cannot analyze training: {error}\n")
    print(json.dumps({"output_dir": str(args.output_dir), "status": result["experiment1"]["status"],
                      "seeds": result["experiment1"]["seeds"]}))


if __name__ == "__main__":
    main()
