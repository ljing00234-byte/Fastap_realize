"""Audit selected HSP training logs using only the Python standard library.

Run: python3 scripts/audit_hsp_training.py
This reads manifest-selected training directories and never imports JAX.
The report describes changing training policies, not frozen-policy convergence.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

if __package__:
    from .plot_hsp_training import (
        ROOT, episode_observations, project_path, read_records, weighted_episode_mean,
    )
else:
    from plot_hsp_training import (
        ROOT, episode_observations, project_path, read_records, weighted_episode_mean,
    )


METRICS = (
    "training_reward_mean", "hidden_event_reward_mean", "dense_reward_mean",
    "task_component_mean", "entropy", "approx_kl", "clip_fraction",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics_of(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "sd_of_logged_update_means": statistics.pstdev(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def window(rows, lower, upper):
    rows = [r for r in rows if lower < r["environment_steps"] <= upper]
    observations = episode_observations(rows)
    return {
        "lower_step_exclusive": lower,
        "upper_step_inclusive": upper,
        "logged_updates": len(rows),
        "first_logged_step": rows[0]["environment_steps"] if rows else None,
        "last_logged_step": rows[-1]["environment_steps"] if rows else None,
        "completed_episodes_in_logged_updates": sum(n for n, _ in observations),
        "episode_weighted_task_return": weighted_episode_mean(observations),
        "task_return_update_statistics": statistics_of([s for _, s in observations]),
        "per_role_metrics": {
            name: [statistics_of([r["metrics"].get(name, [None, None])[role]
                                  for r in rows]) for role in range(2)]
            for name in METRICS
        },
    }


def gap_histogram(rows):
    gaps = [b["update"] - a["update"] for a, b in zip(rows, rows[1:])]
    return {str(g): gaps.count(g) for g in sorted(set(gaps))}


def audit_candidate(item, candidate):
    directory = project_path(candidate["training_dir"])
    if project_path(item["model_path"]).parent.parent != directory:
        raise ValueError(f"Selected model and manifest training_dir disagree: seed {item['seed']}")
    rows, provenance = read_records([directory])
    windows = [window(rows, i * 1_000_000, (i + 1) * 1_000_000) for i in range(10)]
    tail = [r for r in rows if r["environment_steps"] > 9_000_000]
    residuals = [
        abs(r["metrics"]["training_reward_mean"][role] - sum(
            r["metrics"][name][role] for name in
            ("hidden_event_reward_mean", "dense_reward_mean", "task_component_mean")
        )) for r in rows for role in range(2)
    ]
    nonfinite = [
        {"update": r["update"], "name": name, "role": role}
        for r in rows for name in METRICS
        for role, value in enumerate(r["metrics"].get(name, []))
        if not math.isfinite(value)
    ]
    expected_tail = list(range(2813, 3126))  # 3,200 transitions/update; final (9M, 10M].
    return {
        "seed": item["seed"], "training_dir": str(directory),
        "metrics_sha256": sha256(directory / "metrics.jsonl"),
        "config_sha256": sha256(directory / "config.json"),
        "logged_updates": len(rows), "first_update": rows[0]["update"],
        "first_environment_steps": rows[0]["environment_steps"],
        "last_update": rows[-1]["update"],
        "last_environment_steps": rows[-1]["environment_steps"],
        "logged_update_count_fraction": len(rows) / rows[-1]["update"],
        "update_gap_histogram": gap_histogram(rows),
        "last_million_update_gap_histogram": gap_histogram(tail),
        "last_million_all_expected_updates_present": [r["update"] for r in tail] == expected_tail,
        "read_warnings": provenance["warnings"],
        "hidden_weights": provenance["configuration"]["hidden_weights"],
        "one_million_step_windows": windows,
        "last_million_200k_windows": [
            window(rows, i * 200_000, (i + 1) * 200_000) for i in range(45, 50)
        ],
        "last_100k": window(rows, 9_900_000, 10_000_000),
        "task_change_last_million_vs_previous": (
            windows[-1]["episode_weighted_task_return"]
            - windows[-2]["episode_weighted_task_return"]
        ),
        "reward_sum_max_absolute_residual": max(residuals),
        "nonfinite_metric_values": nonfinite,
        "entropy_uniform_six_action_reference_nats": math.log(6),
        "evaluation_original_stochastic_mean": item["quality"]["learned_stochastic"]["task_return_mean"],
        "evaluation_original_greedy_mean": item["quality"]["learned_greedy"]["task_return_mean"],
        "convergence_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population-dir", type=Path,
                        default=ROOT / "outputs/hsp_population_20261209")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "outputs/hsp_teammate_check_20261210/training_audit.json")
    args = parser.parse_args()
    pool, output = project_path(args.population_dir), project_path(args.output)
    manifest_path, selected_path = pool / "manifest.json", pool / "selected/selected_pool.json"
    manifest, selected = (json.loads(p.read_text()) for p in (manifest_path, selected_path))
    candidates = {c["seed"]: c for c in manifest["candidates"]}
    records = [audit_candidate(item, candidates[item["seed"]]) for item in selected["teammates"]]
    coverage = {
        "last_million_all_contiguous_updates": all(
            c["last_million_all_expected_updates_present"] for c in records),
        "last_million_updates_per_candidate": {
            str(c["seed"]): c["one_million_step_windows"][-1]["logged_updates"] for c in records},
        "last_million_completed_training_episodes_per_candidate": {
            str(c["seed"]): c["one_million_step_windows"][-1]["completed_episodes_in_logged_updates"]
            for c in records},
        "early_resume_prefix_missing": {
            str(c["seed"]): {"first_logged_update": c["first_update"],
                             "first_logged_environment_steps": c["first_environment_steps"]}
            for c in records if c["first_update"] > 1},
    }
    report = {
        "format": "hsp-selected-training-audit-v1",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "manifest_path": str(manifest_path), "manifest_sha256": sha256(manifest_path),
        "selected_pool": str(selected_path), "selected_pool_sha256": sha256(selected_path),
        "audit_script_sha256": sha256(Path(__file__)),
        "selected_seeds": [c["seed"] for c in records],
        "method": "CPU-only parsing of selected manifest training_dir metrics.jsonl. Fixed "
                  "environment-step windows; episode means weighted by logged completion counts. "
                  "Missing updates are not interpolated.",
        "limitations": [
            "Training policies change during optimization; these are training trends, not frozen-policy evaluation.",
            "For this selected cohort, the final 1M steps contain every update (313 per candidate, "
            "2504 completed training episodes). Seeds 7 and 8 omit early pre-resume updates. "
            "Check coverage_findings when using another cohort.",
            "Update-mean variability is not individual episode variability or an independent evaluation confidence interval.",
            "Entropy is sampled-state policy entropy in nats, not a convergence certificate.",
            "Reward decomposition and descriptive trends do not establish causal explanations.",
        ],
        "coverage_findings": coverage, "candidates": records,
        "checks": {
            "all_end_at_10m": all(c["last_environment_steps"] == 10_000_000 for c in records),
            "all_finite_metrics": all(not c["nonfinite_metric_values"] for c in records),
            "max_reward_sum_absolute_residual": max(c["reward_sum_max_absolute_residual"] for c in records),
        },
        "convergence_verified": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "selected_count": len(records), "checks": report["checks"]}))


if __name__ == "__main__":
    main()
