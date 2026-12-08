"""Offline statistical checks: no JAX import, CUDA context, or training required."""

import json
import math
from pathlib import Path
import statistics

import pytest

from nest_motivation import analyze_training as analysis


@pytest.fixture
def runs(tmp_path, monkeypatch):
    # The production analyzer requires outputs/ containment. Its synthetic root
    # stays inside pytest's explicitly project-local --basetemp directory.
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    base = tmp_path / "outputs"
    base.mkdir()
    reference = base / "reference.json"
    reference.write_text(json.dumps({"status": "passed", "passed_script_count": 16,
                                     "mean_returns": [100] * 16, "script_source_sha256": "fixture"}))
    paths = []
    for seed, own, other in ((7, 100, 50), (17, 200, 150), (27, 400, 300)):
        path = base / f"seed{seed}"
        path.mkdir()
        paths.append(path)
        ppo = {"steps_per_partner": 10_000_000, "num_envs": 128, "rollout_length": 128,
               "shaping_coefficient": 1, "shaping_fraction": 0.5, "horizon": 400}
        config = {"identity": {"seed": seed, "script_sha256": "fixture", "ppo": ppo},
                  "config": {"seed": seed, "ppo": ppo, "eval_episodes": 100,
                             "validation_json": str(reference), "partner_ids": list(range(20))}}
        (path / "config.json").write_text(json.dumps(config))
        raw = [[own if row == col else own / 2 for col in range(20)] for row in range(16)]
        raw[0][1] = other
        for partner in range(16, 20):
            for cell in analysis.training_cells(partner):
                raw[cell][partner] = own
        (path / "crossplay.json").write_text(json.dumps({"experiment1": {"raw_returns": raw}}))
        for partner in range(20):
            directory = path / "partners" / analysis.label(partner)
            directory.mkdir(parents=True)
            history = [{"environment_steps": steps, "shaping_weight": 0, "learning_rate": 1e-5,
                        "validation": {str(cell): {"mean": own} for cell in analysis.training_cells(partner)}}
                       for steps in (8_000_000, 9_000_000, 10_000_000)]
            (directory / "validation.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
            evaluation = {"partner_id": partner, "seed": seed, "evaluation_seed": 3_000_000 + seed,
                          "environment_steps": 10_000_000,
                          "cells": {str(cell): {"mean": raw[cell][partner]} for cell in range(16)}}
            (directory / "evaluation.json").write_text(json.dumps(evaluation))
    return paths, reference, base


def mutate_json(path, callback):
    value = json.loads(path.read_text())
    callback(value)
    path.write_text(json.dumps(value))


def test_standard_error_uses_training_seed_means(runs):
    paths, reference, base = runs
    result = analysis.analyze(paths, base / "combined", reference)["experiment1"]
    assert result["status"] == "complete"
    assert result["raw_returns"][0][0] == pytest.approx(statistics.mean([100, 200, 400]))
    assert result["standard_errors"][0][0] == pytest.approx(statistics.stdev([100, 200, 400]) / math.sqrt(3))
    assert result["metadata"]["empirically_stable_partners"] == 60


def test_normalize_each_seed_before_aggregation(runs):
    paths, reference, base = runs
    result = analysis.analyze(paths, base / "combined", reference)["experiment1"]
    expected = statistics.mean([50 / 100, 150 / 200, 300 / 400])
    ratio_of_means = statistics.mean([50, 150, 300]) / statistics.mean([100, 200, 400])
    assert result["normalized_returns"][0][1] == pytest.approx(expected)
    assert result["normalized_returns"][0][1] != pytest.approx(ratio_of_means)


def test_missing_seed_propagates_without_imputation(runs):
    paths, reference, base = runs
    mutate_json(paths[2] / "crossplay.json", lambda data: data["experiment1"]["raw_returns"][0].__setitem__(1, None))
    mutate_json(paths[2] / "partners/BR-S1V2/evaluation.json", lambda data: data["cells"].pop("0"))
    result = analysis.analyze(paths, base / "missing", reference)["experiment1"]
    assert result["status"] == "partial"
    assert result["raw_returns"][0][1] is None
    assert result["standard_errors"][0][1] is None
    assert result["normalized_returns"][0][1] is None
    assert result["metadata"]["raw_valid_seed_counts"][0][1] == 2
    assert result["raw_returns"][0][0] is not None


def test_zero_plateau_is_not_stability():
    history = [{"environment_steps": steps, "shaping_weight": 0, "validation": {"0": {"mean": 0}}}
               for steps in (8_000_000, 9_000_000, 10_000_000)]
    final = {"environment_steps": 10_000_000, "evaluation_seed": 3_000_007, "cells": {"0": {"mean": 0}}}
    result = analysis.evaluate_stability(0, history, final, {}, 7, [100] * 16)
    assert result["passed"] is False
    assert "checkpoint_return_below_positive_reference_threshold" in result["cells"]["0"]["reasons"]


def test_different_training_conditions_are_rejected(runs):
    paths, reference, base = runs
    mutate_json(paths[2] / "config.json", lambda data: data["config"]["ppo"].__setitem__("shaping_fraction", 0.8))
    with pytest.raises(ValueError, match="conditions differ"):
        analysis.analyze(paths, base / "mismatch", reference)


def test_tuning_seed_is_separated_from_replication_summary(runs):
    paths, reference, base = runs
    analysis.analyze(paths, base / "combined", reference)
    result = json.loads((base / "combined/independent-replication-report-results.json").read_text())["experiment1"]
    assert result["seeds"] == [17, 27]
    assert result["raw_returns"][0][0] == 300
    assert result["standard_errors"][0][0] == 100
    assert result["metadata"]["tuning_seeds"] == []


def test_missing_checkpoint_history_does_not_imply_complete_analysis(runs):
    paths, reference, base = runs
    (paths[0] / "partners/BR-S1V1/validation.jsonl").unlink()
    result = analysis.analyze(paths, base / "no_history", reference)["experiment1"]
    assert result["status"] == "partial"
    assert result["metadata"]["raw_matrix_complete"] is True
    assert result["metadata"]["stability_data_complete"] is False
    assert result["metadata"]["convergence_validated"] is False
    assert result["normalized_returns"][0] == [None] * 20


def test_known_better_response_invalidates_normalization_reference(runs):
    paths, reference, base = runs
    # Keep the specialist stable and positive, but introduce an observed response
    # twice as good. Passing the handwritten baseline alone is insufficient.
    mutate_json(paths[0] / "crossplay.json", lambda data: data["experiment1"]["raw_returns"][0].__setitem__(1, 200))
    mutate_json(paths[0] / "partners/BR-S1V2/evaluation.json", lambda data: data["cells"]["0"].__setitem__("mean", 200))
    result = analysis.analyze(paths, base / "inferior", reference)["experiment1"]
    own = result["metadata"]["per_seed"][0]["specialist_candidate_gaps"][0]
    assert own["empirical_stability_passed"] is True
    assert own["own_over_best"] == 0.5
    assert own["candidate_response_threshold_passed"] is False
    assert result["normalized_returns"][0] == [None] * 20
