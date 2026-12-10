#!/usr/bin/env python3
"""Audit saved HSP evaluations with CPU statistics only; never simulate a game.

Paired bootstrap comparisons retain placement and common episode RNG keys.
Intervals describe action-sampling uncertainty for one trained pair, not
training-seed uncertainty or unseen-partner generalization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("learned_stochastic", "learned_greedy", "role0_random", "role0_stay")
ACTIONS = ("north", "south", "east", "west", "stay", "interact")
# JaxMARL overcooked/common.py OBJECT_TO_INDEX; overcooked.py maps "dish"
# (9) to the cooked soup observation. These are inventory IDs, not events.
INVENTORY = {1: "empty", 3: "onion", 5: "plate", 9: "soup"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def paired_contrast(learned, control, rng, draws):
    """Equal-weight two-placement mean, with stratified paired resampling."""
    differences = [np.asarray(a, float) - np.asarray(b, float)
                   for a, b in zip(learned, control, strict=True)]
    bootstrap = []
    placements = []
    for physical_player, delta in enumerate(differences):
        sample_mean = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(axis=1)
        bootstrap.append(sample_mean)
        placements.append(dict(role0_physical_player=physical_player,
                               paired_episodes=len(delta), mean_difference=float(delta.mean()),
                               ci95=np.quantile(sample_mean, [0.025, 0.975]).tolist()))
    distribution = np.mean(bootstrap, axis=0)
    return dict(mean_difference=float(np.mean([d.mean() for d in differences])),
                ci95=np.quantile(distribution, [0.025, 0.975]).tolist(), placements=placements)


def longest_equal_run(values):
    start = 0
    best = (0, 0)
    for end in range(1, len(values) + 1):
        if end == len(values) or values[end] != values[start]:
            if end - start > best[1] - best[0]:
                best = (start, end)
            start = end
    return dict(start_step=best[0], end_step_exclusive=best[1], length=best[1] - best[0])


def summarize_trace(trace):
    """Use actual recorded states; no speculative inference about intentions."""
    actions = np.asarray(trace["actions"])
    positions = np.asarray(trace["positions_before"])
    inventory = np.asarray(trace["inventory_before"])
    assert len(actions) == len(positions) == len(inventory) == len(trace["task_rewards"])
    summaries = []
    for role in (0, 1):
        events = [e for e in trace["events"] if e["role"] == role and e["event"] != "stay"]
        totals = {}
        for event in events:
            totals[event["event"]] = totals.get(event["event"], 0) + event["count"]
        stationary = longest_equal_run([tuple(x) for x in positions[:, role]])
        fixed = longest_equal_run([(tuple(p), int(a), int(i))
                                  for p, a, i in zip(positions[:, role], actions[:, role], inventory[:, role])])
        index = fixed["start_step"]
        fixed.update(position=positions[index, role].tolist(), action=ACTIONS[actions[index, role]],
                     inventory=INVENTORY.get(int(inventory[index, role]), str(inventory[index, role])),
                     non_stay_events=[e for e in events if fixed["start_step"] <= e["step"] < fixed["end_step_exclusive"]])
        cycling = {}
        for item in ("onion", "dish", "soup"):
            pair = {f"pickup_{item}_from_X", f"put_{item}_on_X"}
            selected = [e for e in events if e["event"] in pair]
            consecutive_alternations = sum(
                a["event"] != b["event"] and
                np.array_equal(positions[a["step"], role], positions[b["step"], role])
                for a, b in zip(selected, selected[1:]))
            cycling[item] = dict(counter_events=len(selected),
                                 alternating_pick_put_events_from_same_position=int(consecutive_alternations))
        summaries.append(dict(logical_role=role, event_counts=totals,
                              longest_position_run=stationary,
                              longest_fixed_position_action_inventory_run=fixed,
                              repeated_counter_interaction=cycling))
    return dict(task_return=float(sum(trace["task_rewards"])), horizon=len(actions), roles=summaries)


def summarize_condition(condition):
    placements = []
    for player in (0, 1):
        placement = condition["placements"][f"role0_player{player}"]
        returns = np.asarray(placement["task_returns"], dtype=float)
        assert returns.size == placement["episodes"] and np.isfinite(returns).all()
        assert placement["all_complete_episodes"] and placement["all_finite"]
        assert abs(float(returns.mean()) - placement["task_return_mean"]) < 1e-5
        assert int((returns >= 20).sum()) == placement["successful_episodes"]
        assert np.all(returns % 20 == 0)
        delivery_mean = sum(r["event_counts_per_episode"]["delivery"] for r in placement["roles"])
        assert abs(delivery_mean * 20 - returns.mean()) < 1e-3
        result = dict(role0_physical_player=player, episodes=len(returns),
                      task_return_mean=float(returns.mean()), successful_episodes=int((returns >= 20).sum()),
                      success_rate=float((returns >= 20).mean()),
                      unique_returns=np.unique(returns).tolist(), roles=placement["roles"])
        failure = placement.get("first_failed_episode")
        if failure:
            episode = failure["episode_index"]
            assert returns[episode] == failure["task_return"] == 0
            result["first_failure"] = dict(episode_index=episode, **summarize_trace(failure["trace"]))
        placements.append(result)
    return dict(task_return_mean=float(np.mean([p["task_return_mean"] for p in placements])),
                successful_episodes=sum(p["successful_episodes"] for p in placements),
                episodes=sum(p["episodes"] for p in placements), placements=placements)


def average_roles(condition):
    result = []
    for role in (0, 1):
        values = [p["roles"][role] for p in condition["placements"]]
        events = {name: float(np.mean([v["event_counts_per_episode"][name] for v in values]))
                  for name in values[0]["event_counts_per_episode"]}
        result.append(dict(logical_role=role, event_counts_per_episode=events,
                           movement_count_per_episode=float(np.mean([v["movement_count_per_episode"] for v in values])),
                           blocked_move_count_per_episode=float(np.mean([v["blocked_move_count_per_episode"] for v in values])),
                           longest_stationary_run_max=max(v["longest_stationary_run_max"] for v in values),
                           longest_stay_run_max=max(v["longest_stay_run_max"] for v in values)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT / "outputs/hsp_population_20261209/selected/selected_pool.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/hsp_teammate_check_20261210")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_draws < 100:
        raise ValueError("At least 100 bootstrap draws required")
    args.output.resolve().relative_to(ROOT)
    pool = json.loads(args.pool.read_text())
    assert pool["count"] == len(pool["teammates"])
    teammates, csv_rows, artifacts = [], [], []
    for teammate in pool["teammates"]:
        seed = teammate["seed"]
        for path_key, hash_key in (("model_path", "payload_sha256"), ("metadata_path", "metadata_sha256")):
            actual = sha256(teammate[path_key])
            assert actual == teammate[hash_key], f"Hash mismatch: {teammate[path_key]}"
            artifacts.append(dict(seed=seed, path=teammate[path_key], sha256=actual, verified=True))
        evaluation = json.loads(Path(teammate["evaluation_path"]).read_text())
        assert evaluation["shared_reward_counted_once"] and evaluation["movement_excludes_terminal_reset"]
        assert evaluation["all_arrays_on_gpu"]
        for export in evaluation["exports"]:
            assert sha256(export["path"]) == export["payload_sha256"]
        assert evaluation["exports"][0]["payload_sha256"] == teammate["payload_sha256"]
        conditions = {name: summarize_condition(evaluation["conditions"][name]) for name in CONDITIONS}
        for name in CONDITIONS:
            assert abs(conditions[name]["task_return_mean"] - teammate["quality"][name]["task_return_mean"]) < 1e-5
        returns = {name: [evaluation["conditions"][name]["placements"][f"role0_player{p}"]["task_returns"]
                          for p in (0, 1)] for name in CONDITIONS}
        comparisons = {control: paired_contrast(returns["learned_stochastic"], returns[control],
                                                np.random.default_rng(20261210 + 101 * seed + i), args.bootstrap_draws)
                       for i, control in enumerate(("role0_random", "role0_stay"))}
        flags = []
        for control, comparison in comparisons.items():
            if comparison["ci95"][0] <= 0:
                flags.append(f"no_clear_positive_mean_contribution_vs_{control}")
            if comparison["ci95"][1] < 0:
                flags.append(f"negative_mean_contribution_vs_{control}")
            for p in comparison["placements"]:
                if p["ci95"][1] < 0:
                    flags.append(f"negative_contribution_vs_{control}_placement{p['role0_physical_player']}")
        greedy = conditions["learned_greedy"]
        failed_placements = [p["role0_physical_player"] for p in greedy["placements"] if p["successful_episodes"] == 0]
        if len(failed_placements) == 2:
            flags.append("greedy_zero_both_placements")
        elif failed_placements:
            flags.append("greedy_zero_one_placement")
        learned = conditions["learned_stochastic"]
        if learned["successful_episodes"] < learned["episodes"]:
            flags.append("stochastic_zero_return_episodes_observed")
        roles = average_roles(learned)
        r0 = roles[0]["event_counts_per_episode"]
        cycling = {item: dict(counter_pickups=r0[f"pickup_{item}_from_X"],
                             counter_puts=r0[f"put_{item}_on_X"])
                   for item in ("onion", "dish", "soup")}
        entry = dict(seed=seed, evaluation_seed=evaluation["seed"], evaluation_path=teammate["evaluation_path"],
                     evaluation_sha256=sha256(teammate["evaluation_path"]), conditions=conditions,
                     contribution_comparisons=comparisons, stochastic_roles=roles,
                     role0_counter_interactions=cycling, flags=flags)
        teammates.append(entry)
        row = dict(seed=seed)
        for name, value in conditions.items():
            row[f"{name}_mean"] = value["task_return_mean"]
            row[f"{name}_successes"] = value["successful_episodes"]
            row[f"{name}_episodes"] = value["episodes"]
            for p in value["placements"]:
                row[f"{name}_player{p['role0_physical_player']}_mean"] = p["task_return_mean"]
                row[f"{name}_player{p['role0_physical_player']}_successes"] = p["successful_episodes"]
        for control, comparison in comparisons.items():
            row[f"delta_vs_{control}"] = comparison["mean_difference"]
            row[f"delta_vs_{control}_ci95_lower"], row[f"delta_vs_{control}_ci95_upper"] = comparison["ci95"]
        row["flags"] = ";".join(flags)
        csv_rows.append(row)
    summary = dict(selected_teammates=len(teammates), verified_selected_artifact_files=len(artifacts),
                   learned_stochastic_successes=sum(t["conditions"]["learned_stochastic"]["successful_episodes"] for t in teammates),
                   learned_stochastic_episodes=sum(t["conditions"]["learned_stochastic"]["episodes"] for t in teammates),
                   greedy_zero_both_placements=[t["seed"] for t in teammates if "greedy_zero_both_placements" in t["flags"]],
                   greedy_zero_one_placement=[t["seed"] for t in teammates if "greedy_zero_one_placement" in t["flags"]],
                   no_clear_positive_contribution_vs_random=[t["seed"] for t in teammates if "no_clear_positive_mean_contribution_vs_role0_random" in t["flags"]])
    report = dict(format="hsp_saved_behavior_audit_v1", source_pool=str(args.pool.resolve()),
                  source_pool_sha256=sha256(args.pool), bootstrap_draws=args.bootstrap_draws,
                  bootstrap_method="Paired episodes within each physical placement; equal placement weights; percentile 95% intervals.",
                  limitations=[
                      "Existing GPU evaluation data only; this audit imports no game/trainer/JAX and starts no GPU job.",
                      "Controls and learned policies share per-placement, per-episode RNG key streams in hsp_gpu/evaluation.py.",
                      "Confidence intervals reflect action-sampling uncertainty for fixed trained policies, not variation across training seeds.",
                      "Intervals are exploratory and unadjusted for the multiple seeds, controls and placements inspected.",
                      "Greedy fixed-layout episodes are repeated deterministic diagnostics, not independent trials; no inferential CI is assigned.",
                      "Pair success is not proof of role-0 contribution; controls test role 0 only with its own trained role 1.",
                      "A supplier need not deliver soup personally. Stationarity and counter interactions alone do not establish invalidity.",
                      "Counter alternation traces describe repeated events at the same player position; orientation and object identity are not logged.",
                      "Trace position-run lengths count recorded pre-action frames; the final transition is not inferred from a missing next frame.",
                      "No unseen-partner generalization, convergence, original-CPU HSP parity, or formal strategy clustering is established here."],
                  summary=summary, verified_artifacts=artifacts, teammates=teammates)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "behavior_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with (args.output / "behavior_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, indent=2))
    for teammate in teammates:
        if any("contribution" in flag for flag in teammate["flags"]):
            print("CONTRIBUTION", teammate["seed"], json.dumps(teammate["contribution_comparisons"]))


if __name__ == "__main__":
    main()
