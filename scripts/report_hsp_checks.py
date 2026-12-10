"""Plot saved HSP diagnostics and summarize a fully validated crossplay matrix.

This script uses CPU statistics only and does not import JAX or simulate games.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/hsp/matplotlib")
os.environ["XDG_CACHE_HOME"] = str(ROOT / ".cache/hsp")

import numpy as np
from scripts.evaluate_hsp_crossplay import collect_saved, digest, read_json


def matrix_summary(returns, successes, seeds):
    returns, successes = np.asarray(returns, float), np.asarray(successes, float)
    diagonal = np.diag(returns)
    if returns.shape != (len(seeds), len(seeds)) or successes.shape != returns.shape:
        raise ValueError("Matrix/seed dimensions disagree")
    if not np.isfinite(returns).all() or not np.isfinite(successes).all():
        raise ValueError("Nonfinite matrix")
    if np.any(diagonal <= 0):
        raise ValueError("Positive diagonal required for retention ratios")
    off = ~np.eye(len(seeds), dtype=bool)
    column_retention = returns / diagonal[None, :]
    row_retention = returns / diagonal[:, None]
    # A descriptive follow-up threshold, not a statistical or validity test.
    priority = off & (column_retention < 0.8) & (diagonal[None, :] - returns >= 20)
    return dict(
        diagonal_mean_return=float(diagonal.mean()),
        off_diagonal_mean_return=float(returns[off].mean()),
        diagonal_mean_success=float(np.diag(successes).mean()),
        off_diagonal_mean_success=float(successes[off].mean()),
        off_diagonal_cells=int(off.sum()),
        off_diagonal_zero_return_cells=int((off & (returns == 0)).sum()),
        off_diagonal_all_success_cells=int((off & (successes == 1)).sum()),
        priority_retest_cells=int(priority.sum()),
        priority_rule="Column retention < 0.8 AND decline >= 20 task points; descriptive, not significance.",
        column_retention=column_retention.tolist(), row_retention=row_retention.tolist(),
        by_teammate=[dict(seed=seed, original_pair_return=float(diagonal[i]),
                         mean_other_partner_return=float(returns[i, off[i]].mean()),
                         mean_other_partner_success=float(successes[i, off[i]].mean()),
                         zero_return_partner_count=int((returns[i, off[i]] == 0).sum()),
                         best_in_this_set_return=float(returns[i].max()),
                         best_in_this_set_partner=int(seeds[int(returns[i].argmax())]))
                     for i, seed in enumerate(seeds)],
        by_partner=[dict(seed=seed, original_pair_return=float(diagonal[j]),
                        mean_other_teammate_return=float(returns[off[:, j], j].mean()),
                        mean_other_teammate_success=float(successes[off[:, j], j].mean()),
                        priority_retest_count=int(priority[:, j].sum()))
                    for j, seed in enumerate(seeds)],
        priority_pairs=[dict(teammate=int(seeds[i]), partner=int(seeds[j]),
                             task_return=float(returns[i, j]),
                             partner_original_return=float(diagonal[j]),
                             retained_fraction=float(column_retention[i, j]))
                        for i, j in zip(*np.nonzero(priority))])


def plot_all(audit, crossplay, summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#faf8ff"})
    teammates = audit["teammates"]
    seeds = [t["seed"] for t in teammates]
    x = np.arange(len(seeds))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained")
    for offset, condition, color, label in [(-0.25, "learned_stochastic", "#6b35a3", "Learned pair"),
                                           (0, "role0_random", "#ad87ce", "Replace teammate with random"),
                                           (0.25, "role0_stay", "#ded1ed", "Replace teammate with stay")]:
        values = [t["conditions"][condition]["task_return_mean"] for t in teammates]
        axes[0].bar(x + offset, values, 0.25, color=color, label=label)
    axes[0].set(ylabel="Mean shared task return", title="Contribution with each teammate's own co-trained partner")
    axes[0].legend(fontsize=9, ncol=3)
    contrasts = [t["contribution_comparisons"]["role0_random"] for t in teammates]
    means = np.array([c["mean_difference"] for c in contrasts])
    intervals = np.array([c["ci95"] for c in contrasts])
    axes[1].errorbar(x, means, yerr=np.stack([means-intervals[:, 0], intervals[:, 1]-means]),
                     fmt="o", color="#6b35a3", capsize=4)
    axes[1].axhline(0, color="#777777", lw=1)
    axes[1].set(ylabel="Learned minus random return", xlabel="Selected teammate seed",
                title="Paired bootstrap 95% intervals; exploratory, unadjusted; 100 episodes per placement")
    for axis in axes:
        axis.set_xticks(x, seeds)
    fig.savefig(output / "contribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    matrices = crossplay["matrices"]
    panels = [(matrices["task_return_mean"], "Mean task return", "Purples", 0, None),
              (matrices["delivery_success_rate"], "Fraction delivering at least one soup", "Purples", 0, 1),
              (summary["column_retention"], "Return / column partner's own-pair return", "Purples", 0, None)]
    fig, axes = plt.subplots(1, 3, figsize=(19, 6), layout="constrained")
    for axis, (data, title, cmap, lower, upper) in zip(axes, panels):
        im = axis.imshow(data, cmap=cmap, vmin=lower, vmax=upper, interpolation="nearest")
        axis.scatter(x, x, marker="s", s=75, facecolors="none", edgecolors="#333333", linewidths=0.7)
        axis.set(xticks=x, xticklabels=seeds, yticks=x, yticklabels=seeds,
                 xlabel="Co-trained response partner seed (role 1)",
                 ylabel="Selected biased teammate seed (role 0)", title=title)
        axis.tick_params(labelsize=8)
        fig.colorbar(im, ax=axis, shrink=0.75)
    fig.suptitle("HSP crossplay diagnostic: 16 stochastic episodes per placement; two placements; 400 steps\n"
                 "Outlined cells are original pairs. Columns are frozen co-trained partners, not verified best responses.", fontsize=13)
    fig.savefig(output / "crossplay.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    data0 = np.asarray(crossplay["placement_matrices"]["role0_player0"]["task_return_mean"])
    data1 = np.asarray(crossplay["placement_matrices"]["role0_player1"]["task_return_mean"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    for placement, (axis, data) in enumerate(zip(axes, [data0, data1])):
        im = axis.imshow(data, cmap="Purples", vmin=0, vmax=max(data0.max(), data1.max()))
        axis.set(xticks=x, xticklabels=seeds, yticks=x, yticklabels=seeds,
                 xlabel="Co-trained response partner seed", ylabel="Biased teammate seed",
                 title=f"Teammate in physical position {placement}")
        axis.tick_params(labelsize=8)
        fig.colorbar(im, ax=axis, shrink=0.8, label="Mean task return")
    fig.savefig(output / "crossplay_placements.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    training_path = output / "training_audit.json"
    if training_path.is_file():
        training = read_json(training_path)
        fig, axes = plt.subplots(3, 6, figsize=(17, 8), sharex=True, sharey=True, layout="constrained")
        for axis, candidate in zip(axes.flat, training["candidates"]):
            windows = candidate["one_million_step_windows"]
            axis.plot([w["upper_step_inclusive"] / 1e6 for w in windows],
                      [w["episode_weighted_task_return"] for w in windows],
                      color="#6b35a3", marker=".")
            axis.set_title(f"Seed {candidate['seed']}")
            axis.set_ylim(bottom=0)
        fig.supxlabel("Joint environment transitions (millions)")
        fig.supylabel("Training episode mean task return")
        fig.suptitle("1M-step windows, weighted by completed episodes; changing policies, not convergence tests\n"
                     "Seeds 7 and 8 have incomplete early logs; final 1M windows are complete for all selected candidates.")
        fig.savefig(output / "training_windows.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_dir", type=Path)
    args = parser.parse_args()
    output = args.check_dir.resolve()
    output.relative_to(ROOT / "outputs")
    audit = read_json(output / "behavior_audit.json")
    run_dir = output / "crossplay"
    protocol, crossplay = read_json(run_dir / "protocol.json"), read_json(run_dir / "crossplay.json")
    if crossplay["status"] != "complete" or crossplay["protocol_sha256"] != digest(protocol):
        raise ValueError("Incomplete or mismatched crossplay")
    cells = collect_saved(run_dir, protocol)
    seeds = protocol["selected_seeds"]
    if len(cells) != len(seeds)**2 or crossplay["row_seeds"] != seeds or crossplay["column_seeds"] != seeds:
        raise ValueError("Missing or misordered crossplay cells")
    for metric, matrix in crossplay["matrices"].items():
        if matrix != [[cells[row, col][metric] for col in seeds] for row in seeds]:
            raise ValueError("Crossplay report differs from saved cells")
    summary = matrix_summary(crossplay["matrices"]["task_return_mean"],
                             crossplay["matrices"]["delivery_success_rate"], seeds)
    summary["episodes"] = crossplay["evaluated_episodes"]
    summary["protocol_sha256"] = digest(protocol)
    summary["all_diagonals_match_original"] = crossplay["all_diagonals_match_original"]
    summary["limitations"] = ["Single fixed set of policies; initial screen, not convergence or generalization proof.",
                              "Original diagonal episodes replay previous measurements and are not new independent samples.",
                              "Off-diagonal cells share policies and random streams; aggregate cells are not independent trials.",
                              "Best in this set is not a trained or verified best response."]
    (output / "crossplay_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot_all(audit, crossplay, summary, output)
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ("column_retention", "row_retention", "priority_pairs")}, indent=2))


if __name__ == "__main__":
    main()
