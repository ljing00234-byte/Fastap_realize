#!/usr/bin/env python3
"""Audit stored JaxAHT BRDiv arrays; no environment simulation or policy updates.

Run after sourcing scripts/jaxaht-env.sh, with CUDA_VISIBLE_DEVICES='' and
JAX_PLATFORMS=cpu. Orbax restores to NumPy; matplotlib only renders saved data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jaxaht_integration.functionality import restore_fields


def audit(source: Path, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source, output = source.resolve(), output.resolve()
    if ROOT not in output.parents:
        raise ValueError("Audit output must remain under the project directory")
    config = json.loads((source / "config.json").read_text())
    algorithm = config["config"]["algorithm"]
    k = int(algorithm["PARTNER_POP_SIZE"])
    metrics = restore_fields(source / "saved_train_run", ["metrics"])["metrics"]
    if metrics["pg_loss_conf_agent"].shape[0] != 1:
        raise ValueError("This audit expects the single-seed run")
    metrics = {key: {a: b[0] for a, b in value.items()} if isinstance(value, dict)
               else value[0] for key, value in metrics.items()}
    n = len(metrics["update_steps"])
    per_update = int(algorithm["NUM_ENVS"] * algorithm["ROLLOUT_LENGTH"])
    interval = n // max(1, int(algorithm["NUM_CHECKPOINTS"]) - 1)
    indices = sorted(set(range(0, n, interval)) | {n - 1})
    evaluations = metrics["eval_ep_last_info"]
    base = evaluations["base_return"].reshape(n, k, k)
    shaped = evaluations["returned_episode_returns"].reshape(n, k, k) - base
    offdiag = ~np.eye(k, dtype=bool)
    records = []
    for idx in indices:
        records.append({
            "update": idx + 1,
            "environment_steps": (idx + 1) * per_update,
            "self_pair_base_return": np.diag(base[idx]).tolist(),
            "self_pair_shaping_return_per_player_mean": np.diag(shaped[idx]).tolist(),
            "self_pair_total_return_per_player_mean": np.diag(base[idx] + shaped[idx]).tolist(),
            "mean_sp_base_return": float(np.diag(base[idx]).mean()),
            "mean_xp_base_return": float(base[idx][offdiag].mean()),
            "mean_sp_shaping_return": float(np.diag(shaped[idx]).mean()),
            "mean_xp_shaping_return": float(shaped[idx][offdiag].mean()),
            "base_return_matrix_conf_rows_br_columns": base[idx].tolist(),
            "shaping_return_matrix_conf_rows_br_columns": shaped[idx].tolist(),
        })
    change_indices = 1 + np.flatnonzero(np.any(np.diff(base, axis=0) != 0, axis=(1, 2)))
    assert set(change_indices).issubset(indices), "Evaluation changed between scheduled evaluations"
    assert np.allclose(shaped, np.maximum(shaped, 0), atol=1e-4)
    scalar_losses = [key for key, value in metrics.items()
                     if not isinstance(value, dict) and value.shape == (n, k)]
    loss_summary = {}
    for key in scalar_losses:
        value = metrics[key]
        loss_summary[key] = {
            "finite": bool(np.isfinite(value).all()),
            "first100": value[:100].mean(axis=0).tolist(),
            "last100": value[-100:].mean(axis=0).tolist(),
            "last1000": value[-1000:].mean(axis=0).tolist(),
            "zero_reported_updates_by_member": (value == 0).sum(axis=0).tolist(),
            "last1000_min": value[-1000:].min(axis=0).tolist(),
            "last1000_max": value[-1000:].max(axis=0).tolist(),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "learning_evaluations.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "environment_steps", "conf", "br", "base_return",
                         "shaping_return_mean_per_player", "total_return_mean_per_player"])
        for idx in indices:
            for conf in range(k):
                for br in range(k):
                    writer.writerow([idx + 1, (idx + 1) * per_update, conf, br,
                                     base[idx, conf, br], shaped[idx, conf, br],
                                     base[idx, conf, br] + shaped[idx, conf, br]])
    with (output / "learning_optimization.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "environment_steps", "member", *scalar_losses])
        for idx in range(n):
            for member in range(k):
                writer.writerow([idx + 1, (idx + 1) * per_update, member,
                                 *(metrics[key][idx, member] for key in scalar_losses)])

    summary = {
        "source": str(source), "upstream_commit": config["upstream_commit"],
        "source_config_sha256": hashlib.sha256((source / "config.json").read_bytes()).hexdigest(),
        "training_seed": int(algorithm["TRAIN_SEED"]), "population_size": k,
        "updates": n, "environment_steps": n * per_update,
        "evaluation_episodes_per_pair": int(algorithm["NUM_EVAL_EPISODES"]),
        "evaluations": records, "optimization": loss_summary,
        "final_best_tested_br_for_each_conf": base[-1].argmax(axis=1).tolist(),
        "final_best_tested_br_returns": base[-1].max(axis=1).tolist(),
        "final_best_tested_conf_for_each_br": base[-1].argmax(axis=0).tolist(),
        "final_best_tested_conf_returns": base[-1].max(axis=0).tolist(),
        "notes": [
            "No training, policy updates, environment simulation, or GPU use.",
            "Only six genuine evaluation times exist. Other update records repeat the last evaluation.",
            "Evaluation uses 20 stochastic episodes and different random keys at each evaluation; no episode-level variance is retained.",
            "The final two evaluation times are one PPO update apart; a score jump there is not evidence of sudden learning.",
            "base_return is shared unshaped team return; do not sum the two players' returns.",
            "Shaping return is returned_episode_returns minus base_return, averaged over the two players. shaped_reward is a last-step reward, not an episode sum.",
            "Training rollout scalar rewards mix self-pair and cross-pair experience; they are not cooperation learning curves.",
            "Reported entropy/actor/value losses average over minibatches with zeros for members absent from a minibatch; entropy is not the true mean entropy over visited states.",
            "Policy-gradient losses combine SP and XP and cannot establish the separate diversity-gradient magnitude, sign, or dominance.",
            "Low critic loss can reflect fitting low returns, not learning cooperation.",
            "Neither convergence nor a causal failure mechanism is established by these saved metrics alone.",
        ],
    }
    (output / "learning_audit.json").write_text(json.dumps(summary, indent=2) + "\n")

    colors = plt.cm.tab10(np.arange(k))
    x = np.array([(i + 1) * per_update / 1e6 for i in indices])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for member in range(k):
        axes[0, 0].plot(x, base[indices, member, member], "o-", color=colors[member], label=str(member))
        axes[0, 1].plot(x, shaped[indices, member, member], "o-", color=colors[member], label=str(member))
    axes[0, 0].set(title="Native matched-pair task return (six evaluations)", ylabel="Unshaped team return")
    axes[0, 1].set(title="Native matched-pair shaping return", ylabel="Episode shaping return, mean per player")
    axes[0, 0].legend(title="Pair", ncol=4, fontsize=8)
    for field, label, style in [
        ("mean_sp_base_return", "Matched pairs: task", "o-"),
        ("mean_xp_base_return", "Cross pairs: task", "o--"),
        ("mean_sp_shaping_return", "Matched pairs: shaping", "s-"),
        ("mean_xp_shaping_return", "Cross pairs: shaping", "s--"),
    ]:
        axes[1, 0].plot(x, [r[field] for r in records], style, label=label)
    axes[1, 0].set(title="Task and shaping return: SP vs XP", ylabel="Episode return")
    axes[1, 0].legend(fontsize=8)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.set_xlabel("Environment steps (millions)")
        ax.grid(alpha=.15)
    image = axes[1, 1].imshow(base[-1], cmap="Purples", vmin=0)
    axes[1, 1].set(title="Final native 8 x 8 task-return matrix", xlabel="Trained BR", ylabel="Confederate")
    for i in range(k):
        for j in range(k):
            axes[1, 1].text(j, i, f"{base[-1, i, j]:g}", ha="center", va="center",
                            color="white" if base[-1, i, j] > base[-1].max() * .6 else "black", fontsize=9)
    fig.colorbar(image, ax=axes[1, 1], shrink=.8)
    fig.suptitle("Official JaxAHT BRDiv | K=8, seed=7 | saved training data only\n"
                 "20 episodes / pair / evaluation; last two points are 1 update apart; no confidence intervals retained", fontsize=12)
    for ext in ("png", "svg"):
        fig.savefig(output / f"learning_curves.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(13, 11), constrained_layout=True)
    for col, role in enumerate(("conf", "br")):
        for row, stem in enumerate(("entropy", "pg_loss", "value_loss")):
            key = f"{stem}_{role}" if stem == "entropy" else f"{stem}_{role}_agent"
            data = metrics[key]
            starts = range(0, n, 100)
            block_x = np.array([(s + min(s + 100, n) + 1) / 2 * per_update / 1e6 for s in starts])
            block_y = np.stack([data[s:s + 100].mean(axis=0) for s in starts])
            for member in range(k):
                axes[row, col].plot(block_x, block_y[:, member], color=colors[member], linewidth=1, label=str(member))
            axes[row, col].set(title=f"{role.upper()}: {stem} (100-update means)", xlabel="Environment steps (millions)")
            axes[row, col].grid(alpha=.15)
    axes[0, 0].legend(title="Member", ncol=4, fontsize=8)
    fig.suptitle("Reported PPO metrics, not separately measured SP/XP losses\n"
                 "All panels include zero-filled absent-member minibatches; entropy is not true state-conditioned entropy", fontsize=12)
    for ext in ("png", "svg"):
        fig.savefig(output / f"optimization_curves.{ext}", dpi=180)
    plt.close(fig)
    print(json.dumps({"output": str(output), "updates": n,
                      "genuine_evaluation_updates": [i + 1 for i in indices],
                      "final_sp_task": np.diag(base[-1]).tolist(),
                      "final_sp_shaping": np.diag(shaped[-1]).tolist(),
                      "final_best_tested_br_returns": base[-1].max(axis=1).tolist()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/jaxaht_full_seed7/brdiv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/jaxaht_brdiv_diagnosis_seed7_20261209")
    args = parser.parse_args()
    audit(args.source, args.output)
