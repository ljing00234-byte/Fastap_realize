"""Export measured BRDiv learning curves and cross-play as standalone PNG/PDF."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if ROOT / "outputs" not in run.parents:
        raise ValueError("Use a project outputs/ run")
    cache = ROOT / ".cache/nest/matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    records = [json.loads(line) for line in (run / "training.jsonl").read_text().splitlines() if line.strip()]
    evaluation = json.loads((run / "evaluation.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    config = json.loads((run / "config.json").read_text())
    x = np.array([r["environment_steps"] for r in records]) / 1e6
    matrix = np.asarray(evaluation["mean_returns"], dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
    for key, label, color in (("sp_episode_return", "Training SP", "#60378c"),
                               ("xp_episode_return", "Training XP", "#277e80")):
        y = [np.nan if r.get(key) is None else r[key] for r in records]
        axes[0].plot(x, y, label=label, color=color, linewidth=1.6)
    for i in range(matrix.shape[0]):
        axes[0].plot([r["environment_steps"] / 1e6 for r in validation],
                     [r["mean_returns"][i][i] for r in validation], linestyle="none",
                     marker=("o", "s", "^", "D")[i % 4], markersize=4, label=f"Validation ({i},{i})")
    axes[0].set(xlabel="Actual environment transitions (million)", ylabel="Sparse team return",
                title="Learning and held-out episode seeds")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.15)
    axes[1].plot(x, [r["entropy"] for r in records], color="#60378c", label="Mean action entropy")
    axes[1].axhline(np.log(6), color="#999999", linewidth=0.8, linestyle=":")
    axes[1].set(xlabel="Actual environment transitions (million)", ylabel="Action entropy (nats)",
                title="Exploration and reward shaping")
    twin = axes[1].twinx()
    twin.plot(x, [r["shaping_weight"] for r in records], color="#277e80", linestyle="--", label="Shaping weight")
    twin.set_ylabel("Training shaping coefficient", color="#277e80")
    axes[1].legend(loc="upper left", fontsize=8)
    twin.legend(loc="upper right", fontsize=8)
    im = axes[2].imshow(matrix, cmap="Purples", vmin=0, vmax=max(1, float(matrix.max())))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[2].text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center",
                         color="white" if matrix[i,j] > matrix.max() * 0.6 else "#30213f")
    axes[2].set(xticks=range(matrix.shape[1]), yticks=range(matrix.shape[0]),
                xlabel="Role-1 population member", ylabel="Role-0 population member",
                title=f"Reloaded policies: {evaluation['episodes_per_pair']} episodes/pair")
    fig.colorbar(im, ax=axes[2], label="Mean sparse team return", shrink=0.8)
    fig.suptitle(f"BRDiv objective / MAA2C · Counter Circuit · training seed {config['identity']['seed']}\n"
                 "Single-seed functionality pilot; not a convergence or generalization certificate", fontsize=11)
    destination = run / "figures"
    destination.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"pilot_results.{extension}", dpi=180)
    plt.close(fig)
    print(destination)


if __name__ == "__main__":
    main()
