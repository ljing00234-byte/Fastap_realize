"""Plot HSP training logs without importing JAX, a trainer, or a game engine.

Multiple inputs may be consecutive pilot/resume segments of the same run. Later
inputs win for duplicate cumulative updates. No-completion episode statistics
remain missing: the trainer's placeholder zero is never plotted as a score.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_KEYS = ("implementation", "hsp_source_commit", "stage", "layout", "horizon",
               "seed", "agent", "ppo", "hidden_weights")


def project_path(path):
    path = Path(path).resolve()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError(f"Path must remain inside the project: {path}")
    return path


def read_records(run_dirs):
    """Read cumulative update logs, checking run identity when configs exist."""
    updates, warnings, duplicates = {}, [], []
    reference_config = None
    raw_count = 0
    for directory in run_dirs:
        directory = project_path(directory)
        config_path = directory / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())["configuration"]
            identity = {key: config.get(key) for key in CONFIG_KEYS}
            if reference_config is not None and identity != reference_config:
                raise ValueError(f"Incompatible run configurations: {directory}")
            reference_config = identity
        else:
            warnings.append(f"No config.json; run identity could not be checked: {directory}")
        lines = (directory / "metrics.jsonl").read_text().splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and not line.endswith("\n"):
                    warnings.append(f"Ignored unfinished final log line: {directory}")
                    continue
                raise
            update, steps = row["update"], row["environment_steps"]
            if (type(update) is not int or type(steps) is not int or update < 1
                    or steps < 1 or not isinstance(row["metrics"], dict)):
                raise ValueError(f"Invalid update counters or metrics in {directory}")
            if update in updates:
                if updates[update]["environment_steps"] != steps:
                    raise ValueError(f"Update {update} has inconsistent environment step counts")
                duplicates.append(update)
            raw_count += 1
            updates[update] = dict(row, source_run=str(directory))
    rows = [updates[update] for update in sorted(updates)]
    if not rows:
        raise ValueError("No complete training metric records were found")
    if any(right["environment_steps"] <= left["environment_steps"]
           for left, right in zip(rows, rows[1:])):
        raise ValueError("Environment steps must increase with cumulative updates")
    return rows, {"raw_records": raw_count, "unique_records": len(rows),
                  "duplicate_updates": duplicates, "warnings": warnings,
                  "configuration": reference_config}


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def episode_observations(rows):
    """Return (completion count, score), with absent episodes represented by None."""
    observations = []
    for row in rows:
        metrics = row["metrics"]
        count = number(metrics.get("completed_episodes"))
        score = number(metrics.get("completed_episode_task_return_mean"))
        observations.append((count or 0, score if count and count > 0 else None))
    return observations


def weighted_episode_mean(observations):
    available = [(count, score) for count, score in observations if count > 0 and score is not None]
    count = sum(count for count, _ in available)
    return sum(count * score for count, score in available) / count if count else None


def summarize(rows, provenance, window):
    observations = episode_observations(rows)
    positive_steps = [row["environment_steps"] for row in rows
                      if (number(row["metrics"].get("task_reward_mean")) or 0) > 0]
    episode_scores = [score for _, score in observations if score is not None]
    tail_means = {}
    for name in ("training_reward_mean", "hidden_event_reward_mean", "dense_reward_mean",
                 "task_component_mean", "entropy", "policy_loss", "value_loss"):
        roles = []
        for role in range(2):
            values = [number(row["metrics"].get(name, [None, None])[role]) for row in rows[-window:]]
            values = [value for value in values if value is not None]
            roles.append(sum(values) / len(values) if values else None)
        tail_means[name] = roles
    return {
        **provenance, "source_runs": list(dict.fromkeys(row["source_run"] for row in rows)),
        "first_update": rows[0]["update"], "last_update": rows[-1]["update"],
        "first_environment_steps": rows[0]["environment_steps"],
        "last_environment_steps": rows[-1]["environment_steps"],
        "completed_episodes_in_logged_updates": sum(count for count, _ in observations),
        "updates_without_completed_episodes": sum(count <= 0 for count, _ in observations),
        "completed_episode_task_return_mean": weighted_episode_mean(observations),
        "max_update_mean_completed_episode_task_return": max(episode_scores) if episode_scores else None,
        "first_positive_task_reward_environment_steps": min(positive_steps) if positive_steps else None,
        "last_n_updates_requested": window, "last_n_updates_available": min(window, len(rows)),
        "last_n_completed_episode_task_return_mean": weighted_episode_mean(observations[-window:]),
        "last_n_per_role_metric_means": tail_means,
        "interpretation": "Shared task reward is counted once. Episode means are weighted by completed episodes. "
                          "No completed episodes means missing, not zero. Per-role rewards use their own training objectives. "
                          "Smoothed training curves do not establish convergence or held-out partner functionality.",
        "convergence_verified": False,
    }


def plot(rows, output, window):
    # Explicit project-local plotting caches, including when invoked unsourced.
    cache = ROOT / ".cache/hsp"
    os.environ["XDG_CACHE_HOME"] = str(cache)
    os.environ["MPLCONFIGDIR"] = str(cache / "matplotlib")
    (cache / "matplotlib").mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    steps = np.asarray([row["environment_steps"] for row in rows])
    observations = episode_observations(rows)
    scores = np.asarray([np.nan if score is None else score for _, score in observations])
    smooth = [weighted_episode_mean(observations[max(0, i + 1 - window):i + 1])
              if observations[i][1] is not None else None for i in range(len(rows))]
    smooth = np.asarray([np.nan if value is None else value for value in smooth])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    fig.suptitle("HSP S1 candidate: training diagnostics", fontsize=16)
    ax = axes[0, 0]
    ax.plot(steps, scores, color="#B9A2D9", alpha=.7, linewidth=1, label="Update mean")
    ax.plot(steps, smooth, color="#6332A0", linewidth=2, label=f"Episode-weighted mean, last {window} updates")
    if not np.isfinite(scores).any():
        ax.text(.5, .5, "No completed episodes in these logs\nTask-return observations are missing",
                ha="center", va="center", transform=ax.transAxes)
    ax.set(title="Shared task return: completed episodes", ylabel="Return / episode")
    ax.legend(fontsize=8)

    def series(name, role):
        return np.asarray([number(row["metrics"].get(name, [None, None])[role]) for row in rows], dtype=float)

    colors = {"training_reward_mean": "#6332A0", "hidden_event_reward_mean": "#C87531",
              "dense_reward_mean": "#1F8F9A", "task_component_mean": "#518545"}
    labels = {"training_reward_mean": "Total training reward", "hidden_event_reward_mean": "Hidden events",
              "dense_reward_mean": "Dense shaping", "task_component_mean": "Weighted task reward"}
    for role in range(2):
        ax = axes[0, role + 1]
        for name, color in colors.items():
            ax.plot(steps, series(name, role), color=color, linewidth=1, label=labels[name])
        ax.set(title=f"Role {role}: {'biased' if role == 0 else 'adaptive'} reward", ylabel="Mean reward / step")
        ax.legend(fontsize=8)
    for ax, name, title, ylabel in zip(axes[1], ("entropy", "policy_loss", "value_loss"),
                                      ("Policy entropy", "PPO policy loss", "PPO value loss"),
                                      ("Nats", "Loss", "Loss")):
        for role, color in enumerate(("#6332A0", "#1F8F9A")):
            ax.plot(steps, series(name, role), color=color, linewidth=1, label=f"Role {role}")
        ax.set(title=title, ylabel=ylabel)
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel("Joint environment steps")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.grid(alpha=.2)
    fig.supxlabel("Training diagnostics only; no claim of convergence or generalization", fontsize=10)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=25, help="Number of updates in the trailing summary")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    output = project_path(args.output_dir)
    rows, provenance = read_records(args.run_dirs)
    output.mkdir(parents=True, exist_ok=True)
    report = summarize(rows, provenance, args.window)
    plot_path = output / "learning_curves.png"
    plot(rows, plot_path, args.window)
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"plot": str(plot_path), "summary": str(summary_path), "records": len(rows)}))


if __name__ == "__main__":
    main()
