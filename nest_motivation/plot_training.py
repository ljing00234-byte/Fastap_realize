"""Plot recorded NEST learning curves without importing JAX or using the GPU."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARTNERS = (1, 2, 3, 13, 15, 16)
COLORS = ("#482064", "#75429a", "#9671b2", "#62508c", "#9f477b", "#5c6b96")
STYLES = ("-", "--", "-.", ":")
MARKERS = ("o", "s", "^", "D", "v", "P")


def label(partner):
    return f"BR-S{partner // 4 + 1}V{partner % 4 + 1}" if partner < 16 else f"Shared-S{partner - 15}"


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)


def read_json(path, hashes, optional=False):
    if not path.exists() and optional:
        return None
    payload = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def read_jsonl(path, hashes, notes):
    if not path.exists():
        return []
    payload = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(payload).hexdigest()
    lines = payload.decode("utf-8").splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            if index == len(lines) - 1 and not payload.endswith(b"\n"):
                notes.append(f"Incomplete last record omitted: {path}")
            else:
                raise ValueError(f"Malformed record in {path}:{index + 1}") from None
    return records


def steps(record):
    value = record.get("environment_steps", record.get("steps"))
    return float(value) if finite(value) and value >= 0 else None


def unique_records(records):
    # A resumed job may rewrite a logged update. Keep its last recorded value.
    by_step = {steps(record): record for record in records if steps(record) is not None}
    return [by_step[key] for key in sorted(by_step)]


def training_cells(partner):
    return [partner] if partner < 16 else list(range((partner - 16) * 4, (partner - 16) * 4 + 3))


def validation_mean(record, partner):
    cells = record.get("validation", record.get("cells", {}))
    values = [cells.get(str(cell), cells.get(cell, {})).get("mean") for cell in training_cells(partner)]
    # Shared-partner validation is an equal-weight mean over ALL training cells.
    return sum(values) / len(values) if all(finite(value) for value in values) else None


def plotted_series(records, key):
    # NaN breaks lines at a missing/nonfinite recorded measurement. No smoothing,
    # resampling, extrapolation, or filling between absent seed runs is performed.
    return ([steps(record) / 1e6 for record in records],
            [float(record[key]) if finite(record.get(key)) else float("nan") for record in records])


def make_plots(run_dirs, output_dir, partners=DEFAULT_PARTNERS):
    output_dir = Path(output_dir).resolve()
    if (ROOT / "outputs").resolve() not in output_dir.parents:
        raise ValueError("Output directory must be inside this project's outputs/")
    if not partners or len(set(partners)) != len(partners) or any(p < 0 or p > 19 for p in partners):
        raise ValueError("Partners must be distinct IDs in 0..19")
    if not run_dirs:
        raise ValueError("At least one run directory is required")
    # Do this before importing matplotlib; never rely on its system-disk default.
    cache = ROOT / ".cache" / "nest" / "matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    hashes, notes, runs = {}, [], []
    for directory in run_dirs:
        directory = Path(directory).resolve()
        config = read_json(directory / "config.json", hashes)
        settings = config.get("config", {})
        seed = settings.get("seed", config.get("identity", {}).get("seed"))
        ppo = settings.get("ppo", config.get("identity", {}).get("ppo", {}))
        target = ppo.get("steps_per_partner")
        if not finite(target) or target <= 0:
            raise ValueError(f"Missing positive training budget in {directory}")
        status = read_json(directory / "status.json", hashes, optional=True) or {}
        run = {"directory": str(directory), "seed": seed, "target_steps": target,
               "label": f"seed {seed}, {target / 1e6:g}M steps", "status": status.get("status", "unknown"),
               "partners": {}}
        for partner in partners:
            p = directory / "partners" / label(partner)
            metrics = unique_records(read_jsonl(p / "metrics.jsonl", hashes, notes))
            history = unique_records(read_jsonl(p / "validation.jsonl", hashes, notes))
            source = "validation.jsonl"
            if not history:
                checkpoint = read_json(p / "checkpoint.json", hashes, optional=True)
                if checkpoint and steps(checkpoint) is not None:
                    history = [checkpoint]
                    source = "final checkpoint only; validation history unavailable"
            run["partners"][str(partner)] = {"metrics": metrics, "validation": history,
                                           "validation_source": source}
        runs.append(run)
    # Different sweeps can share seed and budget. Keep their labels distinguishable.
    counts = {run["label"]: sum(other["label"] == run["label"] for other in runs) for run in runs}
    for run in runs:
        if counts[run["label"]] > 1:
            run["label"] += " / " + Path(run["directory"]).name
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})
    ncols, nrows = 2, math.ceil(len(partners) / 2)
    fig_return, axes_return = plt.subplots(nrows, ncols, figsize=(14, 3.1 * nrows + 2), squeeze=False)
    fig_explore, axes_explore = plt.subplots(nrows, ncols, figsize=(14, 3.1 * nrows + 2), squeeze=False)
    legend = [Line2D([], [], color=COLORS[i % len(COLORS)], linestyle=STYLES[i % len(STYLES)],
                     linewidth=1.8, label=run["label"]) for i, run in enumerate(runs)]
    progress = []
    for index, partner in enumerate(partners):
        ax_return = axes_return.flat[index]
        ax_explore = axes_explore.flat[index]
        ax_shaping = ax_explore.twinx()
        ax_shaping.spines["right"].set_visible(True)
        observed_weights = [record["shaping_weight"] for run in runs
                            for record in run["partners"][str(partner)]["metrics"]
                            if finite(record.get("shaping_weight"))]
        ax_shaping.set_ylim(-0.04, max(1.05, max(observed_weights, default=0) * 1.05))
        ax_shaping.set_ylabel("Shaping weight", color="#746879")
        available = False
        max_return = 0.0
        for run_index, run in enumerate(runs):
            color, style = COLORS[run_index % len(COLORS)], STYLES[run_index % len(STYLES)]
            marker = MARKERS[run_index % len(MARKERS)]
            data = run["partners"][str(partner)]
            metrics = data["metrics"]
            train_x, train_y = plotted_series(metrics, "episode_mean_return")
            finite_returns = [value for value in train_y if math.isfinite(value)]
            if finite_returns:
                ax_return.plot(train_x, train_y, color=color, linestyle=style, lw=1.3,
                               marker=".", ms=2.7, alpha=0.95)
                max_return = max(max_return, max(finite_returns))
                available = True
            vals = [(steps(record) / 1e6, validation_mean(record, partner)) for record in data["validation"]]
            vals = [(x, value) for x, value in vals if value is not None]
            if vals:
                ax_return.scatter([x for x, _ in vals], [value for _, value in vals], s=28,
                                  marker=marker, facecolors="white", edgecolors=color, linewidths=1,
                                  zorder=4)
                max_return = max(max_return, max(value for _, value in vals))
                available = True
            entropy_x, entropy_y = plotted_series(metrics, "entropy")
            ax_explore.plot(entropy_x, entropy_y, color=color, linestyle=style, lw=1.4, marker=".", ms=2.5)
            shaping_x, shaping_y = plotted_series(metrics, "shaping_weight")
            ax_shaping.plot(shaping_x, shaping_y, color=color, linestyle=style, lw=0.9, alpha=0.30)
            last = steps(metrics[-1]) if metrics else None
            progress.append({"partner": label(partner), "run": run["label"], "run_dir": run["directory"],
                             "last_logged_steps": last, "target_steps": run["target_steps"],
                             "training_budget_reached": last is not None and last >= run["target_steps"],
                             "validation_points": len(vals), "validation_source": data["validation_source"]})
        if not available:
            ax_return.text(0.5, 0.5, "No recorded measurements", ha="center", va="center", transform=ax_return.transAxes)
        ax_return.set_ylim(-max(1, max_return * 0.04), max(5, max_return * 1.12))
        ax_return.set_ylabel("Sparse team return")
        ax_explore.set_ylabel("Action entropy (nats)")
        ax_explore.set_ylim(-0.04, math.log(6) + 0.08)
        for axis in (ax_return, ax_explore):
            axis.set_title(label(partner), loc="left", fontweight="bold", color="#482064")
            recorded = sum(bool(run["partners"][str(partner)]["metrics"]) for run in runs)
            reached = sum(bool(run["partners"][str(partner)]["metrics"])
                          and steps(run["partners"][str(partner)]["metrics"][-1]) >= run["target_steps"]
                          for run in runs)
            axis.set_title(f"Recorded {recorded}/{len(runs)}; budget reached {reached}/{len(runs)}",
                           loc="right", fontsize=8, color="#746879")
            axis.set_xlabel("Environment steps (millions)")
            axis.set_xlim(0, max(run["target_steps"] for run in runs) / 1e6 * 1.02)
            axis.grid(alpha=0.16, linewidth=0.6)
    for index in range(len(partners), nrows * ncols):
        axes_return.flat[index].set_visible(False)
        axes_explore.flat[index].set_visible(False)
    run_note = " | ".join(f"{run['label']}: {run['status']}" for run in runs)
    return_note = ("Lines / dots: observed training-window means. Hollow markers: frozen-policy validation; "
                   "shared partners use the macro mean over V1-V3.\n"
                   "Original runs without validation history show only their surviving final checkpoint. "
                   "No smoothing, extrapolation, or missing-seed imputation.")
    explore_note = ("Strong lines: recorded policy entropy (left axis). Faint lines: recorded shaping weight (right axis).\n"
                    "Historical entropy may describe the final update of a logging window. "
                    "Raw shaped_reward_sum is not plotted or treated as a window mean.")
    for fig, title, note, name in (
        (fig_return, "NEST response training: task return", return_note, "training_returns"),
        (fig_explore, "NEST response training: exploration and shaping", explore_note, "exploration_shaping"),
    ):
        fig.suptitle(title, fontsize=15, fontweight="bold", y=0.992, color="#482064")
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=min(2, len(runs)),
                   frameon=False, fontsize=9)
        fig.text(0.06, 0.045, note, fontsize=8, color="#4f4656", va="top")
        fig.text(0.06, 0.012, run_note, fontsize=6.5, color="#6d6375", va="bottom", wrap=True)
        fig.tight_layout(rect=(0.015, 0.085, 0.985, 0.89))
        fig.savefig(output_dir / f"{name}.png", dpi=200)
        fig.savefig(output_dir / f"{name}.pdf")
        plt.close(fig)
    manifest = {"source_hashes": hashes, "notes": notes, "progress": progress,
                "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "series": "Recorded training and validation points only; no fitted or interpolated measurements.",
                "outputs": ["training_returns.png", "training_returns.pdf", "exploration_shaping.png", "exploration_shaping.pdf"]}
    (output_dir / "plot-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--partners", default=",".join(str(partner) for partner in DEFAULT_PARTNERS))
    args = parser.parse_args(argv)
    try:
        partners = tuple(int(item) for item in args.partners.split(","))
        manifest = make_plots(args.runs, args.output_dir, partners)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"Cannot plot training: {error}\n")
    print(json.dumps({"output_dir": str(args.output_dir), "figures": manifest["outputs"]}))


if __name__ == "__main__":
    main()
