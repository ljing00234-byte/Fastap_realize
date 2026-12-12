"""Export saved FCP ego evidence to standalone figures and a bilingual report.

Host-only: no policy loading, ML framework imports, environment execution or GPU
allocation. Final mode requires three completed ego seeds on one frozen pool.
Preview mode explicitly labels a subset and never substitutes for final results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = ROOT / "outputs/overcooked_rebuild/ego_fcp_suite_001"
COLORS = ("#663799", "#a66cbd", "#40325e")
KINDS = {"final": ("evaluation.json", "final_state_test", "Final checkpoint"),
         "selected": ("evaluation_best.json", "validation_selected_model_test", "Validation-selected checkpoint")}
SCALARS = ("completed_episode_task_return_mean", "completed_episode_shaping_return_mean",
           "completed_episodes", "entropy", "approx_kl", "clip_fraction", "value_loss")


def local(value):
    path = Path(value)
    path = (ROOT / path if not path.is_absolute() else path).resolve()
    path.relative_to(ROOT)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, provenance):
    raw = path.read_bytes()
    provenance[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def close(a, b):
    return finite(a) and math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)


def summarize(values):
    return dict(episodes=len(values), successful_episodes=sum(v >= 20 for v in values),
                delivery_success_rate=sum(v >= 20 for v in values) / len(values),
                task_return_mean=statistics.mean(values))


def evaluation(path, protocol, purpose, target, provenance):
    report = read(path, provenance)
    cfg = protocol["configuration"]
    count = cfg["final_eval_episodes_per_placement"]
    require(report.get("format") == "hsp-gpu-recurrent-ego-evaluation-v1"
            and report.get("purpose") == purpose and report.get("horizon") == 400
            and report.get("seed") == cfg["evaluation_seed"]
            and report.get("shared_reward_counted_once") is True
            and report.get("episodes_per_placement") == count and count >= 100,
            f"Evaluation protocol mismatch: {path}")
    require(report.get("partner_seeds") == protocol["partner_seeds"]
            and [p.get("seed") for p in report.get("partners", [])] == protocol["partner_seeds"],
            f"Missing or reordered partners: {path}")
    steps = report.get("training_environment_steps")
    require(type(steps) is int and 0 < steps <= target, f"Invalid checkpoint budget: {path}")
    if purpose == "final_state_test":
        require(steps == target, f"Final checkpoint is incomplete: {path}")
    seats, cells = {0: [], 1: []}, []
    for partner, metadata in zip(report["partners"], protocol["partners"], strict=True):
        placements = list(partner.get("placements", {}).values())
        require(len(placements) == 2 and {p.get("ego_physical_player") for p in placements} == {0, 1},
                f"Physical-seat coverage incomplete: {path}")
        for placement in sorted(placements, key=lambda p: p["ego_physical_player"]):
            values = placement.get("task_returns", [])
            require(len(values) == count and placement.get("episodes") == count
                    and placement.get("all_complete_episodes") is True
                    and placement.get("all_finite") is True
                    and all(finite(v) and v >= 0 and close(v / 20, round(v / 20)) for v in values),
                    f"Incomplete or invalid episode returns: {path}")
            score = summarize(values)
            require(close(placement.get("task_return_mean"), score["task_return_mean"])
                    and close(placement.get("delivery_success_rate"), score["delivery_success_rate"]),
                    f"Placement aggregate disagrees with episode returns: {path}")
            seat = placement["ego_physical_player"]
            seats[seat].extend(values)
            cells.append(dict(partner_id=metadata["id"], partner_index=partner["seed"],
                              member_id=metadata["member_id"], checkpoint_tag=metadata["checkpoint_tag"],
                              physical_seat=seat, **score))
    total = summarize(seats[0] + seats[1])
    require(close(report.get("task_return_mean"), total["task_return_mean"])
            and close(report.get("delivery_success_rate"), total["delivery_success_rate"])
            and report.get("evaluated_episodes") == total["episodes"],
            f"Overall aggregate disagrees with episode returns: {path}")
    export = report["ego_export"]
    for field, hashfield in (("path", "payload_sha256"), ("metadata_path", "metadata_sha256")):
        export_path = local(export[field])
        require(digest(export_path) == export[hashfield], f"Evaluated export changed: {export_path}")
        provenance[str(export_path.relative_to(ROOT))] = export[hashfield]
    return dict(training_environment_steps=steps, overall=total,
                by_physical_seat={str(s): summarize(v) for s, v in seats.items()}, cells=cells)


def load_inputs(suite, seeds, preview):
    require(len(seeds) == len(set(seeds)) and all(s in (1, 2, 3) for s in seeds),
            "Select distinct ego seeds from 1, 2, 3")
    require(preview or seeds == [1, 2, 3], "Final export requires seeds 1, 2, 3; use --preview for a subset")
    provenance = {}
    frozen = read(suite / "protocol.json", provenance)
    require(frozen.get("method") == "fcp" and frozen.get("seeds") == [1, 2, 3], "Expected the FCP three-seed suite")
    target, updates = frozen["actual_environment_steps_per_seed"], frozen["target_updates_per_seed"]
    require((target, updates) == (99_960_000, 833), "Unexpected FCP ego budget")
    runs, reference = [], None
    for seed in seeds:
        directory = suite / f"seed_{seed}"
        protocol = read(directory / "protocol.json", provenance)
        require(protocol == frozen["protocols"][str(seed)]["protocol"], "Saved run protocol differs from frozen suite")
        configuration = dict(protocol["configuration"])
        require(configuration.pop("seed") == seed, "Ego seed differs from run directory")
        comparable = (configuration, protocol["partners"], protocol["source_sha256"])
        require(reference is None or reference == comparable, "Seeds do not share science settings, pool and sources")
        reference = comparable
        require(len(protocol["partners"]) == 36 and len(set(protocol["partner_seeds"])) == 36
                and all(p.get("method") == "fcp" for p in protocol["partners"]), "Expected 36 FCP training partners")
        status = read(directory / "status.json", provenance)
        latest = read(directory / "latest_checkpoint.json", provenance)
        require(status.get("status") == "complete" and status.get("target_complete") is True
                and status.get("environment_steps") == target
                and status.get("executable_target_environment_steps") == target
                and latest.get("update") == updates, f"Seed {seed} is not fully complete")
        integrity = read(directory / "validation.json", provenance)
        require(all(integrity.get(k) is True for k in ("all_state_arrays_on_gpu", "frozen_partner_unchanged",
                "ego_parameters_changed", "checkpoint_roundtrip", "export_roundtrip")), "Run integrity check failed")
        best = read(directory / "best_checkpoint.json", provenance)
        evaluations = {kind: evaluation(directory / file, protocol, purpose, target, provenance)
                       for kind, (file, purpose, _) in KINDS.items()}
        require(evaluations["selected"]["training_environment_steps"] == best["environment_steps"]
                and best["environment_steps"] == best["update"] * 120_000,
                "Selected evaluation and best-checkpoint metadata disagree")
        metric_path = directory / "metrics.jsonl"
        provenance[str(metric_path.relative_to(ROOT))] = digest(metric_path)
        metrics = []
        with metric_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                m = row["metrics"]
                require(all(finite(m.get(k)) for k in SCALARS), "Missing/nonfinite scalar training metric")
                require(m["completed_episodes"] == 300, "Expected 300 complete episodes per rollout")
                successes = sum(sum(v) for v in m["partner_success_counts"])
                metrics.append(dict(update=row["update"], environment_steps=row["environment_steps"],
                                    success_rate=successes / m["completed_episodes"], **{k: m[k] for k in SCALARS}))
        require([r["update"] for r in metrics] == list(range(1, updates + 1))
                and all(r["environment_steps"] == r["update"] * 120_000 for r in metrics),
                "Training metric sequence has missing, duplicated or mismatched updates")
        validation_path = directory / "validation_metrics.jsonl"
        provenance[str(validation_path.relative_to(ROOT))] = digest(validation_path)
        validation = [json.loads(line) for line in validation_path.read_text().splitlines()]
        require(all(finite(r.get(k)) for r in validation for k in ("task_return_mean", "delivery_success_rate")),
                "Nonfinite validation metric")
        expected_validation = list(range(16, updates + 1, 16)) + [updates]
        require([r.get("update") for r in validation] == expected_validation
                and all(r.get("environment_steps") == r["update"] * 120_000 for r in validation),
                "Incomplete checkpoint-selection validation sequence")
        selected = max(validation, key=lambda r: (r["task_return_mean"], r["delivery_success_rate"]))
        require(best["update"] == selected["update"]
                and best["validation_seed"] == configuration["validation"]["seed"]
                and configuration["validation"]["seed"] != configuration["evaluation_seed"],
                "Best checkpoint does not match the declared independent-validation selection rule")
        runs.append(dict(seed=seed, metrics=metrics, validation=validation, evaluations=evaluations,
                         best_update=best["update"], best_environment_steps=best["environment_steps"],
                         run_dir=str(directory.relative_to(ROOT))))
    return dict(format="fcp-overcooked-ego-report-v1", preview=preview, seeds=seeds,
                generated_at=datetime.now(timezone.utc).isoformat(), suite_dir=str(suite.relative_to(ROOT)),
                requested_steps_per_seed=100_000_000, actual_steps_per_seed=target, updates_per_seed=updates,
                configuration=reference[0], partner_ids=[p["id"] for p in reference[1]], runs=runs,
                provenance=provenance, generalization_verified=False, convergence_verified=False,
                measurement="Shared native task return counted once; success is at least one team soup delivery per 400-step episode.",
                uncertainty="Individual ego seeds and descriptive mean/range; one shared frozen FCP pool; no confidence intervals.")


def plotting():
    cache = ROOT / ".cache/fcp-ego-report"
    for path in (cache / "matplotlib", cache / "tmp"):
        path.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache / "matplotlib")
    os.environ["TMPDIR"] = str(cache / "tmp")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "fcp-ego-report",
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, output, name, title):
    for suffix in ("svg", "png"):
        fig.savefig(output / f"{name}.{suffix}", bbox_inches="tight", dpi=160,
                    metadata={"Title": title, **({"Date": None} if suffix == "svg" else {})})


def rolling(values, window=20):
    return [statistics.mean(values[max(0, i - window + 1):i + 1]) for i in range(len(values))]


def make_figures(data, output):
    plt = plotting()
    runs = data["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4), layout="constrained")
    for i, run in enumerate(runs):
        c, rows, val = COLORS[i], run["metrics"], run["validation"]
        x = [r["environment_steps"] / 1e6 for r in rows]
        for axis, field in ((axes[0, 0], "completed_episode_task_return_mean"), (axes[0, 1], "success_rate"),
                            (axes[1, 0], "completed_episode_shaping_return_mean")):
            y = [r[field] * (100 if field == "success_rate" else 1) for r in rows]
            axis.plot(x, y, color=c, alpha=.18, lw=.55)
            axis.plot(x, rolling(y), color=c, lw=1.5, label=f"Ego seed {run['seed']}")
        axes[1, 1].plot([r["environment_steps"] / 1e6 for r in val],
                        [r["task_return_mean"] for r in val], color=c, lw=1.2, label=f"Ego seed {run['seed']}")
        picked = next(r for r in val if r["update"] == run["best_update"])
        axes[1, 1].scatter([picked["environment_steps"] / 1e6], [picked["task_return_mean"]], color=c, marker="*", s=110)
    titles = (("Training: native task return", "Shared task return / episode"),
              ("Training: at least one soup delivered", "Successful episodes (%)"),
              ("Training: applied reward shaping", "Applied shaping return / episode"),
              ("Validation: checkpoint selection", "Shared task return / episode"))
    for ax, (title, ylabel) in zip(axes.flat, titles, strict=True):
        ax.set(title=title, xlabel="Joint environment steps (millions)", ylabel=ylabel)
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
    axes[0, 1].set_ylim(0, 102)
    save(fig, output, "learning-curves", "FCP ego learning and checkpoint-selection curves")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.5), layout="constrained")
    for ax, (field, title) in zip(axes.flat, (("entropy", "Policy entropy"), ("approx_kl", "Approximate KL"),
                                           ("clip_fraction", "PPO clip fraction"), ("value_loss", "Value loss")), strict=True):
        for i, run in enumerate(runs):
            x = [r["environment_steps"] / 1e6 for r in run["metrics"]]
            y = [r[field] for r in run["metrics"]]
            ax.plot(x, y, color=COLORS[i], alpha=.22, lw=.6)
            ax.plot(x, rolling(y), color=COLORS[i], lw=1.4, label=f"Ego seed {run['seed']}")
        ax.set(title=title, xlabel="Joint environment steps (millions)", ylabel=title)
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
    save(fig, output, "optimization-diagnostics", "FCP ego optimization diagnostics")
    plt.close(fig)

    # One common task-return scale across both checkpoint types prevents a
    # separately rescaled colormap from exaggerating a selected-model gain.
    maximum = max(c["task_return_mean"] for r in runs for ev in r["evaluations"].values() for c in ev["cells"])
    for kind, (_, _, title) in KINDS.items():
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 12.8), layout="constrained")
        columns = [f"Seed {r['seed']}\nseat {seat}" for r in runs for seat in (0, 1)]
        if len(runs) == 3:
            columns += ["3-seed mean\nseat 0", "3-seed mean\nseat 1"]
        for ax, field, label, upper in ((axes[0], "task_return_mean", "Shared task return / episode", maximum),
                                        (axes[1], "delivery_success_rate", "Successful episodes (%)", 100)):
            matrix = []
            for partner_id in data["partner_ids"]:
                vals = [next(c[field] for c in run["evaluations"][kind]["cells"]
                             if c["partner_id"] == partner_id and c["physical_seat"] == seat)
                        for run in runs for seat in (0, 1)]
                if len(runs) == 3:
                    vals += [statistics.mean(vals[seat::2]) for seat in (0, 1)]
                matrix.append([v * (100 if field == "delivery_success_rate" else 1) for v in vals])
            heat = ax.imshow(matrix, cmap="Purples", aspect="auto", vmin=0, vmax=max(upper, 1))
            ax.set_xticks(range(len(columns)), columns, fontsize=8)
            ax.set_yticks(range(36), [v.replace("fcp:", "P").replace(":", " · ") for v in data["partner_ids"]], fontsize=8)
            ax.set(title=label, ylabel="Frozen training partner: population member · checkpoint")
            for boundary in range(3, 36, 3):
                ax.axhline(boundary - .5, color="#b2a4c0", lw=.5)
            if len(runs) == 3:
                ax.axvline(5.5, color="#38214f", lw=1.5)
            for row, vals in enumerate(matrix):
                for col, value in enumerate(vals):
                    ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if value > upper * .62 else "#281937")
            fig.colorbar(heat, ax=ax, shrink=.45, pad=.025)
        fig.suptitle(f"{title} · training partners · 100 episodes per ego seed / partner / seat", fontsize=12)
        save(fig, output, f"partners-{kind}", title + " performance by training partner and physical seat")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), layout="constrained")
    labels = [f"{label}\n{seat}" for label in ("Final", "Validation-selected") for seat in ("Both seats", "Seat 0", "Seat 1")]
    for axis, field, ylabel in ((axes[0], "task_return_mean", "Shared task return / episode"),
                                (axes[1], "delivery_success_rate", "Successful episodes (%)")):
        groups = []
        for kind in KINDS:
            for seat in (None, "0", "1"):
                values = [(r["evaluations"][kind]["overall"] if seat is None else
                           r["evaluations"][kind]["by_physical_seat"][seat])[field] for r in runs]
                groups.append([v * (100 if field == "delivery_success_rate" else 1) for v in values])
        for i, run in enumerate(runs):
            offset = (i - (len(runs) - 1) / 2) * .13
            axis.scatter([x + offset for x in range(6)], [g[i] for g in groups],
                         color=COLORS[i], label=f"Ego seed {run['seed']}", s=42, zorder=3)
        if len(runs) == 3:
            for x, group in enumerate(groups):
                axis.plot([x - .2, x + .2], [statistics.mean(group)] * 2, color="#20152d", lw=1.5)
        axis.set_xticks(range(6), labels, fontsize=8)
        axis.set(ylabel=ylabel, title="Individual ego seeds" + (" and arithmetic means" if len(runs) == 3 else " (preview)"))
        axis.grid(axis="y", alpha=.18)
        axis.legend(fontsize=8)
        axis.set_ylim(bottom=0, top=102 if field == "delivery_success_rate" else None)
        axis.axvline(2.5, color="#c9bcd8", lw=1)
    save(fig, output, "seed-summary", "FCP ego seed-level descriptive summary; no confidence intervals")
    plt.close(fig)


STYLE = """
:root{--purple:#643995;--ink:#30243e;--soft:#f5f0fb;--line:#e2d8ec}*{box-sizing:border-box}
body{margin:0;background:#fbf9fd;color:var(--ink);font:16px/1.8 system-ui,-apple-system,sans-serif}
main{max-width:1240px;margin:auto;padding:32px 28px 70px}header{padding:24px 0 35px;border-bottom:1px solid var(--line)}
h1{font-size:clamp(27px,4vw,43px);line-height:1.25}h2{font-size:25px;line-height:1.4;color:var(--purple)}
h3{font-size:18px}a{color:var(--purple)}button{float:right;background:var(--purple);color:white;border:0;padding:10px 20px;border-radius:9px;cursor:pointer}
nav{display:flex;gap:9px 20px;flex-wrap:wrap;padding:20px 0}nav a{text-decoration:none}section{background:white;border:1px solid var(--line);border-radius:16px;padding:25px 28px;margin:24px 0;scroll-margin-top:12px}
.note{background:var(--soft);border-left:4px solid #9264bc;padding:14px 18px}.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:11px 13px;border-bottom:1px solid var(--line);white-space:nowrap}th{background:var(--soft)}
figure{margin:28px 0}img{width:100%;height:auto}figcaption{color:#655670;font-size:14px}code{font-size:13px;overflow-wrap:anywhere}summary{cursor:pointer;color:var(--purple)}.en{display:none}html[data-lang=en] .zh{display:none}html[data-lang=en] .en{display:revert}
@media(max-width:650px){main{padding:18px 12px}section{padding:18px 15px}h1{margin-top:50px}}@media print{button,nav{display:none}section{break-inside:avoid}}
"""


def bilingual(zh, en, tag="span"):
    return f'<{tag}><span class="zh">{escape(zh)}</span><span class="en" lang="en">{escape(en)}</span></{tag}>'


def table(headers, rows):
    return ('<div class="table-wrap"><table><thead><tr>' + ''.join(bilingual(*h, "th") for h in headers)
            + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + escape(str(v)) + '</td>' for v in row)
                                               + '</tr>' for row in rows) + '</tbody></table></div>')


def figure(name, zh, en):
    return (f'<figure><a href="{name}.svg"><img src="{name}.svg" alt="{escape(en, quote=True)}" loading="lazy"></a>'
            + bilingual(zh, en, "figcaption") + f'<a href="{name}.png">PNG</a> · <a href="{name}.svg">SVG</a></figure>')


def make_html(data, output):
    runs, n = data["runs"], len(data["runs"])
    mode_zh, mode_en = ("预览：", "Preview: ") if data["preview"] else ("", "")
    body = '<main><header><button id="language">English</button>'
    body += bilingual(mode_zh + "FCP ego 的 Overcooked 实验结果", mode_en + "FCP ego results in Overcooked", "h1")
    body += bilingual(f"本报告展示 {n} 个已完成的 ego training seed，评测对象为同一个固定 FCP 队友池。",
                      f"This report covers {n} completed ego training seed(s), evaluated on one shared frozen FCP training pool.", "p")
    body += '</header><nav>' + ''.join(f'<a href="#{i}">' + bilingual(zh, en) + '</a>' for i, zh, en in
                                     (("scope", "实验设置与指标", "Protocol and metrics"), ("curves", "Learning curves", "Learning curves"),
                                      ("partners", "逐伙伴评测", "Partner evaluation"), ("seeds", "Seed 汇总", "Seed summary"),
                                      ("motivation", "Motivation 证据边界", "Motivation evidence"), ("sources", "数据来源", "Provenance"))) + '</nav>'
    body += '<section id="scope">' + bilingual("实验设置与指标", "Protocol and metrics", "h2")
    if data["preview"]:
        body += '<p class="note">' + bilingual("这是单独标记的部分 seed 预览。仅完整的三个 ego seeds 可以导出正式汇总。",
                                               "This is an explicitly labeled subset preview. Final export requires all three completed ego seeds.") + '</p>'
    rows = [("Environment", "Overcooked random3 / Counter Circuit, GPU port; 400 steps / episode"),
            ("Frozen training pool", "36 checkpoints = 12 FCP population members × init / mid / final"),
            ("Ego training seeds", ", ".join(map(str, data["seeds"]))),
            ("PPO", "300 environments; rollout 400; 15 epochs; 1 minibatch; learning rate 5e-4; entropy coefficient 0.01"),
            ("Budget / ego seed", "100,000,000 requested; 99,960,000 executed; 833 updates"),
            ("Model", "CNN 32 / 64 / 32 + GRU 64; partner ID provided only to critic"),
            ("Evaluation / checkpoint / ego seed", "36 partners × 2 physical seats × 100 episodes = 7,200 episodes"),
            ("Evaluation policy", "Stochastic actions; recurrent carry reset per episode; fixed evaluation seed 30001"),
            ("Validation", "Seed 20001; 8 episodes / partner / seat; every 16 updates and final update")]
    body += table((("设置", "Setting"), ("取值", "Value")), rows)
    body += bilingual("task return 是双方共同获得的原始任务回报，每次交付一份汤计 20 分，只累计一次。Success rate 表示 400-step episode 内双方合计至少交付一份汤的比例，不表示 ego 单独完成任务。Reward shaping 单独报告，未加入评测 task return。",
                      "Task return is the shared native team reward: 20 points per delivered soup, counted once. Success rate is the fraction of 400-step episodes with at least one soup delivered by the pair; it does not measure the ego's individual contribution. Applied reward shaping is reported separately and is excluded from evaluation task return.", "p")
    body += bilingual("Final checkpoint 和 validation-selected checkpoint 分开报告。后者根据独立 validation seed 的平均 task return 选择，success rate 用于同分时比较；未用本页最终 test evaluation 选择模型。",
                      "Final and validation-selected checkpoints are reported separately. Selection uses mean task return on a separate validation seed, with success rate as the tiebreaker; the final test evaluation shown here does not select the model.", "p")
    body += bilingual("GPU port 与原版 Overcooked 的完整 transition parity 尚未验证；当前结果不应直接与已发表分数作等条件比较。队友标签中的 init 是保存的早期 checkpoint，而非未训练的随机策略。",
                      "Full transition parity between this GPU port and original Overcooked remains unverified; these scores are not an aligned comparison against published numbers. A partner tagged init is an early saved checkpoint, not an untrained random policy.", "p") + '</section>'

    body += '<section id="curves">' + bilingual("Learning curves 与训练诊断", "Learning curves and training diagnostics", "h2")
    body += figure("learning-curves", "横轴为累计 joint environment steps。浅线为每次 rollout 的原始均值，深线为向后 20 updates 移动平均；每次 rollout 均为 300 个完整 episodes。Validation 曲线不平滑，星号标记选中 checkpoint。训练回报与冻结模型评测不同，曲线本身不能证明 convergence。",
                   "The horizontal axis counts joint environment steps. Faint lines show raw rollout means; dark lines show trailing 20-update means. Each rollout contains 300 complete episodes. Validation curves are unsmoothed, with stars marking selected checkpoints. Training observations differ from frozen evaluation and do not establish convergence.")
    body += figure("optimization-diagnostics", "逐 seed 展示 policy entropy、approximate KL、clip fraction 和 value loss。浅线保留原始记录，深线为向后 20 updates 移动平均；这些指标用于发现异常，不单独作因果解释。",
                   "Policy entropy, approximate KL, clip fraction and value loss are shown for each ego seed. Faint lines retain raw observations and dark lines show trailing 20-update means. These diagnostics identify patterns without establishing their causes.") + '</section>'

    body += '<section id="partners">' + bilingual("逐伙伴与 physical seat 评测", "Evaluation by partner and physical seat", "h2")
    body += bilingual("每一行是一个冻结的 FCP checkpoint，同一 population member 的三个 checkpoints 相邻；每一列标明 ego training seed 和 ego physical seat。每个原始单元格有 100 个评测 episodes。三个 seeds 完整后，最右两列是对应座位的 seed 均值，不增加独立训练重复数。",
                      "Each row is one frozen FCP checkpoint; the three checkpoints from one population member are adjacent. Columns identify the ego training seed and ego physical seat. Each original cell contains 100 evaluation episodes. With three completed seeds, the rightmost two columns are seat-specific seed means, not additional training replicates.", "p")
    for kind, (_, _, title) in KINDS.items():
        body += bilingual(title, title, "h3")
        body += figure(f"partners-{kind}", "左图为 shared task return，右图为 success rate；两个 checkpoint 类型使用相同色标。此图是 ego 与训练队友的配对评测，不是队友之间的 cross-play 矩阵，也不是 held-out generalization 测试。",
                       "Left: shared task return. Right: success rate. Both checkpoint types use the same color scales. This evaluates ego pairings with training partners; it is neither partner-to-partner cross-play nor a held-out generalization test.")
    body += '</section><section id="seeds">' + bilingual("各 ego seed 与描述性汇总", "Individual ego seeds and descriptive summary", "h2")
    body += figure("seed-summary", "每个点对应一个 ego training seed；黑色短线在三个 seeds 完整时表示算术均值。图中不提供 confidence interval。三个 ego seeds 共用一个 FCP population，因此不代表三个独立生成的队友库。",
                   "Each point is one ego training seed; black horizontal marks show arithmetic means when all three are complete. No confidence intervals are supplied. The three ego seeds share one FCP population and do not represent three independently generated partner libraries.")
    rows = []
    for run in runs:
        for kind, (_, _, title) in KINDS.items():
            ev = run["evaluations"][kind]
            for seat in (None, "0", "1"):
                s = ev["overall"] if seat is None else ev["by_physical_seat"][seat]
                rows.append((run["seed"], title, run["best_update"] if kind == "selected" else 833,
                             "Both" if seat is None else seat, f"{s['successful_episodes']:,}/{s['episodes']:,}",
                             f"{100*s['delivery_success_rate']:.2f}%", f"{s['task_return_mean']:.2f}"))
    body += table((("Ego seed", "Ego seed"), ("Checkpoint", "Checkpoint"), ("Update", "Update"),
                   ("Physical seat", "Physical seat"), ("成功 episodes / 总数", "Successful / total episodes"),
                   ("Success rate", "Success rate"), ("Task return", "Task return")), rows)
    if n == 3:
        rows = []
        for kind, (_, _, title) in KINDS.items():
            for seat in (None, "0", "1"):
                scores = [r["evaluations"][kind]["overall"] if seat is None else
                          r["evaluations"][kind]["by_physical_seat"][seat] for r in runs]
                rates = [100*s["delivery_success_rate"] for s in scores]
                returns = [s["task_return_mean"] for s in scores]
                rows.append((title, "Both" if seat is None else seat,
                             f"{statistics.mean(rates):.2f}% [{min(rates):.2f}, {max(rates):.2f}]",
                             f"{statistics.mean(returns):.2f} [{min(returns):.2f}, {max(returns):.2f}]"))
        body += bilingual("下表为三个 ego seeds 的均值及最小值–最大值。该范围是描述性变化范围，不是 confidence interval；评测 episodes 不能充当额外训练 seeds。",
                          "The table below reports the mean and minimum–maximum across three ego seeds. Ranges are descriptive, not confidence intervals; evaluation episodes are not additional training seeds.", "p")
        body += table((("Checkpoint", "Checkpoint"), ("Physical seat", "Physical seat"),
                       ("Success rate：均值 [范围]", "Success rate: mean [range]"),
                       ("Task return：均值 [范围]", "Task return: mean [range]")), rows)
    body += '</section><section id="motivation">' + bilingual("与既定 motivation 图方案的关系", "Relation to the planned motivation figures", "h2")
    body += bilingual("当前证据用于检查 FCP ego 是否能与训练队友完成合作任务。它不能单独确认策略覆盖、执行稳健性或 NEST 两层嵌套的必要性。原定图方案所需而当前未纳入的数据如下；本报告不以预期数值填充。",
                      "The present evidence checks whether FCP ego can cooperate with training partners. It does not by itself establish strategy coverage, execution robustness, or the necessity of NEST's nested structure. The planned figures require the following evidence, which is not imported or replaced by anticipated values here.", "p")
    gaps = (("Cross-play 矩阵", "Cross-play matrices", "需要真实队友与原生专属伙伴的完整交叉配对，以及自配对能力校准。", "Requires complete pairings of generated teammates and their native partners, with calibrated self-pairing competence."),
            ("应对组与组内行为", "Response groups and within-group behavior", "需要预先固定的可互换判据、轨迹行为统计及合理伙伴面板。", "Requires predefined interchangeability criteria, trajectory behavior statistics and a calibrated partner panel."),
            ("外部 4×4 面板与失败归因", "External 4×4 panel and failure attribution", "需要独立测试伙伴、行为校准与失败记录；不能把训练队友标签直接当作策略和做法。", "Requires independent test partners, behavioral calibration and failure records; training-partner labels do not identify strategy and execution factors."),
            ("轨迹距离与 response loss", "Trajectory distance and response loss", "需要固定伙伴条件下的轨迹与对应 response loss；训练成功率不能替代该比较。", "Requires trajectories under a fixed partner and the corresponding response losses; training success rates cannot replace this comparison."))
    for zh, en, zhd, end in gaps:
        body += bilingual(zh, en, "h3") + bilingual(zhd, end, "p")
    body += '</section><section id="sources">' + bilingual("数据来源与复验", "Provenance and reproduction", "h2")
    body += bilingual("本报告只读取已保存记录，没有重新运行 policy、environment 或 evaluation。图像同时提供 SVG 和 PNG，数字与来源 SHA-256 保存在 report-data.json。",
                      "This exporter reads saved records only; it does not execute policies, environments or evaluation. Figures are available as SVG and PNG; numeric summaries and source SHA-256 hashes are stored in report-data.json.", "p")
    body += '<p><a href="report-data.json">report-data.json</a></p>'
    for run in runs:
        href = os.path.relpath(ROOT / run["run_dir"], output)
        body += f'<p>Ego seed {run["seed"]}: <a href="{escape(href, quote=True)}">{escape(run["run_dir"])}</a></p>'
    for document in ("docs/nest-official-motivation-plan.md", "docs/nest-motivation-plan.md", "docs/report-writing-guidelines.md"):
        body += f'<p><a href="{escape(os.path.relpath(ROOT / document, output), quote=True)}">{escape(document)}</a></p>'
    command = f'envs/hsp-gpu/bin/python -B scripts/export_fcp_ego_report.py --suite-dir {data["suite_dir"]} --output-dir {output.relative_to(ROOT)}'
    if data["preview"]:
        command += ' --preview --seeds ' + ' '.join(map(str, data["seeds"]))
    body += '<details><summary>' + bilingual("复验命令与来源哈希", "Reproduction command and source hashes") + '</summary><p><code>' + escape(command) + '</code></p><pre><code>'
    body += escape(json.dumps(data["provenance"], indent=2)) + '</code></pre></details></section></main>'
    script = "document.getElementById('language').onclick=function(){const en=document.documentElement.dataset.lang!=='en';document.documentElement.dataset.lang=en?'en':'zh';document.documentElement.lang=en?'en':'zh-CN';this.textContent=en?'中文':'English';};"
    return '<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FCP ego · Overcooked</title><style>' + STYLE + '</style></head><body>' + body + '<script>' + script + '</script></body></html>\n'


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", "--suite-dir", dest="suite_dir", default=str(DEFAULT_SUITE))
    parser.add_argument("--output", "--output-dir", dest="output_dir")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="Validate saved evidence without writing files or plotting")
    args = parser.parse_args()
    suite = local(args.suite_dir)
    data = load_inputs(suite, args.seeds, args.preview)
    if args.check_inputs:
        print(json.dumps(dict(valid=True, seeds=data["seeds"], preview=args.preview, target_steps=data["actual_steps_per_seed"])))
        return
    output = local(args.output_dir or ("reports/fcp-overcooked-ego-preview" if args.preview else "reports/fcp-overcooked-ego"))
    require(not output.is_relative_to(suite) and output != ROOT, "Report output must be separate from training artifacts")
    require(output.is_relative_to(ROOT / "reports") or output.is_relative_to(ROOT / "outputs"), "Output must be in project reports/ or outputs/")
    if output.exists() and any(output.iterdir()):
        owned = any((output / name).is_file() and json.loads((output / name).read_text()).get("format") == data["format"]
                    for name in ("report-data.json", "report_manifest.json"))
        require(owned,
                "Refusing to overwrite a directory not owned by this exporter")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(format=data["format"], status="exporting", preview=args.preview,
                    complete_seeds=data["seeds"], required_seeds=[1, 2, 3], suite_dir=data["suite_dir"],
                    source_sha256=data["provenance"], exporter_sha256=digest(Path(__file__)),
                    started_at=datetime.now(timezone.utc).isoformat())
    atomic_json(output / "report_manifest.json", manifest)
    try:
        make_figures(data, output)
        atomic_json(output / "report-data.json", data)
        (output / "index.html").write_text(make_html(data, output))
        for path, expected in data["provenance"].items():
            require(digest(ROOT / path) == expected, f"Source changed during export: {path}")
        names = [f"{name}.{extension}" for name in ("learning-curves", "optimization-diagnostics", "partners-final", "partners-selected", "seed-summary")
                 for extension in ("svg", "png")] + ["index.html", "report-data.json"]
        manifest.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat(),
                        figure_count=5, artifact_sha256={name: digest(output / name) for name in names},
                        final_report_ready=not args.preview and data["seeds"] == [1, 2, 3])
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_json(output / "report_manifest.json", manifest)
        raise
    atomic_json(output / "report_manifest.json", manifest)
    print(json.dumps(dict(output=str(output / "index.html"), preview=args.preview, seeds=data["seeds"], figures=5)))


if __name__ == "__main__":
    main()
