"""Bilingual LBF cross-play and ego report, from saved evidence only.

No ML imports, policy execution, training, selection or GPU allocation. Scientific
figures use Matplotlib Agg; missing evaluations remain explicitly unfilled.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from html import escape
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_lbf_hsp_report import STYLE, finite, integer, number, percent, read_json, read_metrics, table, text

DEFAULT_RUN = ROOT / "outputs/lbf_hsp_ego_20261211"
DEFAULT_CROSSPLAY = ROOT / "outputs/lbf_hsp_crossplay_20261211"
DEFAULT_OUTPUT = ROOT / "reports/lbf-hsp-ego/index.html"


def local(value):
    path = Path(value)
    path = (ROOT / path if not path.is_absolute() else path).resolve()
    path.relative_to(ROOT)
    return path


def plotting():
    cache = ROOT / ".cache/lbf/matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_figure(fig, path, title):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None, "Title": title})
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    return path


def crossplay_figure(record, path, warnings):
    rows = record.get("row_candidate_ids", [])
    cols = record.get("column_adaptive_partner_ids", [])
    matrices = record.get("matrices", {})
    if not rows or not cols:
        return None
    if len(set(rows)) != len(rows) or rows != cols:
        warnings.append("Cross-play axes do not identify matching, unique candidate/partner orders; figure omitted.")
        return None
    specs = (("mean_team_return", "Native task return", 0.5),
             ("success_rate", "Full collection rate", 1.0))
    for key, _, maximum in specs:
        values = matrices.get(key, [])
        if (not isinstance(values, list) or len(values) != len(rows)
                or any(not isinstance(row, list) or len(row) != len(cols) for row in values)
                or any(not finite(v) or v < 0 or v > maximum + 1e-6 for row in values for v in row)):
            warnings.append(f"Cross-play {key} matrix is missing, incomplete or invalid; figure omitted.")
            return None
    plt = plotting()
    with plt.rc_context({"font.size": 9, "svg.fonttype": "none", "svg.hashsalt": "lbf-ego-crossplay"}):
        fig, axes = plt.subplots(1, 2, figsize=(17, 9.8), layout="constrained")
        for axis, (key, title, maximum) in zip(axes, specs, strict=True):
            heat = axis.imshow(matrices[key], cmap="Purples", vmin=0, vmax=maximum, aspect="equal")
            axis.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
            axis.set_yticks(range(len(rows)), rows, fontsize=7)
            axis.set_xlabel("Adaptive partner co-trained with the column candidate")
            axis.set_ylabel("Biased candidate")
            axis.set_title(title)
            for index in range(len(rows)):
                axis.add_patch(plt.Rectangle((index - .5, index - .5), 1, 1, fill=False,
                                             edgecolor="#8b5d22", linewidth=.9))
            fig.colorbar(heat, ax=axis, shrink=.65)
        save_figure(fig, path, "LBF HSP cross-play: native task return and full collection")
        plt.close(fig)
    return path


def training_figure(records, path):
    points = []
    for row in records:
        metrics = row.get("metrics", {})
        steps = row.get("environment_steps", metrics.get("environment_steps"))
        value = metrics.get("completed_episode_task_return_mean")
        episodes = metrics.get("completed_episodes")
        if finite(steps) and finite(value) and (episodes is None or (finite(episodes) and episodes > 0)):
            points.append((steps, value))
    if not points:
        return None
    plt = plotting()
    with plt.rc_context({"font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "lbf-ego-training"}):
        fig, axis = plt.subplots(figsize=(10.5, 4.4), layout="constrained")
        axis.plot([x / 1e6 for x, _ in points], [y for _, y in points], color="#70439f", linewidth=1.0)
        axis.set_xlabel("Joint environment steps (millions)")
        axis.set_ylabel("Mean native task return of completed episodes")
        axis.set_title("Ego training: saved rollout observations")
        axis.set_ylim(-.015, .52)
        axis.grid(alpha=.18)
        save_figure(fig, path, "LBF recurrent ego training: raw saved episode-return means")
        plt.close(fig)
    return path


def figure_block(path, zh, en):
    return ('<figure><a href="' + escape(path.name, quote=True) + '"><img src="'
            + escape(path.name, quote=True) + '" alt="' + escape(en, quote=True)
            + '" loading="lazy"></a>' + text(zh, en, "figcaption") + '</figure>')


def score_row(label, summary):
    return (label, (integer(summary.get("n_episodes")),)*2,
            (integer(summary.get("successful_episodes")),)*2,
            (percent(summary.get("success_rate")),)*2,
            (number(summary.get("mean_food_collected")),)*2,
            (number(summary.get("mean_team_return")),)*2)


def crossplay_side_groups(record, protocol, warnings):
    """Descriptive subgroups from saved matrices and frozen utility metadata.

    Every cell has the same episode count, so averaging its saved means equals
    the pooled episode mean. Side is the original biased candidate's utility,
    not an asserted utility of the adaptive partner or a strategy label.
    """
    rows, cols = record.get("row_candidate_ids", []), record.get("column_adaptive_partner_ids", [])
    if not rows or rows != cols:
        return {}
    sides = {item.get("candidate_id"): item.get("preferred_side") for item in protocol.get("candidates", [])}
    episodes_per_role = record.get("episodes_per_role")
    if (type(episodes_per_role) is not int or episodes_per_role < 1
            or any(sides.get(identifier) not in ("north", "south", "west", "east") for identifier in rows)):
        warnings.append("Cross-play utility groups lack complete frozen side metadata or episode counts; omitted.")
        return {}
    matrices = record.get("matrices", {})
    keys = ("success_rate", "mean_team_return", "mean_food_collected")
    if any(not isinstance(matrices.get(key), list) or len(matrices[key]) != len(rows)
           or any(not isinstance(row, list) or len(row) != len(cols) or not all(finite(v) for v in row)
                  for row in matrices[key]) for key in keys):
        warnings.append("Cross-play subgroup matrices are incomplete; utility groups omitted.")
        return {}
    groups = {"same_side": [], "different_side": []}
    n = 2 * episodes_per_role
    for i, row in enumerate(rows):
        for j, column in enumerate(cols):
            if row == column:
                continue
            raw_successes = matrices["success_rate"][i][j] * n
            if not math.isclose(raw_successes, round(raw_successes), rel_tol=0, abs_tol=1e-6):
                warnings.append("Cross-play rates do not match equal per-cell episode counts; utility groups omitted.")
                return {}
            groups["same_side" if sides[row] == sides[column] else "different_side"].append(
                {"successful_episodes": int(round(raw_successes)),
                 **{key: matrices[key][i][j] for key in keys}})
    summaries = {}
    for label, cells in groups.items():
        if not cells:
            continue
        episodes = n * len(cells)
        successes = sum(cell["successful_episodes"] for cell in cells)
        summaries[label] = dict(cells=len(cells), n_episodes=episodes, successful_episodes=successes,
                                success_rate=successes / episodes,
                                mean_team_return=sum(cell["mean_team_return"] for cell in cells) / len(cells),
                                mean_food_collected=sum(cell["mean_food_collected"] for cell in cells) / len(cells))
    return summaries


SCORE_HEADERS = (("配对组", "Pair group"), ("Episodes",)*2, ("完整采集 episodes", "Fully collected episodes"),
                 ("完整采集率", "Full collection rate"), ("Mean food",)*2, ("Task return",)*2)


def compact_evaluation(evaluation):
    return {**{key: value for key, value in evaluation.items() if key != "candidates"},
            "candidates": [{key: value for key, value in candidate.items() if key != "episodes"}
                           for candidate in evaluation.get("candidates", [])]}


def build(run_dir=DEFAULT_RUN, crossplay_dir=DEFAULT_CROSSPLAY, output=DEFAULT_OUTPUT):
    run_dir, crossplay_dir, output = local(run_dir), local(crossplay_dir), local(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    warnings = []
    protocol = read_json(run_dir / "protocol.json", warnings)
    configuration = protocol.get("configuration", {})
    status = read_json(run_dir / "status.json", warnings)
    progress = read_json(run_dir / "progress.json", warnings)
    validation = read_json(run_dir / "validation.json", warnings)
    evaluation = read_json(run_dir / "evaluation.json", warnings)
    crossplay = read_json(crossplay_dir / "crossplay.json", warnings)
    cross_protocol = read_json(crossplay_dir / "protocol.json", warnings)
    cross_status = read_json(crossplay_dir / "status.json", warnings)
    metrics = read_metrics(run_dir / "metrics.jsonl", warnings)
    ppo = configuration.get("ppo", {})
    env = configuration.get("environment", {})
    monitors = [(path, read_json(path, warnings)) for path in sorted(run_dir.glob("launches/*/monitor.json"))]
    generated = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    sections = (("scope", "研究目的与证据范围", "Purpose and scope"),
                ("protocol", "Cross-play 与 ego 协议", "Cross-play and ego protocol"),
                ("crossplay", "Cross-play 实验观察", "Cross-play observations"),
                ("ego", "Ego 结果与结论边界", "Ego results and limitations"))
    body = '<div class="shell"><div class="top">' + text("HSP · LBF 合作诊断与 ego", "HSP · LBF COOPERATION AND EGO")
    body += '<button id="language" type="button" aria-label="Switch language">English</button></div><header>'
    body += text("LBF：Cross-play 与 recurrent ego", "LBF: cross-play and recurrent ego", "h1")
    body += text("先检查既有 policies 交换配对后的合作表现，再考察一个共享 ego 对固定队友集的适应程度。两类结果分别记录。",
                 "First assess compatibility after swapping existing policy pairings, then evaluate one shared ego against the frozen population. These are distinct measurements.", "p")
    body += '</header><div class="layout"><nav aria-label="Contents">'
    for index, (anchor, zh, en) in enumerate(sections, 1):
        body += f'<a href="#{anchor}">' + text(f"{index:02d} · {zh}", f"{index:02d} · {en}") + '</a>'
    body += '</nav><main><section id="scope">' + text(sections[0][1], sections[0][2], "h2")
    body += text("Stage 1 已生成 36 个 candidate–adaptive partner pairs，并依据实际 collection-side event vectors 选择 18 个 biased candidates。本轮 cross-play 的列来自这些 candidates 各自共同训练的 adaptive partners；本轮 ego 是之后单独训练的一个新 policy，不能混淆两者。",
                 "Stage 1 generated 36 candidate–adaptive partner pairs and selected 18 biased candidates using observed collection-side event vectors. Cross-play columns represent their respective co-trained adaptive partners. The ego is a separately trained new policy, not one of those adaptive partners.", "p")
    body += '<div class="note">' + text("本轮是 biased18-only HSP 的 LBF adaptation。官方 HSP 没有 LBF training pipeline，本轮也没有其完整 Stage 2 pool 中的 18 个 MEP policies。Collection-side preferences 主要是执行习惯，不预先视为不同 decision strategies。",
                 "This is a biased18-only LBF adaptation of HSP. The official release has no LBF training pipeline, and this pool omits the 18 MEP policies used in the full Stage 2 population. Collection-side preferences primarily concern execution habits and are not assumed to define distinct decision strategies.", "p") + '</div>'
    body += '</section><section id="protocol">' + text(sections[1][1], sections[1][2], "h2")
    rows = [(("Cross-play",)*2, ("18 biased candidates × 18 co-trained adaptive partners; 324 cells",)*2),
            (("Cross-play episodes",)*2, (f"2 physical placements × {integer(cross_protocol.get('episodes_per_role', 64))} episodes per cell",)*2),
            (("Training partners",)*2, ("18 frozen selected biased policies; uniform sampling per episode",)*2),
            (("Ego training budget",)*2, (f"{integer(configuration.get('total_environment_steps', 100_000_000))} joint environment steps",)*2),
            (("PPO",)*2, (f"environments={ppo.get('num_envs', 8)}; rollout={ppo.get('rollout_length', 400)}; epochs={ppo.get('update_epochs', 15)}; minibatches={ppo.get('num_minibatches', 1)}",)*2),
            (("Recurrent ego",)*2, (f"MLP + one GRU layer; actor/critic separate; chunk length={configuration.get('recurrent_chunk_length', 10)}",)*2),
            (("LBF",)*2, (f"{env.get('grid_size', 7)}×{env.get('grid_size', 7)}; 2 agents; 3 food; force_coop=true; horizon={env.get('horizon', 100)}",)*2),
            (("Evaluation partners",)*2, ("All 36 biased candidates; selected18 and unselected18 reported separately",)*2)]
    body += table((("设置", "Setting"), ("协议", "Protocol")), rows)
    body += text("Ego 使用 native shared task reward，不加入 candidate 的 hidden utility 或额外 dense shaping。Task reward 为双方 native rewards 的均值，完整采集时 episode return 为 0.5。Actor 只读取本地 observation；partner policy ID 仅提供给 centralized critic。冻结队友与 physical placement 在每个 episode 内保持不变。",
                 "The ego uses native shared task reward without the candidate's hidden utility or additional dense shaping. Reward is the mean of native agent rewards; full collection yields an episode return of 0.5. Only the centralized critic receives partner policy ID; the actor receives its local observation. Partner identity and placement remain fixed within each episode.", "p")
    body += text("官方 Counter Circuit Stage 2 使用 300 environments、400-step rollout、15 PPO epochs 和 100M steps。本轮沿用既有 ego 配置的 8 environments，因此每步对应的更新频率不同。保持既有 uniform sampling、GAE、ValueNorm、PPO clipping、Huber loss、Adam 与 gradient clipping；不新增 self-play 或 prioritized sampling。",
                 "The released Counter Circuit Stage 2 uses 300 environments, 400-step rollouts, 15 PPO epochs and 100M steps. This run retains the existing ego configuration of eight environments, so updates per environment step differ. Uniform sampling, GAE, ValueNorm, PPO clipping, Huber loss, Adam and gradient clipping are retained; no self-play or prioritized sampling is introduced.", "p")
    body += '</section><section id="crossplay">' + text(sections[2][1], sections[2][2], "h2")
    cross_fig = crossplay_figure(crossplay, output.parent / "crossplay.svg", warnings)
    summaries = crossplay.get("summaries", {})
    side_groups = crossplay_side_groups(crossplay, cross_protocol, warnings) if cross_fig else {}
    if summaries and cross_fig:
        rows = [score_row(("共同训练配对 · 18 格", "Co-trained pairs · 18 cells"), summaries.get("diagonal", {}))]
        if len(side_groups) == 2:
            rows.extend(score_row((f"同侧偏好的交换配对 · {summary['cells']} 格" if key == "same_side" else f"异侧偏好的交换配对 · {summary['cells']} 格",
                                   f"Swapped pairs, {'same' if key == 'same_side' else 'different'} side preference · {summary['cells']} cells"), summary)
                        for key, summary in side_groups.items())
        else:
            rows.append(score_row(("交换配对 · 306 格", "Swapped pairs · 306 cells"), summaries.get("off_diagonal", {})))
        body += table(SCORE_HEADERS, rows)
        if side_groups:
            body += text("“同侧 / 异侧”依据冻结 protocol 中的 preferred_side 划分：比较行 candidate 与该列 adaptive partner 原来共同训练的 candidate。这个分组不表示 adaptive partner 本身具有相同 hidden utility，也不将站位标签视为 decision strategy。每格 episode 数相同，分组统计由保存的矩阵汇总，不执行新的 evaluation。",
                         "Same/different side is defined by preferred_side in the frozen protocol: the row candidate is compared with the candidate originally co-trained with the column adaptive partner. This does not assign that utility to the adaptive partner or equate the side label with a decision strategy. Equal episode counts per cell allow descriptive aggregation of the saved matrices without a new evaluation.", "p")
        body += figure_block(cross_fig,
            "行是 selected biased candidates，列是与相同 ID candidate 共同训练的 adaptive partners。左图为 native task return，右图为完整采集率；金色框标记 co-trained diagonal。每格两个 physical placements 各 64 个 episodes，共 128 个。颜色范围固定；所有格使用相同的初始棋盘与采样规则。",
            "Rows are selected biased candidates; columns are adaptive partners co-trained with the matching candidate ID. Left: native task return; right: full collection rate. Gold outlines mark co-trained diagonal cells. Each cell uses 64 episodes per physical placement, 128 total. Color scales are fixed, and every cell uses matched initial boards and sampling rules.")
        d, o = summaries.get("diagonal", {}), summaries.get("off_diagonal", {})
        if finite(d.get("success_rate")) and finite(o.get("success_rate")):
            difference = 100 * (d["success_rate"] - o["success_rate"])
            body += text(f"观察：co-trained 与 swapped pairs 的完整采集率分别为 {percent(d['success_rate'])} 和 {percent(o['success_rate'])}；描述性差值为 {number(difference, 2)} percentage points。该比较属于现有配对的兼容性检查，不是新 ego 的成绩，也不是独立训练重复的统计检验。",
                         f"Observation: co-trained and swapped pairs achieve full-collection rates of {percent(d['success_rate'])} and {percent(o['success_rate'])}, respectively, a descriptive difference of {number(difference, 2)} percentage points. This measures compatibility of existing pairs, not new ego performance or a test based on independent training replications.", "p")
        if len(side_groups) == 2:
            same, different = side_groups["same_side"], side_groups["different_side"]
            body += text(f"进一步观察：同侧偏好的交换配对完整采集率为 {percent(same['success_rate'])}，异侧偏好为 {percent(different['success_rate'])}。同一站位设定下仍存在未完成采集的 episodes，表明仅凭设定标签不能保证配对兼容；该结果尚未确定失败的具体机制。",
                         f"Further observation: swapped pairs with the same side preference achieve {percent(same['success_rate'])} full collection, compared with {percent(different['success_rate'])} for different sides. Incomplete episodes remain even within one prescribed side preference, so the label alone does not guarantee compatibility. The specific failure mechanism has not yet been established.", "p")
    else:
        body += '<div class="empty">' + text("尚无完整、可读取的 cross-play matrix。此处将在全部配对检查结束后填入实测结果；缺失格不会记为零分。",
                     "No complete readable cross-play matrix is available yet. Measured results will be inserted after every pairing has been evaluated; missing cells are never scored as zero.", "p") + '</div>'
    body += text("不同格子的失败可能来自双方行为不兼容。仅凭 cross-play 不能将失败归于某个个体，也不能直接判定差异属于 decision 还是 execution；需要结合行为轨迹和共享伙伴对照继续检验。",
                 "Failure in a cross-play cell may reflect incompatibility between the two policies. Cross-play alone cannot attribute failure to one individual or classify it as a decision versus execution difference; trajectories and shared-partner comparisons are still required.", "p")
    body += '</section><section id="ego">' + text(sections[3][1], sections[3][2], "h2")
    training_fig = training_figure(metrics, output.parent / "training-task-return.svg")
    if training_fig:
        body += figure_block(training_fig,
            "横轴为累计 joint environment steps，纵轴为每次已记录 rollout 中结束 episodes 的 mean native task return。展示原始记录，无平滑；没有结束 episode 的 update 不绘制。它是 training observation，不等于 frozen evaluation，也不单独证明 convergence。",
            "The horizontal axis is cumulative joint environment steps; the vertical axis is mean native task return of episodes completed in each saved rollout. Raw records are plotted without smoothing; updates with no completed episodes are omitted. This is a training observation, not frozen evaluation or evidence of convergence by itself.")
    else:
        body += '<div class="empty">' + text("Learning curve 将从保存的 training metrics 填充，目前没有可绘制的实测记录。",
                     "The learning curve will be populated from saved training metrics; no measured points are available yet.", "p") + '</div>'
    evaluated = [item for item in evaluation.get("candidates", []) if isinstance(item.get("summary"), dict)
                 and finite(item["summary"].get("n_episodes")) and item["summary"]["n_episodes"] > 0]
    if evaluated:
        body += text(f"以下 frozen evaluation 对应 {integer(evaluation.get('training_environment_steps'))} 个 training steps，evaluation seed 为 {evaluation.get('seed', '—')}。每个 partner 的两种 physical placements 分开记录。",
                     f"The following frozen evaluation corresponds to {integer(evaluation.get('training_environment_steps'))} training steps and evaluation seed {evaluation.get('seed', '—')}. Each partner's two physical placements are recorded separately.", "p")
        groups = evaluation.get("group_summaries", {})
        rows = [score_row((zh, en), groups[key]) for key, zh, en in (
                    ("selected", "训练使用的 selected18", "Selected18 used in ego training"),
                    ("unselected", "未用于 ego 训练的18个 policies", "18 policies not used in ego training"))
                if isinstance(groups.get(key), dict)]
        if rows:
            body += table(SCORE_HEADERS, rows)
        body += '<details><summary>' + text("逐 partner 的 frozen evaluation", "Frozen evaluation by partner") + '</summary>'
        rows = [(score_row((str(item.get("candidate_id", "unknown")),)*2, item["summary"])
                 + (("selected" if item.get("selected_for_training") else "unselected",)*2,)) for item in evaluated]
        body += table((("Partner",)*2, *SCORE_HEADERS[1:], ("Training pool",)*2), rows) + '</details>'
    else:
        body += '<div class="empty">' + text("尚无已保存的 frozen ego evaluation。此处保留结果位置；cross-play 的成绩不会替代 ego 的成绩，training curve 也不会被当作最终评估。",
                     "No frozen ego evaluation has been saved. This section remains unfilled: cross-play scores do not substitute for ego scores, and the training curve is not treated as final evaluation.", "p") + '</div>'
    body += text("Selected18 的成绩衡量与训练 partner pool 的配合；未入选18的成绩衡量与未用于 ego 训练的 policies 的配合。这些 policies 仍来自同一 collection-side utility 家族，因此不能据此声称对新策略的 generalization。完成训练预算、高采集率或对角线优势，都不单独构成 NEST 两层 motivation 的证明。",
                 "Selected18 scores measure cooperation with the training pool; unselected18 scores measure cooperation with policies excluded from ego training. Those policies still come from the same collection-side utility families, so this is not evidence of generalization to new strategies. Reaching the training budget, achieving high collection rates, or observing a diagonal advantage does not alone establish NEST's two-level motivation.", "p")
    body += text("复验记录", "Validation evidence", "h3")
    if validation:
        body += '<details><summary>' + text("Checkpoint、export 与 frozen partner 检查", "Checkpoint, export and frozen-partner checks") + '</summary><pre>' + escape(json.dumps(validation, ensure_ascii=False, indent=2)) + '</pre></details>'
    else:
        body += text("完整性验证结果尚未保存；只有实际通过的检查才会出现在此处。",
                     "Integrity-validation results have not yet been saved; only checks actually performed will appear here.", "p")
    if monitors:
        rows = [((str(index),)*2, (integer(monitor.get("sampled_process_peak_mib")),)*2,
                 (integer(monitor.get("sampled_project_peak_mib")),)*2,
                 (integer(monitor.get("effective_budget_mib", monitor.get("budget_mib"))),)*2)
                for index, (_, monitor) in enumerate(monitors, 1)]
        body += table((("GPU monitor",)*2, ("Worker peak · MiB",)*2, ("Project peak · MiB",)*2,
                       ("Shared budget · MiB",)*2), rows)
        body += text("以上为采样显存峰值；simulation、inference 与 training 使用物理 GPU 2。报告渲染仅读取保存的文件，不运行模型。",
                     "These are sampled memory peaks. Simulation, inference and training use physical GPU 2. Report rendering only reads saved files and never executes a model.", "p")
    if status.get("status") == "failed" or cross_status.get("status") == "failed":
        body += '<div class="note">' + text("保存的运行记录包含 failure。已有结果仍予保留，未完成的评价不视为零分或训练成功；需结合运行日志解释。",
                     "A saved run records a failure. Existing results are retained; incomplete evaluations are neither zero scores nor successful training, and should be interpreted with the run logs.", "p") + '</div>'
    body += text("可追溯文件", "Traceable files", "h3") + '<ul>'
    paths = [run_dir / name for name in ("protocol.json", "metrics.jsonl", "validation.json", "evaluation.json")]
    paths += [crossplay_dir / name for name in ("protocol.json", "crossplay.json")]
    paths += [ROOT / "docs/lbf-hsp-ego.md", ROOT / "scripts/export_lbf_ego_report.py",
              ROOT / "reports/lbf-hsp-population/index.html"]
    for path in paths:
        if path.exists():
            body += '<li><a href="' + escape(os.path.relpath(path, output.parent), quote=True) + '">' + escape(str(path.relative_to(ROOT))) + '</a></li>'
    body += '</ul>'
    if warnings:
        body += '<details><summary>' + text("未完整导入的记录", "Records not fully imported") + '</summary><pre>' + escape('\n'.join(warnings)) + '</pre></details>'
    body += '</section></main></div><footer>' + text(f"报告生成时间：{generated}（UTC+08:00）。结果仅来自保存的实验记录。",
                 f"Report generated: {generated} (UTC+08:00). Results come only from saved experiment records.") + '</footer></div>'
    compact = dict(format="lbf-hsp-ego-report-v1", generated_at=generated,
                   run_dir=str(run_dir.relative_to(ROOT)), crossplay_dir=str(crossplay_dir.relative_to(ROOT)),
                   configuration=configuration, crossplay={k:v for k,v in crossplay.items() if k != "cell_artifacts"},
                   crossplay_side_groups=side_groups,
                   ego_evaluation=compact_evaluation(evaluation), validation=validation,
                   saved_metric_records=len(metrics), last_saved_training_steps=progress.get("environment_steps"),
                   warnings=warnings)
    encoded = json.dumps(compact, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    script = "document.getElementById('language').addEventListener('click',()=>{const root=document.documentElement;const en=root.dataset.lang!=='en';root.dataset.lang=en?'en':'zh';root.lang=en?'en':'zh-CN';document.getElementById('language').textContent=en?'中文':'English';document.title=en?'LBF · cross-play and ego':'LBF · Cross-play 与 ego';});"
    html = '<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LBF · Cross-play 与 ego</title><style>' + STYLE + '</style></head><body>' + body + '<script id="report-data" type="application/json">' + encoded + '</script><script>' + script + '</script></body></html>\n'
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(html)
    temporary.replace(output)
    return dict(output=str(output), sections=4, crossplay_imported=bool(cross_fig),
                ego_evaluation_partners=len(evaluated), plotted_training_records=len(metrics), warnings=len(warnings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--crossplay-dir", type=Path, default=DEFAULT_CROSSPLAY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.run_dir, args.crossplay_dir, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
