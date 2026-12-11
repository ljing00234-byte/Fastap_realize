"""Render the LBF HSP population report from persisted evidence, without ML.

Only completed manifest entries with readable evaluation records are displayed.
The renderer does not train, run policies, allocate CUDA, select models, or
reinterpret missing candidates as zero scores. Matplotlib produces standalone
scientific figures; all cache files remain inside the project.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_lbf_hsp_report import STYLE, finite, integer, number, percent, read_json, table, text

DEFAULT_RUN = ROOT / "outputs/lbf_hsp_population_20261210_v2"
DEFAULT_OUTPUT = ROOT / "reports/lbf-hsp-population/index.html"
EVENT_NAMES = ("collect_from_north", "collect_from_south", "collect_from_west", "collect_from_east")
CONDITIONS = (("trained_pair", "candidate + adaptive partner"),
              ("candidate_with_noop", "candidate + NOOP"),
              ("candidate_with_random", "candidate + random"),
              ("adaptive_with_noop", "NOOP + adaptive partner"),
              ("adaptive_with_random", "random + adaptive partner"))


def local_path(value, *, parent=ROOT):
    path = Path(value)
    if not path.is_absolute():
        path = parent / path
    path = path.resolve()
    path.relative_to(ROOT)
    return path


def load_candidates(manifest, run_dir, warnings):
    """Read completed candidate evidence without manufacturing missing scores."""
    loaded = []
    target = manifest.get("target_environment_steps", 10_009_600)
    for entry in manifest.get("candidates", []):
        identifier = str(entry.get("candidate_id", "unknown"))
        if not finite(entry.get("environment_steps")) or entry["environment_steps"] < target:
            warnings.append(f"{identifier}: omitted; formal training target is not recorded as complete")
            continue
        try:
            raw_path = entry.get("evaluation_path")
            if raw_path:
                path = local_path(raw_path)
                if not path.exists() and not Path(raw_path).is_absolute():
                    path = local_path(raw_path, parent=run_dir)
            else:
                path = local_path(entry["training_dir"]) / "evaluation_final.json"
        except (KeyError, ValueError, TypeError) as error:
            warnings.append(f"{identifier}: invalid evaluation path ({error})")
            continue
        evaluation = read_json(path, warnings)
        quality = evaluation.get("conditions", {}).get("trained_pair", {})
        if not quality or not finite(quality.get("n_episodes")) or quality["n_episodes"] < 1:
            warnings.append(f"{identifier}: omitted; no complete frozen evaluation summary is available")
            continue
        if not all(finite(quality.get(name)) for name in
                   ("success_rate", "mean_food_collected", "mean_team_return", "successful_episodes")):
            warnings.append(f"{identifier}: omitted; nonfinite or missing quality statistics")
            continue
        events = evaluation.get("events", {})
        vector = entry.get("selection_vector", events.get("selection_vector"))
        if not isinstance(vector, list) or len(vector) != 4 or not all(finite(v) and v >= 0 for v in vector):
            warnings.append(f"{identifier}: selection vector is unavailable; event figure omits this row")
            vector = None
        loaded.append(dict(entry=entry, evaluation=evaluation, evaluation_path=path,
                           quality=quality, selection_vector=vector))
    return loaded


def event_figure(candidates, output):
    valid = [item for item in candidates if item["selection_vector"] is not None]
    if not valid:
        return None
    config_dir = local_path(os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/lbf/matplotlib")))
    config_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "svg.fonttype": "none", "svg.hashsalt": "lbf-hsp-population-v1"}):
        fig, axis = plt.subplots(figsize=(8.0, max(2.5, .27 * len(valid) + 1.6)), constrained_layout=True)
        heat = axis.imshow([item["selection_vector"] for item in valid], cmap="Purples", vmin=0, vmax=6,
                           interpolation="nearest", aspect="auto")
        axis.set_xticks(range(4), ("North", "South", "West", "East"))
        axis.set_yticks(range(len(valid)), [str(item["entry"]["candidate_id"]) for item in valid])
        axis.set_xlabel("Biased candidate's side at a successful collection event")
        axis.set_title("Observed collection-side event vectors", loc="left", color="#30243f", pad=12)
        fig.colorbar(heat, ax=axis, label="Sum of two placement means (events per episode)")
        if len(valid) <= 36:
            for row, item in enumerate(valid):
                for column, value in enumerate(item["selection_vector"]):
                    axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                              color="white" if value > 3 else "#30243f", fontsize=8)
        fig.savefig(output, format="svg", metadata={"Date": None,
            "Title": "Observed LBF collection-side event vectors",
            "Description": "Completed frozen-policy evaluations only; raw selection vectors, no smoothing or normalization."})
        plt.close(fig)
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    return output


def compact_condition(case):
    return {key: case[key] for key in ("n_episodes", "successful_episodes", "success_rate", "mean_food_collected",
            "mean_team_return", "any_food_rate", "collected_food_items", "collection_events_with_both_load",
            "per_placement") if key in case}


def build(run_dir=DEFAULT_RUN, output=DEFAULT_OUTPUT):
    run_dir, output = local_path(run_dir), local_path(output)
    warnings = []
    protocol = read_json(run_dir / "protocol.json", warnings)
    manifest = read_json(run_dir / "manifest.json", warnings)
    speed = read_json(run_dir / "speed.json", warnings)
    tests = read_json(run_dir / "tests.json", warnings)
    status = read_json(run_dir / "status.json", warnings)
    selection = read_json(run_dir / "selection.json", warnings)
    population = protocol.get("population_config", {})
    base = protocol.get("base_config", {})
    env, ppo, agent = (base.get(key, {}) for key in ("environment", "ppo", "agent"))
    candidates = load_candidates(manifest, run_dir, warnings)
    expected = manifest.get("expected_candidates", population.get("expected_candidates", 36))
    target = manifest.get("target_environment_steps", 10_009_600)
    selected_ids = selection.get("selected_ids", [])
    selection_size = population.get("selection_size", 18)
    monitors = [(path, read_json(path, warnings)) for path in sorted(run_dir.glob("launches/*/monitor.json"))]
    sections = (("scope", "实验目的与范围", "Purpose and scope"),
                ("protocol", "队友集与训练协议", "Population and training protocol"),
                ("observations", "实验观察与 event vectors", "Observations and event vectors"),
                ("evidence", "执行证据与结论边界", "Execution evidence and limitations"))
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    body = '<div class="shell"><div class="top">' + text("HSP S1 · LBF 队友集", "HSP S1 · LBF POPULATION")
    body += '<button id="language" type="button" aria-label="Switch language">English</button></div><header>'
    body += text("LBF：HSP 队友集训练与合作检查", "LBF: HSP population training and cooperation checks", "h1")
    body += text("保留 HSP 的关键训练流程，记录不同 hidden utility 下的实际合作表现和 collection-side behavior。未完成或缺失的实验不以零分填充。",
                 "Retain the core HSP training procedure and record actual cooperation and collection-side behavior under different hidden utilities. Incomplete or missing experiments are not filled with zero scores.", "p")
    body += '</header><div class="layout"><nav aria-label="Contents">'
    for index, (anchor, zh, en) in enumerate(sections, 1):
        body += f'<a href="#{anchor}">' + text(f"{index:02d}　{zh}", f"{index:02d}  {en}") + '</a>'
    body += '</nav><main><section id="scope">' + text(sections[0][1], sections[0][2], "h2")
    body += text("本轮生成一组具有不同 hidden utility 的 biased candidates，每个 candidate 均与独立的 adaptive partner 联合训练。candidate 指逻辑 role 0，adaptive partner 指逻辑 role 1；两种 role 在训练回合之间随机交换物理位置。",
                 "This experiment generates biased candidates with different hidden utilities, each jointly trained with its own adaptive partner. The candidate is logical role 0 and the adaptive partner is logical role 1; their physical positions are randomized between training episodes.", "p")
    population_complete = (status.get("status") == "complete" and len(candidates) == expected
                           and len(selected_ids) == len(set(selected_ids)) == selection_size
                           and set(selected_ids) <= {item["entry"]["candidate_id"] for item in candidates})
    if population_complete:
        body += text(f"本轮 {integer(expected)} 个 candidate–partner pairs 已完成规定步数的训练与 frozen evaluation，并依据实际 event vectors 完成 {integer(selection_size)} 人队友集的 selection。队友集生成阶段已结束；后续 cross-play、HSP Stage 2 ego 及 NEST motivation 验证仍需分别开展。",
                     f"All {integer(expected)} candidate–partner pairs have completed the prescribed training budget and frozen evaluation. Selection of {integer(selection_size)} teammates from observed event vectors is also complete. Population generation has finished; cross-play, HSP Stage 2 ego training and NEST motivation validation remain separate subsequent experiments.", "p")
    else:
        body += text(f"预定方案包含 {integer(expected)} 个 candidate–partner pairs，形成完整结果后按实际 event vectors 选择 {integer(selection_size)} 个 candidate。结果表已纳入具有完整训练与 frozen evaluation 记录的 {integer(len(candidates))} 个配对；本轮队友集生成尚未确认全部完成。",
                     f"The planned experiment contains {integer(expected)} candidate–partner pairs and selects {integer(selection_size)} candidates from observed event vectors after all results are available. The table includes {integer(len(candidates))} pairs with completed training and frozen evaluations; completion of population generation has not yet been confirmed.", "p")
    body += '<div class="note">' + text("官方 HSP 开源库没有 LBF training pipeline。本轮是 HSP S1 的 LBF adaptation；collection-side preferences 主要针对执行习惯，不能预先称为不同 decision strategies。不同 utility 和 seed 也不保证实际 behavior diversity。已有 leftmost candidate 保留为独立 reference，不重新标记为本轮新 utility。",
                 "The official HSP repository has no LBF training pipeline. This is an LBF adaptation of HSP S1. Collection-side preferences primarily concern execution habits and must not be assumed to represent different decision strategies. Different utilities and seeds do not guarantee behavioral diversity. The existing leftmost candidate remains a separate reference and is not relabeled as a new utility.", "p") + '</div>'

    body += '</section><section id="protocol">' + text(sections[1][1], sections[1][2], "h2")
    rows = [(("Hidden utility 设计", "Hidden-utility design"), ("North / South / West / East × {0.05, 0.10, 0.20} × 3 seeds",)*2),
            (("计划每个 pair 的训练量", "Requested steps per pair"), ("10,000,000 joint environment steps",)*2),
            (("完整 PPO update 后的目标", "Target at a whole PPO update"), (f"{integer(target)} joint environment steps",)*2),
            (("LBF environment",)*2, (f"{env.get('grid_size', 7)}×{env.get('grid_size', 7)}; agents={env.get('num_agents', 2)}; food={env.get('num_food', 3)}; force_coop={env.get('force_coop', True)}; horizon={env.get('horizon', 100)}",)*2),
            (("PPO 配置", "PPO settings"), (f"environments={ppo.get('num_envs', 32)}; rollout={ppo.get('rollout_length', 400)}; epochs={ppo.get('update_epochs', 15)}; minibatches={ppo.get('num_minibatches', 1)}",)*2),
            (("Actor / critic",)*2, (f"MLP hidden_sizes={agent.get('hidden_sizes', [64, 64])}; separate parameters; critic own + partner observation",)*2)]
    body += table((("设置", "Setting"), ("协议", "Protocol")), rows)
    body += text("Hidden event 仅在 food 从未采集变为已采集、相应 agent 执行 LOAD 且位于指定相邻侧时计数。biased role 的 training reward 为共享 task reward 加该侧 event 的加权 reward；adaptive role 只使用 task reward。不奖励空 LOAD、移动或等待，也不加入额外 dense shaping。",
                 "A hidden event is counted only when food changes from uneaten to collected, the relevant agent executes LOAD, and that agent occupies the specified adjacent side. The biased role receives shared task reward plus the weighted side event; the adaptive role receives task reward only. Empty LOAD, movement and waiting receive no event reward, and no extra dense shaping is added.", "p")
    body += text("优化采用一个持续运行的 GPU worker，按顺序训练 candidates，复用 environment、agent、trainer 和 JIT。每个 candidate 独立初始化参数、optimizer、ValueNorm、RNG 与环境 state；utility weights 作为动态 RunnerState 数据提供。公共检查只运行一次，不在候选间清空编译缓存。PPO、GAE、ValueNorm、15 个 epochs、学习率和 batch 设置均保持既有训练协议。",
                 "A persistent GPU worker trains candidates sequentially while reusing the environment, agent, trainer and JIT. Each candidate independently initializes parameters, optimizer, ValueNorm, RNG and environment state; utility weights are dynamic RunnerState data. Shared checks run once and compilation caches remain available between candidates. PPO, GAE, ValueNorm, 15 epochs, learning rates and batch settings retain the established training protocol.", "p")
    body += text("Selection 保留 HSP 的规则：每列 event count 除以该列最大值加 0.001，再使用 max-sum-L1 greedy selection。LBF 的 selection features 是 biased role 的四种实际 collection-side events，取两种物理位置下每回合均值之和。task return 和 success rate 单独记录，不混入 diversity metric；原始 candidates 和失败情况全部保留。",
                 "Selection retains the HSP rule: divide each event column by its maximum plus 0.001, then apply max-sum-L1 greedy selection. LBF features are the biased role's four observed collection-side events, using the sum of per-episode means from both physical placements. Task return and success rate are recorded separately and are not part of the diversity metric. All raw candidates and observed failures are retained.", "p")

    body += '</section><section id="observations">' + text(sections[2][1], sections[2][2], "h2")
    body += text("配对指标来自冻结的导出模型，evaluation 不包含 hidden reward。mean food collected 的上限为 3；full completion rate 表示在 horizon 内采集全部 3 份 food 的回合比例。team return 采用 mean(agent_rewards)，完整采集时为 0.5；成绩属于双方配对，不能直接归于某个个体。",
                 "Pair metrics use frozen exported policies and exclude hidden reward. Mean food collected is bounded by three; full completion rate is the fraction of episodes collecting all three within the horizon. Team return uses mean(agent_rewards) and reaches 0.5 for complete collection. Scores describe a pair and cannot directly be assigned to one individual.", "p")
    if candidates:
        rows = []
        for item in candidates:
            entry, quality = item["entry"], item["quality"]
            mark = "selected" if entry["candidate_id"] in selected_ids else "—"
            rows.append(((str(entry["candidate_id"]),)*2, (str(entry.get("preferred_side", "—")),)*2,
                (number(entry.get("hidden_weight"), 2),)*2, (integer(entry.get("seed")),)*2,
                (integer(quality["n_episodes"]),)*2, (number(quality["mean_food_collected"]),)*2,
                (f"{integer(quality['successful_episodes'])}/{integer(quality['n_episodes'])} ({percent(quality['success_rate'])})",)*2,
                (number(quality["mean_team_return"]),)*2, (mark,)*2))
        body += table((("Candidate",)*2, ("Preferred side",)*2, ("Hidden weight",)*2, ("Seed",)*2,
                       ("Episodes",)*2, ("Mean food",)*2, ("Full completion",)*2, ("Task return",)*2,
                       ("Selection",)*2), rows)
    else:
        body += '<div class="empty">' + text("尚无符合完整训练和 frozen evaluation 条件的结果。表格将从保存的记录填充，不将未完成项记为失败或零分。",
                     "No results yet meet the completed-training and frozen-evaluation criteria. Tables will be populated from saved records; unfinished candidates are not scored as failures or zeros.") + '</div>'
    body += text("同一 utility 下的三个 seeds 是 training repeats；不同 utility 的候选具有不同训练目标，不能合并当作同一条件的 repeats。两个 physical placements 使用 matched initial boards；evaluation episodes 也不能视为独立 training seeds。",
                 "The three seeds within one utility are training repeats. Candidates with different utilities have different training objectives and cannot be pooled as repeats of one condition. Physical placements use matched initial boards, and evaluation episodes are not independent training seeds.", "p")
    fig = event_figure(candidates, output.parent / "collection-side-events.svg")
    if fig:
        body += '<figure><a href="' + escape(fig.name, quote=True) + '"><img src="' + escape(fig.name, quote=True) + '" alt="Observed collection-side event vectors" loading="lazy"></a>'
        body += text("行是已完成 evaluation 的 candidates，列是 biased role 实际成功采集时所在的 North、South、West、East。颜色和数字为两种 physical placements 的每回合均值之和，未做列归一化，单格上限为 6。相似行提示当前统计下的行为重复；不同颜色不自动意味着需要不同应对策略。",
                     "Rows are candidates with completed evaluations; columns are North, South, West and East occupied by the biased role at successful collection. Colors and values show the sum of the two placement means without column normalization; a cell is bounded by six. Similar rows indicate similarity under these statistics. Color differences do not automatically imply a need for different response strategies.", "figcaption") + '</figure>'
    if candidates:
        body += text("Replacement controls", "Replacement controls", "h3")
        rows = []
        for item in candidates:
            for key, label in CONDITIONS[1:]:
                case = item["evaluation"].get("conditions", {}).get(key)
                if not case:
                    continue
                rows.append(((str(item["entry"]["candidate_id"]),)*2, (label,)*2,
                    (integer(case.get("n_episodes")),)*2, (number(case.get("mean_food_collected")),)*2,
                    (percent(case.get("success_rate")),)*2))
        body += '<details><summary>' + text("逐 candidate 的 NOOP / random 对照", "Per-candidate NOOP / random controls") + '</summary>'
        body += table((("Candidate",)*2, ("Condition",)*2, ("Episodes",)*2, ("Mean food",)*2, ("Full completion",)*2), rows) + '</details>'
    if selection:
        body += text("保存的 selection 结果", "Saved selection result", "h3")
        body += text(f"Selected candidate IDs：{', '.join(map(str, selected_ids)) or '—'}。selection order 和 duplicate groups 保存在 selection.json；selection 不是合作质量认证。",
                     f"Selected candidate IDs: {', '.join(map(str, selected_ids)) or '—'}. The selection order and duplicate groups are stored in selection.json; selection is not a certification of cooperation quality.", "p")
        if "duplicate_groups" in selection:
            body += '<pre>' + escape(json.dumps(selection["duplicate_groups"], ensure_ascii=False, indent=2)) + '</pre>'

    body += '</section><section id="evidence">' + text(sections[3][1], sections[3][2], "h2")
    evidence = [(("公共检查", "Shared checks"),
        (f"tests={integer(tests.get('tests_run'))}; failures={integer(tests.get('failures'))}; errors={integer(tests.get('errors'))}; successful={tests.get('successful', '—')}",)*2),
        (("Execution",)*2, (str(speed.get("execution", "persistent sequential protocol; measurements pending")),)*2)]
    if "tests_once" in speed:
        evidence.append((("仅执行一次公共检查", "Shared checks executed once"), (str(speed["tests_once"]),)*2))
    for key, zh, en in (("checks_seconds", "公共检查耗时", "Shared-check elapsed time"),
                         ("cold_update_seconds", "首次 update 耗时", "First-update elapsed time"),
                         ("warm_update_seconds_median", "稳态 update 耗时中位数", "Median warm-update elapsed time")):
        if finite(speed.get(key)):
            evidence.append(((zh, en), (f"{number(speed[key], 4)} seconds",)*2))
    if "same_input_state_and_metrics_exact" in speed:
        evidence.append((("同输入下完整 state 与 metrics 一致", "Exact state and metrics for the same input"),
                         (str(speed["same_input_state_and_metrics_exact"]),)*2))
    if finite(speed.get("estimated_training_only_total_seconds")):
        evidence.append((("整批训练部分耗时估计", "Estimated training-only time for the population"),
                         (f"{number(speed['estimated_training_only_total_seconds'] / 60, 1)} minutes",)*2))
    for index, (_, monitor) in enumerate(monitors, 1):
        evidence.append(((f"GPU monitor {index}",)*2,
            (f"sampled worker peak={integer(monitor.get('sampled_process_peak_mib'))} MiB; sampled project peak={integer(monitor.get('sampled_project_peak_mib'))} MiB; shared budget={integer(monitor.get('effective_budget_mib', monitor.get('budget_mib')))} MiB; exit={monitor.get('returncode', '—')}",)*2))
    body += table((("证据", "Evidence"), ("保存的记录", "Saved record")), evidence)
    if speed:
        body += '<details><summary>' + text("保存的提速测量与验证记录", "Saved speed measurements and validation") + '</summary><pre>' + escape(json.dumps(speed, ensure_ascii=False, indent=2)) + '</pre></details>'
    if finite(speed.get("estimated_training_only_total_seconds")):
        body += text("整批训练部分耗时由已测 update 时间外推，不包含 evaluation 与文件操作，不能作为整批任务已经测得的总耗时。当前没有据此宣称整批加速倍数。",
                     "The training-only estimate extrapolates measured update timing and excludes evaluation and file operations. It is not a measured end-to-end population runtime, and no population-wide speedup factor is claimed from it.", "p")
    body += text("速度比较须区分首次 compilation、稳态 update、检查和 evaluation。复用 JIT 能减少重复开销，但不能把估计的节省称为已测 speedup。GPU peak 是采样峰值，实际准入仍依据共享预算及已有任务的预留。",
                 "Speed comparisons must separate first compilation, steady updates, checks and evaluation. Reusing JIT removes repeated overhead, but estimated savings are not measured speedups. GPU peaks are sampled maxima; admission still uses the shared budget and reservations for existing jobs.", "p")
    if status.get("status") == "failed":
        body += '<div class="note">' + text("本次运行记录了 failure，后续 candidates 不应被视为已完成；已有结果须结合 failure 日志审查。",
                     "This run records a failure. Subsequent candidates must not be regarded as completed, and existing results should be reviewed with the failure log.", "p") + '</div>'
    body += text("完成规定步数不等于 convergence；完整采集的高分也不等于能与未见 partners 合作。NOOP 对照为零部分来自 force_coop 的任务定义，不能单独证明方法优越。应保留失败 cases、低分 candidates 和相似 event vectors，并进一步开展 cross-play 与多 seed 验证。本轮没有训练 HSP Stage 2 ego 或 MEP 混合库，也没有证明 NEST 的两层 motivation。",
                 "Reaching the step budget does not establish convergence, and high collection scores do not establish cooperation with unseen partners. Zero NOOP-control scores partly follow from force_coop and cannot alone establish superiority. Retain failures, low-scoring candidates and similar event vectors, then conduct cross-play and multi-seed validation. This experiment does not train HSP Stage 2 ego or the MEP mixed pool, nor does it establish NEST's two-level motivation.", "p")
    body += text("可追溯记录", "Traceable records", "h3")
    paths = [run_dir / name for name in ("protocol.json", "manifest.json", "tests.json", "speed.json", "status.json", "selection.json")]
    paths += [path for path, _ in monitors] + [item["evaluation_path"] for item in candidates]
    paths += [ROOT / "configs/lbf_hsp_population.json", ROOT / "docs/lbf-hsp-population.md",
              ROOT / "scripts/run_lbf_hsp_population.py", ROOT / "lbf_gpu/population_rewards.py",
              ROOT / "lbf_gpu/population_training.py", ROOT / "lbf_gpu/population_evaluation.py"]
    if fig:
        paths.append(fig)
    body += '<ul>' + ''.join('<li><a href="' + escape(os.path.relpath(path, output.parent), quote=True) + '">' + escape(str(path.relative_to(ROOT))) + '</a></li>' for path in paths if path.exists()) + '</ul>'
    command = f'source scripts/lbf-env.sh\n"$LBF_PYTHON" -B scripts/export_lbf_population_report.py --run-dir {run_dir.relative_to(ROOT)} --output {output.relative_to(ROOT)}'
    body += '<pre><code>' + escape(command) + '</code></pre>'
    if warnings:
        body += '<details><summary>' + text("未完整导入的记录", "Records not fully imported") + '</summary><pre>' + escape('\n'.join(warnings)) + '</pre></details>'
    body += '</section></main></div><footer>' + text(f"报告生成时间：{generated}。数据仅来自保存的实验记录。",
        f"Report generated: {generated}. All data come from persisted experiment records.") + '</footer></div>'
    compact = dict(format="lbf-hsp-population-report-v1", generated_at_utc=generated,
        run_dir=str(run_dir.relative_to(ROOT)), expected_candidates=expected, displayed_candidates=len(candidates),
        target_environment_steps=target, population_config=population, base_config=base,
        candidates=[dict(candidate_id=item["entry"]["candidate_id"], seed=item["entry"].get("seed"),
                         preferred_side=item["entry"].get("preferred_side"), hidden_weight=item["entry"].get("hidden_weight"),
                         environment_steps=item["entry"]["environment_steps"], selection_vector=item["selection_vector"],
                         conditions={key: compact_condition(case) for key, case in item["evaluation"].get("conditions", {}).items()},
                         evaluation_path=str(item["evaluation_path"].relative_to(ROOT))) for item in candidates],
        selection=selection, speed=speed, tests=tests,
        source_sha256=protocol.get("source_sha256", {}), warnings=warnings)
    script = "document.getElementById('language').addEventListener('click',()=>{const root=document.documentElement;const en=root.dataset.lang!=='en';root.dataset.lang=en?'en':'zh';root.lang=en?'en':'zh-CN';document.getElementById('language').textContent=en?'中文':'English';document.title=en?'LBF · HSP population':'LBF · HSP 队友集';});"
    encoded = json.dumps(compact, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = '<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LBF · HSP 队友集</title><style>' + STYLE + '</style></head><body>' + body + '<script id="report-data" type="application/json">' + encoded + '</script><script>' + script + '</script></body></html>\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(html)
    temporary.replace(output)
    return dict(output=str(output), sections=4, displayed_candidates=len(candidates),
                expected_candidates=expected, selection_imported=bool(selection), warnings=len(warnings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.run_dir, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
