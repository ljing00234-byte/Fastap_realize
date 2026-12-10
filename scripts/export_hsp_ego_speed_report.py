"""Render a local bilingual ego execution benchmark report using CPU-only JSON IO.

Reads benchmark result/monitor files and an optional decision.json. It neither
reads live training progress nor publishes a website. Incomplete runs never
receive final timing or equivalence conclusions.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import json
import math
import os
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "outputs/hsp_ego_speed_20261210"
DEFAULT_OUTPUT = ROOT / "reports/hsp-ego-speed/index.html"
MISSING = ("尚无完整结果", "No complete result")
PAIRED_DESIGN = "same_worker_same_input_paired_updates_along_baseline_states"


def text(zh, en=None, tag="span", attributes=""):
    return (f'<{tag}{(" " + attributes) if attributes else ""}>'
            f'<span class="zh">{escape(str(zh))}</span>'
            f'<span class="en" lang="en">{escape(str(zh if en is None else en))}</span></{tag}>')


def table(headers, rows, caption):
    return ('<div class="table-wrap"><table>' + text(*caption, "caption") + '<thead><tr>'
            + ''.join(text(*header, "th", 'scope="col"') for header in headers)
            + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(text(*cell, "td") if isinstance(cell, tuple)
                                      else text(cell, tag="td") for cell in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')


def read_json(path, issues):
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("JSON object required")
        return value
    except (OSError, ValueError) as error:
        issues.append(f"{path.name}: {type(error).__name__}: {error}")
        return {}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def complete_result(result):
    rows, repeats = result.get("rows", []), result.get("repeats")
    if not (result.get("status") == "complete" and type(repeats) is int and repeats > 0
            and len(rows) == repeats and [row.get("index") for row in rows] == list(range(1, repeats + 1))):
        return False
    if result.get("design") == PAIRED_DESIGN:
        medians = result.get("median_seconds", {})
        return (result.get("candidate_continuous_updates") is False
                and result.get("next_round_state_source") == "first_baseline_output_only"
                and all(positive(medians.get(name))
                        and all(positive(row.get("compute_seconds", {}).get(name)) for row in rows)
                        and math.isclose(medians[name], statistics.median(row["compute_seconds"][name] for row in rows),
                                         rel_tol=1e-9, abs_tol=1e-12)
                        for name in ("baseline", "baseline_repeat", "candidate")))
    return (all(positive(row.get("compute_seconds")) for row in rows)
            and positive(result.get("median_seconds"))
            and math.isclose(result["median_seconds"], statistics.median(row["compute_seconds"] for row in rows),
                             rel_tol=1e-9, abs_tol=1e-12))


def load_runs(source):
    runs, issues = [], []
    for directory in sorted(source.glob("*")):
        if not directory.is_dir():
            continue
        path = directory / "result.json"
        if not path.is_file():
            path = directory / "metadata.json"
        if not path.is_file():
            continue
        result = read_json(path, issues)
        monitors = [(p, read_json(p, issues)) for p in sorted(directory.glob("launches/*/monitor.json"))]
        peaks = [d["sampled_process_peak_mib"] for _, d in monitors if positive(d.get("sampled_process_peak_mib"))]
        runs.append(dict(name=directory.name, directory=directory, result_path=path, result=result,
                         complete=complete_result(result), peak_mib=max(peaks) if peaks else None,
                         monitors=monitors))
    decision_path = source / "decision.json"
    decision = read_json(decision_path, issues) if decision_path.is_file() else None
    return runs, decision, issues


def compatible(left, right):
    keys = ("checkpoint_sha256", "protocol_sha256", "configuration", "mode", "initial_state_digest")
    return all(key in left and key in right and left[key] == right[key] for key in keys)


def reference_for(run, runs):
    return next((other for other in runs if other["complete"]
                 and other["result"].get("variant") == "baseline"
                 and compatible(run["result"], other["result"])), None)


def outcome(run, decision):
    if not run["complete"]:
        return ("未完成；不作最终判断", "Incomplete; no final conclusion")
    if decision is None or "adopted_variant" not in decision:
        return ("测量完成；待决策", "Measured; decision pending")
    if run["result"].get("variant") == decision["adopted_variant"]:
        return ("采用", "Adopted")
    if run["result"].get("variant") == "baseline":
        return ("比较基准", "Reference")
    return ("未采纳", "Not adopted")


def agreement(run, key, *, trace=False):
    if not run["complete"]:
        return MISSING
    result = run["result"]
    if result.get("variant") == "baseline" and not result.get("comparison"):
        return ("reference；不作自比较", "Reference; no self-comparison")
    if trace and result.get("mode") == "ppo":
        return ("不适用：仅 PPO", "Not applicable: PPO only")
    values = [row.get("comparison", {}).get(key) for row in result["rows"]]
    if any(type(value) is not bool for value in values):
        return ("缺少逐 update 比较", "Per-update comparison unavailable")
    passed = sum(values)
    return (f"{passed}/{len(values)} 一致", f"{passed}/{len(values)} matched")


def paired_agreement(run, label, field):
    if not run["complete"]:
        return MISSING
    values = []
    for row in run["result"]["rows"]:
        if field == "trace":
            values.append(row.get("audit", {}).get(f"{label}_trace_exact"))
        else:
            comparison = row.get(f"{label}_comparison", {})
            values.append(comparison.get("all_environment_rng_assignments_exact") if field == "environment"
                          else comparison.get("all_leaves", {}).get("within_tolerance"))
    if any(type(value) is not bool for value in values):
        return ("逐轮数据不完整", "Incomplete per-round evidence")
    return (f"{sum(values)}/{len(values)} 一致", f"{sum(values)}/{len(values)} matched")


def local_link(path, output, label):
    return f'<a href="{escape(os.path.relpath(path, output.parent), quote=True)}">{escape(label)}</a>'


def section(number, identifier, zh, en):
    return f'<section id="{identifier}"><div class="section-title"><span class="number">{number}</span>' + text(zh, en, "h2") + '</div>'


STYLE = """
:root{color-scheme:light;--ink:#292238;--muted:#6c617c;--purple:#6842a3;--line:#e5dcef;--paper:#fff;--soft:#f5effc}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:28px}body{margin:0;background:#f8f6fb;color:var(--ink);font:16px/1.8 system-ui,-apple-system,'Segoe UI',sans-serif}
.en{display:none}html[data-lang=en] .en{display:initial}html[data-lang=en] .zh{display:none}a{color:var(--purple);text-underline-offset:3px;overflow-wrap:anywhere}
.shell{max-width:1260px;margin:auto;padding:42px 28px 64px}.topline{display:flex;align-items:center;justify-content:space-between;gap:20px;color:var(--muted);font-size:13px;letter-spacing:.04em}
button{background:white;border:1px solid #c9b5e0;border-radius:30px;padding:9px 17px;color:var(--purple);font:inherit;cursor:pointer}button:focus-visible,a:focus-visible{outline:3px solid #b291d8;outline-offset:4px}
header{padding:28px 0 34px;border-bottom:1px solid var(--line)}h1{font-size:clamp(29px,4vw,43px);line-height:1.3;letter-spacing:-.025em;margin:12px 0 20px;max-width:920px}header p{max-width:900px;color:var(--muted)}
.layout{display:grid;grid-template-columns:220px minmax(0,1fr);gap:38px;margin-top:36px}nav{position:sticky;top:24px;align-self:start;padding:18px 19px;background:#f0e9f8;border-radius:14px;font-size:14px}nav a{display:block;text-decoration:none;padding:10px 0}nav strong{font-weight:650}section{background:var(--paper);border:1px solid var(--line);border-radius:17px;padding:27px 30px;margin-bottom:25px}
.section-title{display:flex;align-items:center;gap:13px}.number{background:var(--soft);border-radius:9px;color:var(--purple);padding:3px 12px;font-weight:700}h2{font-size:24px;line-height:1.45;margin:0}h3{font-size:18px;margin-top:26px}p{margin:16px 0}.note{background:var(--soft);border-left:3px solid #9a75c7;padding:13px 18px;border-radius:0 8px 8px 0}.muted{color:var(--muted);font-size:14px}
.table-wrap{overflow:auto;margin:22px 0}table{border-collapse:collapse;width:100%;font-size:14px}caption{text-align:left;color:var(--muted);padding-bottom:12px}th{background:#f6f1fb;color:#4f3672;text-align:left;font-weight:650}th,td{padding:13px 15px;border-bottom:1px solid var(--line);vertical-align:top;min-width:108px}th:first-child,td:first-child{min-width:145px}code{font-size:.88em;background:#f1ebf7;padding:2px 5px;border-radius:4px;overflow-wrap:anywhere}details{margin-top:20px}summary{cursor:pointer;color:var(--purple)}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;background:#f6f2fa;padding:16px;border-radius:8px}.sources{font-size:13px;line-height:1.9}.sources li{margin:9px 0}footer{color:var(--muted);font-size:13px;border-top:1px solid var(--line);padding-top:22px}
@media(max-width:850px){.shell{padding:25px 16px}.layout{grid-template-columns:1fr;gap:20px}nav{position:static;display:flex;flex-wrap:wrap;gap:5px 20px}nav strong{width:100%}section{padding:23px 18px}h2{font-size:21px}}
@media print{body{background:white}.shell{padding:0}.layout{display:block}nav,button{display:none}section{break-inside:avoid;border:0;padding:15px 0}a{color:inherit}}
"""


def build(source=DEFAULT_SOURCE, output=DEFAULT_OUTPUT):
    source, output = Path(source).resolve(), Path(output).resolve()
    source.relative_to(ROOT)
    output.relative_to(ROOT)
    runs, decision, issues = load_runs(source)
    paired = [run for run in runs if run["result"].get("design") == PAIRED_DESIGN]
    independent = [run for run in runs if run not in paired]
    timestamp = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M %Z")
    title = "HSP ego：训练执行效率检验"
    english = "HSP ego: training execution efficiency"
    body = '<div class="shell"><div class="topline">' + text("实验方法与证据", "METHODS AND EVIDENCE")
    body += '<button type="button" id="language" aria-label="Switch between Chinese and English">English</button></div><header>'
    body += text(title, english, "h1")
    body += text("在保持实验设置的前提下，比较 execution variants 的计算时间、数值一致性与显存需求。本报告中的 benchmark 用于执行效率检验，不用于判断合作能力或 convergence。",
                 "Execution variants are compared for compute time, numerical agreement and GPU memory while preserving the experimental configuration. These benchmarks evaluate execution efficiency, not cooperation capability or convergence.", "p")
    body += '</header><div class="layout"><nav aria-label="Contents">' + text("目录", "Contents", "strong")
    headings = [("method", "问题与方法", "Question and methods"), ("measurements", "测量", "Measurements"),
                ("checks", "检验", "Validation"), ("decision", "采用决策和局限", "Adoption and limitations")]
    for index, (identifier, zh, en) in enumerate(headings, 1):
        body += f'<a href="#{identifier}">' + text(f"{index:02d}　{zh}", f"{index:02d}  {en}") + '</a>'
    body += '</nav><main>'

    body += section("01", "method", "问题与方法", "Question and methods")
    body += text("本次检验关注：在不改变 PPO 设置、reward shaping、伙伴池和训练总步数的条件下，是否能够缩短一次 update 的执行时间。候选实现必须同时满足速度、状态一致性和 GPU 预算要求，才具备采用条件。",
                 "The question is whether execution time per update can be reduced without changing PPO settings, reward shaping, the partner pool or the total training budget. Adoption requires evidence for speed, state agreement and compliance with the GPU budget.", "p")
    baseline = next((run for run in runs if run["complete"] and run["result"].get("variant") == "baseline" and run["result"].get("mode") == "full"), None)
    if baseline:
        result = baseline["result"]
        config, gpu = result.get("configuration", {}), result.get("gpu", {})
        ppo = config.get("ppo", {})
        body += table([("条件", "Condition"), ("记录值", "Recorded value")], [
            [("环境与伙伴池", "Environment and partner pool"), f"{config.get('layout', '—')}; {config.get('partner_count', '—')} frozen partners"],
            [("并行环境与 rollout", "Parallel environments and rollout"), f"{ppo.get('num_envs', '—')} × {ppo.get('rollout_length', '—')} steps"],
            [("PPO / recurrent chunk", "PPO / recurrent chunk"), f"{ppo.get('update_epochs', '—')} epochs; {ppo.get('num_minibatches', '—')} minibatch; chunk {config.get('recurrent_chunk_length', '—')}"],
            [("起始 checkpoint", "Starting checkpoint"), f"update {result.get('initial_update_count', '—')}; {result.get('initial_environment_steps', '—')} environment steps"],
            [("设备", "Device"), f"physical GPU {gpu.get('physical_index', '—')} · {gpu.get('name', '—')}"],
        ], ("从完整 baseline 记录读取的条件；不同条件的运行不直接计算相对速度。", "Conditions read from the completed baseline; runs with different conditions are not assigned a relative speed."))
    else:
        body += text("尚无完整 baseline；实验条件将在对应记录可用后填入。", "No complete baseline is available; its conditions will be populated when recorded.", "p", 'class="note"')
    body += text("full 模式从同一 checkpoint 开始，连续执行指定数量的 updates。计时包含 JIT 函数和同步等待，排除 warmup、额外 rollout audit、host transfer、hashing 和文件写入。rollout 与 PPO 的独立计时仅用于定位开销，不能相加得到完整 update 时间。",
                 "Full mode starts from the same checkpoint and advances the specified number of consecutive updates. Timing includes the JIT function and synchronization, excluding warmup, additional rollout audits, host transfers, hashing and file IO. Separate rollout and PPO timings are localization aids and are not an additive breakdown of a full update.", "p")
    body += '</section>'

    body += section("02", "measurements", "测量", "Measurements")
    rows = []
    for run in independent:
        result = run["result"]
        reference = reference_for(run, runs) if run["complete"] else None
        relative = f"{reference['result']['median_seconds'] / result['median_seconds']:.3f}×" if reference else "—"
        count = len(result.get("rows", []))
        rows.append([f"{run['name']} · {result.get('variant', 'unknown')}", result.get("mode", "—"),
                     f"{count}/{result.get('repeats', '—')}",
                     f"{result['median_seconds']:.6f}" if run["complete"] else MISSING,
                     relative, f"{run['peak_mib']:,.0f}" if run["peak_mib"] is not None else ("未记录", "Not recorded"),
                     outcome(run, decision)])
    body += table([("运行与 variant", "Run and variant"), ("计时范围", "Scope"), ("记录数量", "Records"),
                   ("median / s", "Median / s"), ("相对 baseline", "Relative to baseline"),
                   ("采样峰值 / MiB", "Sampled peak / MiB"), ("结果状态", "Interpretation")], rows or [["—", "—", "—", MISSING, "—", "—", MISSING]],
                  ("相对速度 = baseline median ÷ candidate median；大于 1 表示 candidate 用时更短。", "Relative speed = baseline median / candidate median; values above 1 indicate lower candidate time."))
    body += text("GPU memory 为 monitor 采样到的该 benchmark 进程峰值，可能遗漏采样间的瞬时峰值。未完成运行的峰值仅表示已观察到的下界。未填写最终时间或等价性结论，不代表候选实现失败。",
                 "GPU memory is the benchmark process peak sampled by the monitor and may miss transient peaks. For incomplete runs it is only the maximum observed so far. Missing final timing or equivalence results do not imply a failed candidate.", "p", 'class="muted"')
    if paired:
        body += text("相同输入的 paired timing", "Paired timing at identical inputs", "h3")
        paired_times = []
        for run in paired:
            result = run["result"]
            medians = result.get("median_seconds", {}) if run["complete"] else {}
            paired_times.append([f"{run['name']} · {result.get('variant', '—')}",
                                 f"{len(result.get('rows', []))}/{result.get('repeats', '—')}",
                                 *[f"{medians[name]:.6f}" if name in medians else MISSING
                                   for name in ("baseline", "baseline_repeat", "candidate")],
                                 f"{medians['baseline'] / medians['candidate']:.3f}×" if medians else "—",
                                 f"{run['peak_mib']:,.0f}" if run["peak_mib"] is not None else "—"])
        body += table([("运行与 candidate", "Run and candidate"), ("paired rounds", "Paired rounds"),
                       ("baseline / s", "Baseline / s"), ("baseline repeat / s", "Baseline repeat / s"),
                       ("candidate / s", "Candidate / s"), ("相对速度", "Relative speed"),
                       ("采样峰值 / MiB", "Sampled peak / MiB")], paired_times,
                      ("各列为同一进程、共同输入下的 median；固定调用顺序可能影响计时。",
                       "Medians use a single process and common inputs; fixed call order may bias timing."))
    body += text("辅助证据：正式训练中的 host 开销", "Supporting evidence: host overhead in formal training", "h3")
    body += table([("测量项", "Measurement"), ("结果", "Value")], [
        [("checkpoint 区间", "Checkpoint interval"), "update 250 → 1500; 1,250 updates"],
        [("实际 wall time", "Observed wall time"), "344.986657 s"],
        [("累计 update_seconds", "Summed update_seconds"), "340.236049 s"],
        [("未计入 update_seconds 的时间", "Time outside update_seconds"), "4.750608 s; 3.800486 ms/update; 1.377041%"],
    ], ("基于 train_001 的 checkpoint 文件时间戳和 metrics.jsonl，记录于 2026-12-10。", "Calculated from train_001 checkpoint file timestamps and metrics.jsonl on 2026-12-10."))
    body += text("该差值包含 host 检查、日志、checkpoint 写入及调度等开销，也受到时间戳边界误差影响；它不是单独的 IO profiling。此区间约 1.38% 的比例说明，仅减少 host 端工作难以获得较大加速，不能将差值全部归因于某一个函数。",
                 "The difference includes host checks, logging, checkpoint IO and scheduling, with timestamp boundary uncertainty. It is not an isolated IO profile. The approximately 1.38% share in this interval limits the gain available from host-only changes and cannot be attributed entirely to any one function.", "p")
    body += '</section>'

    body += section("03", "checks", "检验", "Validation")
    checks = []
    for run in independent:
        result = run["result"]
        tolerance = result.get("tolerance", {})
        checks.append([run["name"], result.get("mode", "—"),
                       agreement(run, "trace_exact", trace=True), agreement(run, "within_tolerance"),
                       agreement(run, "full_state_exact"),
                       f"rtol={tolerance.get('rtol', '—')}; atol={tolerance.get('atol', '—')}"])
    body += table([("运行", "Run"), ("范围", "Scope"), ("rollout audit：exact", "Rollout audit: exact"),
                   ("数值容差内", "Within numerical tolerance"), ("完整 state：exact", "Full state: exact"),
                   ("float 容差", "Float tolerance")], checks or [["—", "—", MISSING, MISSING, MISSING, "—"]],
                  ("计数表示该运行与 reference 满足对应一致性标准的次数；差异本身不能直接归因于优化。full 模式的 20 次比较是连续 updates，不是 20 个独立 seed。",
                   "Counts indicate agreement with the reference under each criterion; differences alone cannot be attributed to the optimization. Twenty comparisons in full mode are consecutive updates, not twenty independent seeds."))
    repeated_baseline_differs = any(run["complete"] and run["result"].get("variant") == "baseline"
                                   and run["result"].get("comparison", {}).get("within_tolerance") is False
                                   for run in runs)
    if repeated_baseline_differs:
        body += text("必要的对照：重复执行 baseline 也出现了连续 updates 的数值和 trajectory 分歧。这说明现有执行路径存在重复运行的数值变动；其来源尚未完全查明。因此，candidate 与 baseline 的多步差异不能直接解释为优化引入的错误，需要先测量 baseline 自身的重复差异。",
                     "Essential control: a repeated baseline also diverged numerically and in trajectory over consecutive updates. The existing execution path therefore exhibits repeat-run numerical variation whose source has not been fully established. Multi-update candidate differences from baseline cannot directly be interpreted as optimization errors; baseline repeatability must first be measured.", "p", 'class="note"')
    body += text("补充检验采用 paired comparison：每轮给 baseline 重复运行和 candidate 完全相同的输入状态，比较 candidate 单次 update 的差异与 baseline 自身重复差异。随后仅由 baseline 推进下一轮输入。即使完成 20 轮，该设计也只是 20 个共同输入下的单次 update 检验，不能表述为 candidate 连续训练 20 次 updates 已达到等价。",
                 "The supplementary paired comparison gives repeated baseline executions and the candidate exactly the same incoming state in each round, comparing candidate single-update differences against baseline repeat-run differences. Only baseline advances the input for the next round. Even twenty completed rounds constitute single-update tests at twenty shared inputs, not equivalence of twenty consecutive candidate training updates.", "p")
    if paired:
        paired_checks = []
        for run in paired:
            for label in ("baseline_repeat", "candidate"):
                paired_checks.append([run["name"], label, paired_agreement(run, label, "trace"),
                                      paired_agreement(run, label, "numerical"),
                                      paired_agreement(run, label, "environment")])
        body += table([("paired 运行", "Paired run"), ("比较对象", "Compared output"),
                       ("rollout audit：exact", "Rollout audit: exact"),
                       ("完整输出在容差内", "Full output within tolerance"),
                       ("environment / RNG / assignments：exact", "Environment / RNG / assignments: exact")],
                      paired_checks, ("两种输出均与该轮第一次 baseline 的输出比较。", "Both outputs are compared against the first baseline output in the same round."))
        for run in paired:
            if not run["complete"]:
                continue
            groups = sorted({group for row in run["result"]["rows"] for group in row.get("observed_numerical_floor", {})})
            floor_rows = []
            for group in groups:
                values = [row.get("observed_numerical_floor", {}).get(group) for row in run["result"]["rows"]]
                if any(value is None for value in values):
                    continue
                floor_rows.append([group, f"{max(value['baseline_repeat_max_abs'] for value in values):.6g}",
                                   f"{max(value['candidate_max_abs'] for value in values):.6g}",
                                   f"{sum(value['candidate_exceeds_observed_repeat_max'] is True for value in values)}/{len(values)}"])
            if floor_rows:
                body += table([("state / metrics 分组", "State / metrics group"),
                               ("baseline repeat 最大绝对差", "Baseline repeat max absolute difference"),
                               ("candidate 最大绝对差", "Candidate max absolute difference"),
                               ("candidate 差异更大的轮数", "Rounds with larger candidate difference")], floor_rows,
                              (f"{run['name']}：各分组在所有已完成轮次中的最大绝对差；不同分组量纲不同。",
                               f"{run['name']}: maximum absolute differences across completed rounds; group scales differ."))
        body += text("每轮仅有一次相同输入的 baseline repeat，因此 observed numerical floor 是本次观察，不是统计上确定的容差界限。candidate 的差异大于或小于这一观察值，都不能单独证明存在错误或已经等价。",
                     "There is only one same-input baseline repeat per round. The observed numerical floor is therefore an observation, not a statistically established tolerance bound. Candidate differences above or below it cannot by themselves establish an error or equivalence.", "p", 'class="note"')
    body += text("trajectory 检验来自额外执行的 rollout audit，比较双方 actions、observations、RNG 等字段。该 audit 使用独立编译的执行图，因此不能据此声称正式训练内部所有不可见中间量均为 bitwise identical。完整 training state 和 metrics 的数值比较是另一项证据。",
                 "Trajectory checks use an additional rollout audit comparing both agents' actions, observations, RNG and related fields. The audit is separately compiled, so it does not establish bitwise identity of every inaccessible intermediate in production training. Numerical comparison of the complete training state and metrics provides separate evidence.", "p")
    body += text("within tolerance 与 bitwise exact 是不同结论。即使 20 次 updates 的有限检验通过，也只能支持该 checkpoint 和测试条件下的一致性；不能自动外推到所有 seed 或整个训练过程。",
                 "Agreement within tolerance and bitwise identity are different claims. Passing a finite twenty-update test supports agreement for that checkpoint and test conditions; it does not automatically generalize to all seeds or the entire training trajectory.", "p", 'class="note"')
    body += '</section>'

    body += section("04", "decision", "采用决策和局限", "Adoption and limitations")
    if decision is None or "adopted_variant" not in decision:
        body += text("采用决策尚未记录。本报告保留已完成的测量结果，并等待 decision.json 中的明确结论。",
                     "No adoption decision has been recorded. Completed measurements are retained, pending an explicit conclusion in decision.json.", "p", 'class="note"')
    else:
        adopted = decision.get("adopted_variant")
        body += text(f"采用记录：{adopted if adopted is not None else '未采用优化 variant'}。",
                     f"Recorded decision: {adopted if adopted is not None else 'no optimization variant adopted'}.", "p", 'class="note"')
        body += text(decision.get("reason_zh", "未提供中文决策依据。"),
                     decision.get("reason_en", "No English decision rationale was supplied."), "p")
        if decision.get("active_run"):
            body += text(f"对应训练记录：{decision['active_run']}。该路径用于追溯采用决策，不表示训练已经完成。",
                         f"Associated training record: {decision['active_run']}. This path traces the decision and does not indicate completed training.", "p", 'class="muted"')
        estimate = decision.get("estimate")
        if estimate is not None:
            if isinstance(estimate, dict) and ("summary_zh" in estimate or "summary_en" in estimate):
                body += text(estimate.get("summary_zh", "中文时间估计未提供。"), estimate.get("summary_en", "No English timing estimate was supplied."), "p")
            else:
                body += '<details>' + text("决策中的时间估计记录", "Timing estimate recorded in the decision", "summary")
                body += '<pre>' + escape(json.dumps(estimate, ensure_ascii=False, indent=2)) + '</pre></details>'
    body += text("局限：短时 benchmark 反映当前硬件、checkpoint 和执行设置下的计算效率。它不能代替长期 learning curve、多个 training seeds 或最终 evaluation，也不能单独支持 NEST 关于策略差异和执行差异的 motivation。训练时间估计还需考虑正式运行中的资源波动及最终 evaluation。",
                 "Limitations: short benchmarks characterize compute efficiency for the tested hardware, checkpoint and execution settings. They do not replace long-run learning curves, multiple training seeds or final evaluation, and do not independently support the NEST motivation concerning decision and execution differences. Training time estimates must also allow for resource variability and final evaluation.", "p")
    body += text("数据与复验入口", "Data and reproducibility", "h3") + '<ul class="sources">'
    for run in runs:
        body += '<li>' + local_link(run["result_path"], output, f"{run['name']}/result")
        for index, (path, _) in enumerate(run["monitors"], 1):
            body += ' · ' + local_link(path, output, f"monitor {index}")
        body += '</li>'
    if (source / "decision.json").is_file():
        body += '<li>' + local_link(source / "decision.json", output, "decision.json") + '</li>'
    for path, label in [(ROOT / "outputs/hsp_ego_biased18_20261210/train_001/metrics.jsonl", "host interval: metrics.jsonl"),
                        (ROOT / "scripts/benchmark_hsp_ego_speed.py", "benchmark_hsp_ego_speed.py"),
                        (ROOT / "scripts/export_hsp_ego_speed_report.py", "export_hsp_ego_speed_report.py")]:
        body += '<li>' + local_link(path, output, label) + '</li>'
    body += '</ul>'
    if issues:
        body += text("部分记录无法读取；对应数据未用于最终结论。", "Some records could not be read and were excluded from final conclusions.", "p")
        body += '<details>' + text("读取说明", "Read diagnostics", "summary") + '<pre>' + escape('\n'.join(issues)) + '</pre></details>'
    body += '</section></main></div><footer>' + text(f"本地报告 · 生成于 {timestamp} · 无外部网络依赖", f"Local report · Generated {timestamp} · No external network dependencies") + '</footer></div>'
    script = """const button=document.getElementById('language');function language(value){document.documentElement.dataset.lang=value;document.documentElement.lang=value==='en'?'en':'zh-CN';button.textContent=value==='en'?'中文':'English';try{localStorage.setItem('hsp-speed-lang',value)}catch(e){}}button.addEventListener('click',()=>language(document.documentElement.dataset.lang==='en'?'zh':'en'));try{language(localStorage.getItem('hsp-speed-lang')==='en'?'en':'zh')}catch(e){language('zh')}"""
    html = '<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + escape(title + " | " + english) + '</title><style>' + STYLE + '</style></head><body>' + body + '<script>' + script + '</script></body></html>'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".html.tmp")
    temporary.write_text(html)
    temporary.replace(output)
    return dict(output=str(output), benchmark_records=len(runs), complete_records=sum(run["complete"] for run in runs),
                decision_loaded=decision is not None, read_issues=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
