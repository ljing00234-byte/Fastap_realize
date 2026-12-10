"""Render the bilingual LBF HSP pilot report from saved evidence only.

Uses saved JSON and Matplotlib Agg for standalone scientific figures. It never
loads a policy, initializes an ML framework, simulates a game or trains an agent.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from html import escape
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "outputs/lbf_hsp_first_20261210_v2"
DEFAULT_OUTPUT = ROOT / "reports/lbf-hsp/index.html"
CONDITIONS = (
    ("trained_pair", "candidate + adaptive partner", "candidate + adaptive partner"),
    ("candidate_with_noop", "candidate + NOOP", "candidate + NOOP"),
    ("candidate_with_random", "candidate + random", "candidate + random"),
    ("adaptive_with_noop", "NOOP + adaptive partner", "NOOP + adaptive partner"),
    ("adaptive_with_random", "random + adaptive partner", "random + adaptive partner"),
)


def text(zh, en, tag="span"):
    return (f'<{tag}><span class="zh">{escape(str(zh))}</span>'
            f'<span class="en" lang="en">{escape(str(en))}</span></{tag}>')


def table(headers, rows):
    return ('<div class="table-wrap"><table><thead><tr>'
            + ''.join(text(*header, "th") for header in headers)
            + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(text(*cell, "td") for cell in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def number(value, decimals=3):
    return f"{value:,.{decimals}f}" if finite(value) else "—"


def integer(value):
    return f"{int(value):,}" if finite(value) else "—"


def percent(value):
    return f"{100 * value:.2f}%" if finite(value) else "—"


def read_json(path, warnings):
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data
    except (OSError, ValueError) as error:
        warnings.append(f"{path.relative_to(ROOT)}: {error}")
        return {}


def read_metrics(path, warnings):
    if not path.exists():
        return []
    rows = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            rows.append(row)
        except ValueError:
            warnings.append(f"{path.relative_to(ROOT)}:{index}: incomplete or invalid record omitted")
    return rows


def compact_evaluation(data):
    """Keep summary evidence, never raw trajectories or full episode records."""
    keys = ("seed", "training_seed", "environment_steps", "episodes_per_role",
            "episodes_per_condition", "evaluation_policy", "action_mask_used", "reward", "matching",
            "all_numerical_arrays_on_gpu", "evaluation_uses_reloaded_exports",
            "checkpoint_reload_exact", "parameter_changed", "training_elapsed_seconds",
            "initial_environment_steps", "new_environment_steps", "requested_target_environment_steps",
            "training_elapsed_seconds_scope",
            "convergence_claim", "official_lbf_reproduction")
    result = {key: data[key] for key in keys if key in data}
    result["conditions"] = {
        name: {key: value for key, value in case.items() if key != "episodes"}
        for name, case in data.get("conditions", {}).items() if isinstance(case, dict)
    }
    return result


def chart(metrics, metric, title, *, output_path, role_values=False, fixed_max=None):
    series = [[], []] if role_values else [[]]
    for row in metrics:
        x, raw = row.get("environment_steps"), row.get(metric)
        if not finite(x):
            continue
        if role_values:
            if isinstance(raw, list) and len(raw) == 2:
                for index, value in enumerate(raw):
                    if finite(value):
                        series[index].append((x, value))
        elif finite(raw) and row.get("completed_episodes", 1) > 0:
            series[0].append((x, raw))
    if not any(series):
        return '<div class="empty">' + text("尚无可绘制的 learning curve。", "No learning-curve records are available.") + '</div>'
    # Matplotlib's font/config cache must remain inside the project even when
    # the renderer is called directly rather than via the environment script.
    config_dir = Path(os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/lbf/matplotlib"))).resolve()
    config_dir.relative_to(ROOT)
    config_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles = {"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": "#736480",
              "axes.edgecolor": "#c9b9d8", "xtick.color": "#736480", "ytick.color": "#736480",
              "svg.fonttype": "none", "svg.hashsalt": "lbf-hsp-report-v1"}
    with plt.rc_context(styles):
        fig, axis = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
        for index, values in enumerate(series):
            if not values:
                continue
            axis.plot([x / 1e6 for x, _ in values], [y for _, y in values],
                      color=("#70439f", "#b174be")[index],
                      linestyle=("-", "--")[index], linewidth=1.65,
                      marker="o" if len(values) == 1 else None,
                      label=("Biased candidate", "Adaptive partner")[index] if role_values else "Task return")
        max_x = max(x for values in series for x, _ in values) / 1e6
        max_y = max([fixed_max or 0.0] + [y for values in series for _, y in values]) or 1
        min_y = min([0.] + [y for values in series for _, y in values])
        axis.set_xlim(0, max(max_x, 1e-6))
        axis.set_ylim(min_y, max_y * 1.04)
        axis.set_xlabel("Joint environment steps (million)")
        axis.set_ylabel("Policy entropy (nats)" if role_values else "Mean completed-episode task return")
        axis.set_title(title, loc="left", color="#30243f", fontsize=12, pad=12)
        axis.grid(axis="y", color="#e9e0f0", linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
        if role_values:
            axis.legend(frameon=False, fontsize=9, loc="best")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, format="svg", metadata={"Date": None, "Title": title,
                    "Description": "Unsmoothed per-update metrics read from saved metrics.jsonl; no game or training executed."})
        plt.close(fig)
    output_path.write_text("\n".join(line.rstrip() for line in output_path.read_text().splitlines()) + "\n")
    path = escape(output_path.name, quote=True)
    return f'<a href="{path}"><img src="{path}" alt="{escape(title, quote=True)}" loading="lazy"></a>'


STYLE = """
:root{--ink:#30243f;--muted:#736480;--purple:#70439f;--line:#e4d8ee;--soft:#f2ebfa}*{box-sizing:border-box}
body{margin:0;background:#faf8fd;color:var(--ink);font:16px/1.8 system-ui,-apple-system,'Segoe UI',sans-serif}.en{display:none}html[data-lang=en] .zh{display:none}html[data-lang=en] .en{display:initial}
.shell{max-width:1220px;margin:auto;padding:34px 26px 60px}.top{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:13px}button{border:1px solid #c4acd9;background:white;color:var(--purple);padding:8px 16px;border-radius:24px;cursor:pointer}a{color:var(--purple);overflow-wrap:anywhere;text-underline-offset:3px}a:focus-visible,button:focus-visible{outline:3px solid #af8dd0;outline-offset:3px}
header{padding:22px 0 28px;border-bottom:1px solid var(--line)}h1{font-size:clamp(28px,4vw,42px);line-height:1.3;margin:12px 0}header p{max-width:900px;color:var(--muted)}.layout{display:grid;grid-template-columns:210px minmax(0,1fr);gap:28px;margin-top:28px}nav{position:sticky;top:22px;align-self:start;background:var(--soft);padding:20px;border-radius:15px;font-size:14px}nav a{display:block;padding:10px 0;text-decoration:none}
section{background:white;border:1px solid var(--line);border-radius:17px;padding:26px 28px;margin-bottom:24px;scroll-margin-top:24px}h2{font-size:24px;margin:0 0 18px;line-height:1.4}h3{font-size:18px;margin-top:27px}.table-wrap{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:11px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;min-width:90px}th{background:#f6f1fb;color:#563573}p{margin:15px 0}.note,.empty{background:var(--soft);padding:14px 18px;border-radius:9px}.note{border-left:3px solid #a77dc8}.empty{color:var(--muted)}.muted,figcaption{color:var(--muted);font-size:13px}figure{margin:23px 0}figure svg,figure img{width:100%;height:auto;display:block}svg text{font:11px system-ui,sans-serif;fill:#736480}figcaption{margin-top:12px}.legend{font-size:13px;color:var(--muted)}pre{background:#f4eff9;border-radius:10px;padding:16px;overflow:auto;font-size:12px;line-height:1.6}code{font-size:.9em}footer{font-size:13px;color:var(--muted);padding-top:18px;border-top:1px solid var(--line)}details summary{cursor:pointer;color:var(--purple)}li{margin:8px 0}
@media(max-width:820px){.shell{padding:24px 16px}.layout{grid-template-columns:1fr;gap:20px}nav{position:static;display:flex;gap:14px;flex-wrap:wrap}section{padding:23px 18px}}@media print{nav,button{display:none}.layout{display:block}section{break-inside:avoid;border:0;padding:12px 0}body{background:white}}
"""


def build(run_dir=DEFAULT_RUN, output=DEFAULT_OUTPUT):
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    run_dir.relative_to(ROOT)
    output.relative_to(ROOT)
    warnings = []
    names = ("protocol", "runtime", "status", "tests", "evaluation_initial", "evaluation_final")
    records = {name: read_json(run_dir / f"{name}.json", warnings) for name in names}
    protocol, runtime, tests = records["protocol"], records["runtime"], records["tests"]
    config = protocol.get("config", {})
    env, ppo, reward, agent_cfg = (config.get(key, {}) for key in ("environment", "ppo", "reward", "agent"))
    initial, final = records["evaluation_initial"], records["evaluation_final"]
    execution = protocol.get("execution", {})
    initial_steps = runtime.get("initial_environment_steps", final.get("initial_environment_steps"))
    is_resume = bool(execution.get("resume_from")) or (finite(initial_steps) and initial_steps > 0)
    requested_steps = execution.get("requested_target_environment_steps",
        runtime.get("requested_target_environment_steps", config.get("total_environment_steps")))
    effective_steps = execution.get("effective_target_environment_steps",
        runtime.get("effective_target_environment_steps"))
    steps_per_update = ppo.get("num_envs", 0) * ppo.get("rollout_length", 0)
    if effective_steps is None and finite(requested_steps) and steps_per_update:
        effective_steps = math.ceil(requested_steps / steps_per_update) * steps_per_update
    metrics = read_metrics(run_dir / "metrics.jsonl", warnings)
    monitor_paths = sorted(run_dir.glob("launches/*/monitor.json"))
    monitors = [read_json(path, warnings) for path in monitor_paths]
    final_cases = final.get("conditions", {})
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sections = (("scope", "目的与证据范围", "Purpose and scope"),
                ("method", "HSP 方法与接口", "HSP method and interfaces"),
                ("results", "实验观察", "Observed results"),
                ("evidence", "证据、局限与后续验证", "Evidence and next validation"))
    body = '<div class="shell"><div class="top">' + text(
        "单个 candidate 的正式续训" if is_resume else "单个 candidate 的功能实验",
        "SINGLE-CANDIDATE FORMAL CONTINUATION" if is_resume else "SINGLE-CANDIDATE FUNCTIONAL EXPERIMENT")
    body += '<button id="language" type="button" aria-label="Switch language">English</button></div><header>'
    body += text("LBF：HSP teammate 正式续训与合作检查" if is_resume else "LBF：HSP teammate 生成与合作检查",
                 "LBF: HSP teammate continued training and cooperation checks" if is_resume else "LBF: HSP teammate generation and cooperation checks", "h1")
    body += text("以原生 GPU 游戏、独立 agent 和保留 HSP 核心的 training interface，检查一个 candidate 能否与共同训练的 partner 合作采集。所有数值仅来自保存的实验记录。",
                 "Using the native GPU game, independent agents and a training interface that preserves the HSP core, this experiment tests whether one candidate can collect food with its jointly trained partner. All numerical results come from saved experiment records.", "p")
    body += '</header><div class="layout"><nav aria-label="Contents">'
    for index, (anchor, zh, en) in enumerate(sections, 1):
        body += f'<a href="#{anchor}">' + text(f"{index:02d}　{zh}", f"{index:02d}  {en}") + '</a>'
    body += '</nav><main><section id="scope">' + text(sections[0][1], sections[0][2], "h2")
    body += text("本实验首先验证训练接口和基本合作功能。candidate 指具有 hidden utility 的 biased policy；adaptive partner 指与其共同训练、以 task reward 为目标的另一 policy。两个角色使用独立参数，并在训练回合之间随机交换物理位置。",
                 "This experiment first tests the training interface and basic cooperation. The candidate is the biased policy with hidden utility; its adaptive partner is the jointly trained policy targeting task reward. The roles have separate parameters and exchange physical positions randomly between training episodes.", "p")
    if is_resume:
        body += text(f"本次在累计 {integer(initial_steps)} joint environment steps 的 checkpoint 上继续训练同一个 candidate，目标为累计 {integer(requested_steps)} steps。模型参数、optimizer state、ValueNorm、RNG 与环境 state 一并恢复；这不是新的独立 training seed，也不是生成整个 teammate population。",
                     f"This run continues the same candidate from a checkpoint at {integer(initial_steps)} joint environment steps, targeting {integer(requested_steps)} cumulative steps. Model parameters, optimizer state, ValueNorm, RNG and environment state are restored together. This is neither a new independent training seed nor generation of an entire teammate population.", "p")
    learned = final_cases.get("trained_pair", {})
    if learned and finite(learned.get("successful_episodes")):
        body += text(f"保存的 frozen evaluation 显示：learned pair 在 {integer(learned.get('n_episodes'))} 个 episodes 中完成全部 food 采集 {integer(learned.get('successful_episodes'))} 次，full completion rate 为 {percent(learned.get('success_rate'))}，平均采集 {number(learned.get('mean_food_collected'))}/3 份 food。这是该配对的观察结果，适用范围限定为当前训练 seed、任务和 evaluation protocol。",
                     f"The saved frozen evaluation shows {integer(learned.get('successful_episodes'))} fully completed episodes out of {integer(learned.get('n_episodes'))}, a full completion rate of {percent(learned.get('success_rate'))}, and {number(learned.get('mean_food_collected'))}/3 food items collected on average. These observations describe this pair under the current training seed, task and evaluation protocol.", "p")
        if finite(learned.get("n_episodes")):
            unfinished = learned["n_episodes"] - learned["successful_episodes"]
            body += text(f"仍有 {integer(unfinished)}/{integer(learned['n_episodes'])} 个 episodes 未完成全部采集。因此，当前结果支持该配对已展示基本合作功能，不能据此认为其在所有初始 state 下都可靠；结论也不能直接扩展到未见 partners。",
                         f"Full collection was not completed in {integer(unfinished)}/{integer(learned['n_episodes'])} episodes. The observations support basic cooperation by this pair, but do not establish reliability for every initial state or extend directly to unseen partners.", "p")
    body += '<div class="note">' + text("官方 HSP 开源实现提供 Overcooked 实验，没有 LBF training pipeline。本页记录 HSP S1 的 GPU LBF adaptation，不将其表述为作者原有 LBF 结果的复现。一个 candidate 的配对表现不能验证 NEST motivation、population diversity 或 convergence。",
                 "The official HSP repository provides Overcooked experiments, not an LBF training pipeline. This report documents a GPU LBF adaptation of HSP S1, rather than reproduction of an existing author-reported LBF result. One candidate's pair performance does not validate NEST motivations, population diversity or convergence.", "p") + '</div>'
    body += '</section><section id="method">' + text(sections[1][1], sections[1][2], "h2")
    body += text("保留的 HSP 核心是 biased/adaptive 双 policy 联合训练，以及 event features 的线性 hidden utility。training module 继承项目已有 HSP S1Trainer，继续使用 GAE、PPO clipping、Huber value loss、ValueNorm、Adam 和 gradient clipping；LBF adapter 只连接新的 observation、transition 和 reward event。",
                 "The retained HSP core is joint training of separate biased/adaptive policies with a linear hidden utility over event features. The training module inherits the project's existing HSP S1Trainer, retaining GAE, PPO clipping, Huber value loss, ValueNorm, Adam and gradient clipping; the LBF adapter connects the new observations, transitions and reward event.", "p")
    rows = [(("游戏设置", "Game setting"), (f"{env.get('grid_size', '—')}×{env.get('grid_size', '—')}; agents={env.get('num_agents', '—')}; food={env.get('num_food', '—')}; horizon={env.get('horizon', '—')}",)*2),
            (("Cooperation / reward",)*2, (f"force_coop={env.get('force_coop', '—')}; normalize_reward={env.get('normalize_reward', '—')}; reduction={env.get('team_reward_reduction', '—')}",)*2),
            (("Agent / critic",)*2, (f"MLP hidden_sizes={agent_cfg.get('hidden_sizes', '—')}; input_scale={agent_cfg.get('input_scale', '—')}; critic: own + other observation",)*2),
            (("Sampling / optimization",)*2, (f"num_envs={ppo.get('num_envs', '—')}; rollout={ppo.get('rollout_length', '—')}; epochs={ppo.get('update_epochs', '—')}; minibatches={ppo.get('num_minibatches', '—')}",)*2),
            (("Learning rate / training seed",)*2, (f"actor={ppo.get('learning_rate', '—')}; critic={ppo.get('critic_learning_rate', '—')}; seed={config.get('seed', '—')}",)*2),
            (("计划累计训练量", "Requested cumulative training budget"), (f"{integer(requested_steps)} joint environment steps",)*2),
            (("完整 update 对应目标", "Target at a complete update boundary"), (f"{integer(effective_steps)} joint environment steps",)*2)]
    body += table((("设置", "Setting"), ("保存的配置", "Saved configuration")), rows)
    body += text(f"规模边界：官方 Overcooked Counter Circuit 的参考 S1 脚本使用 100 个并行环境，每个 biased/adaptive pair 训练 10,000,000 joint environment steps。本次 LBF 使用 {ppo.get('num_envs', '—')} 个并行环境，目标累计 {integer(requested_steps)} steps；rollout batch 因显存约束而缩小，PPO 更新规则保持不变。LBF 没有作者提供的同规模官方结果，因此本次仍属于 task adaptation，不能称为完整等规模复现。",
                 f"Scale boundary: the official Overcooked Counter Circuit S1 reference script uses 100 parallel environments and 10,000,000 joint environment steps per biased/adaptive pair. This LBF run uses {ppo.get('num_envs', '—')} parallel environments and targets {integer(requested_steps)} cumulative steps. The rollout batch is smaller because of the memory budget; the PPO update rule is unchanged. There is no author-provided official LBF result at this scale, so this remains a task adaptation rather than a full reproduction at matched scale.", "p")
    if is_resume:
        body += text(f"原 checkpoint 的完整配置继续保留，以通过恢复兼容性校验；本次累计步数目标由 protocol.execution 单独记录。每个 update 含 {integer(steps_per_update)} joint steps，因此累计目标向上取整为 {integer(effective_steps)}。这一区别只涉及执行预算，不改变 reward、PPO 或模型结构。",
                     f"The checkpoint's complete configuration is retained for resume compatibility; protocol.execution records this invocation's cumulative target separately. Each update contains {integer(steps_per_update)} joint steps, so the effective target rounds upward to {integer(effective_steps)}. This changes the execution budget, not rewards, PPO or model architecture.", "p")
    body += text(f"本次 LBF hidden event 是成功采集初始位置最靠左的 food，最多计一次；biased role 的 event weight 为 {reward.get('biased_leftmost_weight', '—')}，task reward weight 为 {reward.get('biased_task_weight', '—')}；adaptive role 的 task reward weight 为 {reward.get('adaptive_task_weight', '—')}。没有额外 distance shaping、LOAD reward、heuristic policy 或 imitation。该偏好是 LBF 的 task-specific 定义，并非原论文提供的 LBF 参数。",
                 f"The LBF hidden event is successful collection of the initially leftmost food, credited at most once. The biased role's event weight is {reward.get('biased_leftmost_weight', '—')} and its task-reward weight is {reward.get('biased_task_weight', '—')}; the adaptive role's task-reward weight is {reward.get('adaptive_task_weight', '—')}. No extra distance shaping, LOAD reward, heuristic policy or imitation is added. This is a task-specific LBF utility, not an original-paper LBF setting.", "p")
    body += text("环境、agent 与 training 的职责分离：环境仅接收 joint actions 并返回 state、observation、reward 和 episode flags；agent 仅负责 inference；training module 管理 rollout 和更新；checkpoint module 分别导出两个角色。训练与 evaluation 均按 HSP 约定从全部六个动作采样，由原生游戏处理越界移动和碰撞，不使用 action mask。",
                 "Responsibilities remain separate: the environment receives joint actions and returns state, observations, rewards and episode flags; the agent performs inference; the training module manages rollout and updates; the checkpoint module exports both roles independently. Training and evaluation follow the HSP sampling convention over all six actions. Native game dynamics resolve boundary moves and collisions without action masking.", "p")
    body += text("当前 HSP adapter 将 LBF 的有限 horizon 视为 episode boundary，保持已有 S1Trainer 的 GAE 约定，不从 reset 后的新棋盘进行 bootstrap。默认环境为 7×7、2 agents、3 food，force_coop=True；每份 food 的 level 为两名 agent 的 level 之和，因此成功 collection 需要双方共同 LOAD。",
                 "The HSP adapter treats the finite LBF horizon as an episode boundary, retaining the existing S1Trainer's GAE convention without bootstrapping from a reset board. The default task is 7×7 with two agents, three food items and force_coop=True. Every food level equals the sum of both agents' levels, so collection requires both agents to LOAD together.", "p")
    body += '</section><section id="results">' + text(sections[2][1], sections[2][2], "h2")
    body += text("指标定义：task return 是每个 episode 的共享 team reward 之和，采用 mean(agent_rewards) 口径，完整采集三份 food 时为 0.5。mean food collected 的上限为 3；full completion rate 指三份 food 全部采集的 episode 占比。训练中的 hidden utility 不计入 evaluation 指标。",
                 "Metrics: task return is the episode sum of shared team reward using mean(agent_rewards), reaching 0.5 when all three food items are collected. Mean food collected is bounded by three; full completion rate is the fraction of episodes collecting all three. Hidden utility is excluded from evaluation metrics.", "p")
    body += text("Learning curves", "Learning curves", "h3")
    if is_resume:
        body += text(f"以下曲线仅显示从累计 {integer(initial_steps)} steps 恢复后的本次续训阶段，横轴仍为累计 joint environment steps；较早 pilot 阶段没有重新训练，也未在本图中补绘。",
                     f"The curves below show only this continuation after restoration at {integer(initial_steps)} steps. Their x-axis retains cumulative joint environment steps; the earlier pilot was neither retrained nor reconstructed in these figures.", "p")
    body += '<figure>' + chart(metrics, "completed_episode_task_return_mean", "Training task return", output_path=output.parent / "task-return.svg", fixed_max=.5)
    body += text("每个点表示一次 update 中已结束 episodes 的平均 task return，未经平滑；尚无完整 episode 的 update 不绘制为零。横轴每步对应一次 joint environment transition，不按 agent 数重复计数。",
                 "Each point is the unsmoothed mean task return over episodes completed within an update. Updates without completed episodes are omitted rather than plotted as zero. Each x-axis step is one joint environment transition, without multiplication by agent count.", "figcaption") + '</figure>'
    body += '<figure>' + chart(metrics, "entropy", "Policy entropy by role", output_path=output.parent / "policy-entropy.svg", role_values=True, fixed_max=math.log(6))
    body += '<div class="legend">' + text("实线：biased candidate；虚线：adaptive partner。纵轴：policy entropy（nats）。",
                 "Solid: biased candidate; dashed: adaptive partner. Y-axis: policy entropy (nats).") + '</div>'
    body += text("Entropy 来自保存的 PPO optimization 指标。Entropy 下降只描述动作分布的变化，不能单独说明 convergence，也不能据此判断合作质量。",
                 "Entropy is read from saved PPO optimization metrics. Decreasing entropy describes a changing action distribution; it does not establish convergence or cooperation quality.", "figcaption") + '</figure>'
    body += text("冻结模型与 replacement controls", "Frozen-policy evaluation and replacement controls", "h3")
    if final_cases:
        body += text(f"以下数据来自 final evaluation：training seed={final.get('training_seed', '—')}，evaluation seed={final.get('seed', '—')}，训练量为 {integer(final.get('environment_steps'))} joint environment steps。每种 condition 合并两种物理位置，每个位置 {integer(final.get('episodes_per_role'))} episodes。",
                     f"Final evaluation: training seed={final.get('training_seed', '—')}, evaluation seed={final.get('seed', '—')}, after {integer(final.get('environment_steps'))} joint environment steps. Each condition pools both physical placements, with {integer(final.get('episodes_per_role'))} episodes per placement.", "p")
    else:
        body += '<div class="empty">' + text("尚无 final evaluation 数据，不能判断 candidate 是否已具备正常合作采集功能。以下保留完整表格结构，待冻结模型检查完成后由保存的数据填充。",
                     "No final evaluation data are available, so normal cooperative collection has not been established. The table structure is retained for later population from saved frozen-policy results.", "p") + '</div>'
    rows = []
    for key, zh, en in CONDITIONS:
        case = final_cases.get(key, {})
        count = case.get("n_episodes")
        rows.append(((zh, en), (integer(count),)*2,
                     (number(case.get("mean_food_collected")),)*2,
                     (number(case.get("mean_team_return")),)*2,
                     (f"{integer(case.get('successful_episodes'))}/{integer(count)} ({percent(case.get('success_rate'))})",)*2,
                     (f"{integer(case.get('collection_events_with_both_load'))}/{integer(case.get('collected_food_items'))}",)*2))
    body += table((("配对 condition", "Pair condition"), ("Episodes",)*2,
                   ("Mean food collected",)*2, ("Mean task return",)*2,
                   ("Full completion",)*2, ("双方 LOAD / collection events", "Both LOAD / collection events")), rows)
    placements = final_cases.get("trained_pair", {}).get("per_placement", {})
    if placements:
        rows = []
        for position in ("0", "1"):
            case = placements.get(position, {})
            rows.append(((f"candidate @ physical agent {position}",)*2,
                         (integer(case.get("episodes")),)*2,
                         (number(case.get("mean_food_collected")),)*2,
                         (f"{integer(case.get('successful_episodes'))}/{integer(case.get('episodes'))} ({percent(case.get('success_rate'))})",)*2))
        body += table((("Learned pair 的物理位置", "Learned-pair placement"),
                       ("Episodes",)*2, ("Mean food collected",)*2, ("Full completion",)*2), rows)
    body += text("NOOP 与 random 是不同的 replacement controls，分别报告，不合并为一个 baseline。candidate + control 保留 candidate 并替换 adaptive partner；control + adaptive partner 则替换 candidate。各 condition 和物理位置使用 matched initial boards；同一 condition 内的两种位置是不同的 batch entries，不宣称其逐步 action samples 相同。这些 episodes 不能当作独立 training seeds。配对成绩属于双方共同表现。",
                 "NOOP and random are distinct replacement controls and are reported separately. Candidate + control retains the candidate and replaces its adaptive partner; control + adaptive partner replaces the candidate. Conditions and placements use matched initial boards. The two placements occupy different batch entries; identical stepwise action samples are not claimed. These episodes are not independent training seeds. Pair scores describe joint performance.", "p")
    trace = final.get("trained_pair_trace", {})
    if trace.get("completed") is True:
        trace_rows = []
        action_names = trace.get("action_names", ["NOOP", "UP", "DOWN", "LEFT", "RIGHT", "LOAD"])
        for step in trace.get("steps", []):
            if any(step.get("newly_eaten", [])):
                actions = ', '.join(action_names[action] if type(action) is int and 0 <= action < len(action_names)
                                    else str(action) for action in step.get("actions", []))
                trace_rows.append(((integer(step.get("step")),)*2, (actions,)*2,
                                   (integer(sum(bool(value) for value in step.get("food_eaten", []))),)*2))
        if trace_rows:
            body += text("一个实际成功 episode 的 collection events", "Collection events from one recorded successful episode", "h3")
            body += table((("Step",)*2, ("物理 agent 0 / 1 actions", "Physical agent 0 / 1 actions"),
                           ("累计 food collected", "Cumulative food collected")), trace_rows)
            body += text(f"按预先规定的规则选择第一个 successful episode：board_id={trace.get('board_id', '—')}，candidate 位于物理 agent {trace.get('candidate_physical_agent', '—')}。本表仅用于检查共同 LOAD 与 collection 的对应关系，不代表平均表现，也不替代完整 evaluation。",
                         f"The first successful episode is selected by the predefined rule: board_id={trace.get('board_id', '—')}, candidate at physical agent {trace.get('candidate_physical_agent', '—')}. The table inspects joint LOAD events and collection, not average performance, and does not replace the full evaluation.", "p")
    if initial.get("conditions"):
        before = initial["conditions"].get("trained_pair", {})
        reference_zh = f"续训前 reference evaluation（模型已累计训练 {integer(initial_steps)} steps）" if is_resume else "训练前 reference evaluation"
        reference_en = f"Pre-continuation reference evaluation (model already trained for {integer(initial_steps)} cumulative steps)" if is_resume else "Pre-training reference evaluation"
        body += text(f"{reference_zh}：mean food collected={number(before.get('mean_food_collected'))}，mean task return={number(before.get('mean_team_return'))}，full completion={percent(before.get('success_rate'))}，n={integer(before.get('n_episodes'))}，evaluation seed={initial.get('seed', '—')}。它与 final evaluation 的 seed、样本数可能不同，不能把二者差值直接当作 matched treatment effect。",
                     f"{reference_en}: mean food collected={number(before.get('mean_food_collected'))}, mean task return={number(before.get('mean_team_return'))}, full completion={percent(before.get('success_rate'))}, n={integer(before.get('n_episodes'))}, evaluation seed={initial.get('seed', '—')}. Its seed and sample count may differ from final evaluation; their difference is not a matched treatment effect.", "p")
    body += '</section><section id="evidence">' + text(sections[3][1], sections[3][2], "h2")
    evidence_rows = [(("Interface tests",)*2, (f"tests={integer(tests.get('tests_run'))}; failures={integer(tests.get('failures'))}; errors={integer(tests.get('errors'))}; skipped={integer(tests.get('skipped'))}; successful={tests.get('successful', '—')}",)*2),
                     (("Checkpoint / export",)*2, (f"reload_exact={final.get('checkpoint_reload_exact', '—')}; evaluation_uses_reloaded_exports={final.get('evaluation_uses_reloaded_exports', '—')}",)*2),
                     (("GPU execution",)*2, (f"backend={runtime.get('backend', '—')}; physical_gpu={runtime.get('physical_gpu', '—')}; training_arrays_on_gpu={runtime.get('all_training_state_on_gpu', '—')}; evaluation_arrays_on_gpu={final.get('all_numerical_arrays_on_gpu', '—')}",)*2)]
    if is_resume:
        evidence_rows.append((("本次续训新增步数", "New steps in this continuation"),
                              (integer(final.get("new_environment_steps")),)*2))
        if finite(final.get("training_elapsed_seconds")):
            evidence_rows.append((("本次执行计时", "Current invocation elapsed time"),
                                  (f"{number(final['training_elapsed_seconds'], 1)} seconds",)*2))
    for index, monitor in enumerate(monitors, 1):
        evidence_rows.append(((f"GPU monitor {index}",)*2,
            (f"sampled worker peak={integer(monitor.get('sampled_process_peak_mib'))} MiB; sampled project peak={integer(monitor.get('sampled_project_peak_mib'))} MiB; shared budget={integer(monitor.get('effective_budget_mib', monitor.get('budget_mib')))} MiB; exit={monitor.get('returncode', '—')}",)*2))
    body += table((("证据", "Evidence"), ("保存的记录", "Saved record")), evidence_rows)
    if is_resume:
        body += text("本次执行计时包含续训过程中的 checkpoint 和 evaluation，但不包含此前 pilot 的训练耗时及本次前置检查；它不是累计训练到目标步数的总耗时。parameter_changed 表示模型相对于本次恢复时的参数发生变化，不是相对于最初的随机初始化。",
                     "Elapsed time covers this continuation, including its checkpoints and evaluation, but excludes earlier pilot training and this invocation's preflight checks. It is not the total time required to reach the cumulative target. parameter_changed compares with parameters at restoration, not the original random initialization.", "p")
    body += text("表中的 — 表示记录未提供该证据；不能解读为检查通过。GPU peak 是 monitor 的采样峰值，不等于连续硬件测量的绝对峰值。报告生成只读取文件，不启动游戏、GPU computation 或训练。",
                 "A dash means the evidence is absent, not that a check passed. GPU peaks are sampled monitor maxima rather than continuously measured hardware maxima. Report generation only reads files and does not run the game, GPU computation or training.", "p")
    if records["status"].get("status") == "failed":
        body += '<div class="note">' + text("本次 run 保存了 failure 记录，必须结合原始日志审查已有结果；不能据此宣称整条 training pipeline 已完成。",
                     "This run contains a failure record. Any available results must be reviewed with the raw log; completion of the full training pipeline cannot be claimed.", "p") + '</div>'
    body += text("结论边界与下一步", "Limits and next validation", "h3")
    body += text("即使 learned pair 能够采集，也只能支持当前接口和共同训练配对具有基本合作功能。NOOP control 较差部分来自 force_coop 的任务定义，不能单独作为学习优越性的证明；random control 用于补充说明对可交互 partner 的依赖。正式判断还需同时检查完成率、双方 LOAD 事件和不同物理位置的表现。",
                 "Even successful collection by the learned pair supports only interface functionality and cooperation with the jointly trained partner. Poor NOOP-control performance partly follows from force_coop itself and is not sufficient evidence of learning superiority; the random control adds information about dependence on an interactive partner. Assessment also requires completion rates, joint LOAD events and both physical placements.", "p")
    body += text("后续依次补充：多个 training seeds 与更大 evaluation 样本；与未见 partners 的 cross-play；不同 hidden utility 下的 candidate population 及行为差异；最后再按原始 NEST 方案检验决策差异、执行差异和嵌套结构。当前实验不把采集失败归因于某一类方法，也不把完成预定步数等同于 convergence。",
                 "Next validation should add multiple training seeds and larger evaluation samples, cross-play with unseen partners, and candidate populations with different hidden utilities and measured behavioral differences. Only then should the original NEST experiments test decision differences, execution differences and nesting. This experiment does not attribute collection failures to a class of methods or equate reaching the step budget with convergence.", "p")
    body += text("可追溯记录", "Traceable records", "h3")
    paths = [run_dir / f"{name}.json" for name in names]
    paths += [run_dir / "metrics.jsonl", run_dir / "tests.log", run_dir / "core_preservation.json", run_dir / "checkpoint_final.msgpack.json",
              run_dir / "biased_teammate.msgpack.json", run_dir / "adaptive_partner.msgpack.json"] + monitor_paths
    paths += [output.parent / "task-return.svg", output.parent / "policy-entropy.svg",
              ROOT / "requirements-lbf-report.txt", ROOT / "lbf_gpu/agents.py", ROOT / "lbf_gpu/training.py", ROOT / "lbf_gpu/rewards.py",
              ROOT / "lbf_gpu/evaluation.py", ROOT / "hsp_gpu/training.py",
              ROOT / "third_party/HSP/hsp/scripts/hsp/s1/random3.sh"]
    body += '<ul>'
    for path in paths:
        if path.exists():
            body += '<li><a href="' + escape(os.path.relpath(path, output.parent), quote=True) + '">' + escape(str(path.relative_to(ROOT))) + '</a></li>'
    body += '</ul>'
    body += text(f"HSP source commit：{protocol.get('hsp_source_commit', '—')}。protocol.json 保存实际配置与训练源码 SHA-256；本页摘要不嵌入完整 episode trajectories。重新执行以下命令即可填入新保存的结果。",
                 f"HSP source commit: {protocol.get('hsp_source_commit', '—')}. protocol.json records the effective configuration and training-source SHA-256 hashes. This page embeds a compact summary, not full episode trajectories. Re-run the following command to populate newly saved results.", "p")
    command = f'source scripts/lbf-env.sh\n"$LBF_PYTHON" -B scripts/export_lbf_hsp_report.py --run-dir {run_dir.relative_to(ROOT)} --output {output.relative_to(ROOT)}'
    body += '<pre><code>' + escape(command) + '</code></pre>'
    if warnings:
        body += '<details><summary>' + text("未读入的记录", "Records not imported") + '</summary><pre>' + escape('\n'.join(warnings)) + '</pre></details>'
    body += '</section></main></div><footer>' + text(f"报告生成时间：{generated}。页面按实验逻辑组织；数值随保存的证据更新。",
                 f"Report generated: {generated}. The page follows the experimental argument; numerical results update from saved evidence.") + '</footer></div>'
    compact = dict(format="lbf-hsp-report-summary-v1", generated_at_utc=generated,
                   run_dir=str(run_dir.relative_to(ROOT)), config=config, execution=execution,
                   source_commit=protocol.get("hsp_source_commit"), source_sha256=protocol.get("source_sha256", {}),
                   status=records["status"], tests=tests, runtime=runtime,
                   metrics_records=len(metrics), last_metrics=metrics[-1] if metrics else None,
                   initial=compact_evaluation(initial), final=compact_evaluation(final),
                   monitors=[{key: value for key, value in monitor.items() if key != "initial_snapshot"} for monitor in monitors],
                   source_paths=[str(path.relative_to(ROOT)) for path in paths if path.exists()], warnings=warnings)
    encoded_summary = json.dumps(compact, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    script = "document.getElementById('language').addEventListener('click',()=>{const r=document.documentElement;const en=r.dataset.lang!=='en';r.dataset.lang=en?'en':'zh';r.lang=en?'en':'zh-CN';document.getElementById('language').textContent=en?'中文':'English';document.title=en?'LBF · HSP cooperation experiment':'LBF · HSP 合作实验';});"
    html = ('<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>LBF · HSP 合作实验</title>'
            '<style>' + STYLE + '</style></head><body>' + body
            + '<script id="report-data" type="application/json">' + encoded_summary + '</script><script>'
            + script + '</script></body></html>\n')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return dict(output=str(output), sections=4, final_evaluation_imported=bool(final_cases),
                metric_records=len(metrics), warnings=len(warnings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.run_dir, args.output), ensure_ascii=False))


if __name__ == "__main__":
    main()
