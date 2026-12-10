"""Build the local bilingual HSP ego report without importing a learning framework.

The report separates measured teammate diagnostics from future ego evaluation.
It reads a concrete training configuration when present and never converts
training metrics into final evaluation results. Images remain project-local.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import hashlib
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1, 4, 7, 8, 10, 12, 13, 14, 17, 19, 20, 21, 22, 24, 25, 29, 35, 36]


def project_path(value):
    path = Path(value).resolve()
    path.relative_to(ROOT)
    return path


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def object_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def verified_ego_evaluation(run_dir, config, pool_path):
    """Read final results only when run completion and export identity agree.

    No trainer, JAX, game, metrics.jsonl or preflight statistics are imported.
    A missing or mismatched provenance chain leaves the report unmeasured.
    """
    run_dir = project_path(run_dir)
    status_path = run_dir / "status.json"
    if not status_path.is_file():
        return None, "no_run_status"
    try:
        status = read_json(status_path)
        if (status.get("status") != "complete" or status.get("action") != "train"
                or status.get("target_complete") is not True):
            return None, "formal_training_target_not_complete"
        if not config or status.get("environment_steps") != config["total_environment_steps"]:
            raise ValueError("Completed run does not match the configured training budget")
        protocol_path, evaluation_path = run_dir / "protocol.json", run_dir / "evaluation.json"
        protocol, evaluation = read_json(protocol_path), read_json(evaluation_path)
        if (protocol.get("configuration") != config or protocol.get("partner_seeds") != SEEDS
                or protocol["input_sha256"].get(str(pool_path)) != sha256(pool_path)):
            raise ValueError("Run configuration or frozen pool differs from the report")
        if (evaluation.get("format") != "hsp-gpu-recurrent-ego-evaluation-v1"
                or evaluation.get("protocol_sha256") != object_sha256(protocol)
                or evaluation.get("training_environment_steps") != status["environment_steps"]):
            raise ValueError("Evaluation lacks matching run/step provenance")
        export = evaluation["ego_export"]
        model_path = project_path(export["path"])
        metadata_path = project_path(export["metadata_path"])
        if (model_path != run_dir / "agents/ego.msgpack"
                or project_path(status["export"]) != model_path
                or metadata_path != Path(str(model_path) + ".json")):
            raise ValueError("Evaluation export is not this run's ego model")
        metadata = read_json(metadata_path)
        model_sha = sha256(model_path)
        if (export["payload_sha256"] != model_sha or metadata["payload_sha256"] != model_sha
                or export["metadata_sha256"] != sha256(metadata_path)
                or metadata.get("format") != "hsp-gpu-ego-rnn-v1-agent"
                or metadata.get("logical_role") != 1):
            raise ValueError("Ego export or metadata checksum mismatch")
        provenance = metadata["provenance"]
        effective = provenance["configuration"]
        if (effective["configuration"] != config or effective["partner_seeds"] != SEEDS
                or effective["input_sha256"] != protocol["input_sha256"]
                or effective["source_sha256"] != protocol["source_sha256"]
                or provenance["target_environment_steps"] != status["environment_steps"]
                or provenance["segment_endpoint_updates"] * config["ppo"]["num_envs"]
                   * config["ppo"]["rollout_length"] != status["environment_steps"]):
            raise ValueError("Ego export provenance differs from the completed training run")
        expected_episodes = config["final_eval_episodes_per_placement"]
        if (evaluation.get("seed") != config["evaluation_seed"]
                or evaluation.get("horizon") != config["horizon"]
                or evaluation.get("episodes_per_placement") != expected_episodes
                or evaluation.get("partner_seeds") != SEEDS
                or evaluation.get("deterministic") is not False
                or evaluation.get("shared_reward_counted_once") is not True
                or evaluation.get("all_arrays_on_gpu") is not True
                or evaluation.get("recurrent_carry_reset_each_episode") is not True):
            raise ValueError("Evaluation conditions differ from the formal protocol")
        partners = evaluation["partners"]
        if [partner["seed"] for partner in partners] != SEEDS:
            raise ValueError("Missing, duplicated or misordered evaluation partners")
        rows, all_returns = [], []
        for partner in partners:
            by_ego_placement = {}
            for role0_placement in (0, 1):
                entry = partner["placements"][f"role0_player{role0_placement}"]
                returns = entry["task_returns"]
                if (len(returns) != expected_episodes or entry["episodes"] != expected_episodes
                        or entry["role0_physical_player"] != role0_placement
                        or entry["ego_physical_player"] != 1 - role0_placement
                        or entry["all_complete_episodes"] is not True or entry["all_finite"] is not True
                        or any(type(value) not in (int, float) or not math.isfinite(value)
                               or value < 0 or value % 20 for value in returns)):
                    raise ValueError("Invalid or incomplete per-placement episodes")
                mean = sum(returns) / len(returns)
                successes = sum(value >= 20 for value in returns)
                delivery_mean = sum(role["event_counts_per_episode"]["delivery"] for role in entry["roles"])
                if (entry["successful_episodes"] != successes
                        or not math.isclose(entry["task_return_mean"], mean, abs_tol=1e-5)
                        or not math.isclose(entry["delivery_success_rate"], successes / len(returns), abs_tol=1e-7)
                        or not math.isclose(delivery_mean * 20, mean, abs_tol=1e-3)):
                    raise ValueError("Evaluation summaries disagree with episode returns")
                by_ego_placement[1 - role0_placement] = dict(mean=mean, successes=successes, episodes=len(returns))
                all_returns.extend(returns)
            rows.append(dict(seed=partner["seed"], placements=by_ego_placement))
        count, total_successes = len(all_returns), sum(value >= 20 for value in all_returns)
        overall_mean = sum(all_returns) / count
        if (evaluation["evaluated_episodes"] != count
                or evaluation["evaluated_environment_steps"] != count * config["horizon"]
                or evaluation["successful_episodes"] != total_successes
                or not math.isclose(evaluation["task_return_mean"], overall_mean, abs_tol=1e-5)
                or not math.isclose(evaluation["delivery_success_rate"], total_successes / count, abs_tol=1e-7)):
            raise ValueError("Overall evaluation summary differs from per-episode data")
        return dict(rows=rows, task_return_mean=overall_mean, successful_episodes=total_successes,
                    episodes=count, evaluation_seed=evaluation["seed"], model_sha256=model_sha,
                    training_environment_steps=status["environment_steps"],
                    evaluation_path=evaluation_path, status_path=status_path,
                    metadata_path=metadata_path, protocol_path=protocol_path), "verified_final_evaluation"
    except (KeyError, TypeError, ValueError, OSError, ZeroDivisionError) as error:
        return None, f"evaluation_not_imported: {type(error).__name__}: {error}"


def text(zh, en, tag="p", attributes=""):
    return (f"<{tag}{(' ' + attributes) if attributes else ''}>"
            f'<span class="zh">{escape(zh)}</span><span class="en" lang="en">{escape(en)}</span></{tag}>')


def cell(zh, en=None):
    return text(str(zh), str(en if en is not None else zh), "td")


def table(headers, rows, caption=None):
    result = '<div class="table-wrap"><table>'
    if caption:
        result += text(*caption, "caption")
    result += '<thead><tr>' + ''.join(text(*h, "th", 'scope="col"') for h in headers) + '</tr></thead><tbody>'
    for row in rows:
        result += '<tr>' + ''.join(cell(*value) if isinstance(value, tuple) else cell(value) for value in row) + '</tr>'
    return result + '</tbody></table></div>'


def heading(number, zh, en, identifier):
    return f'<section id="{identifier}"><div class="section-title"><span class="number">{number}</span>' + text(zh, en, "h2") + '</div>'


def link(path, output, label):
    relative = os.path.relpath(path, output.parent)
    return f'<a href="{escape(relative, quote=True)}">{escape(label)}</a>'


def build(args):
    output, check_dir = project_path(args.output), project_path(args.check_dir)
    config_path, pool_path = project_path(args.config), project_path(args.pool)
    pool = read_json(pool_path)
    if pool.get("count") != 18 or [x["seed"] for x in pool["teammates"]] != SEEDS:
        raise ValueError("This report requires the recorded 18-member HSP biased pool")
    audit = read_json(check_dir / "behavior_audit.json")
    cross = read_json(check_dir / "crossplay_summary.json")
    cross_protocol = read_json(check_dir / "crossplay/protocol.json")
    protocol_digest = hashlib.sha256(json.dumps(
        cross_protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if audit["source_pool_sha256"] != sha256(pool_path):
        raise ValueError("Behavior audit refers to a different teammate pool")
    if (cross["protocol_sha256"] != protocol_digest or cross_protocol["selected_seeds"] != SEEDS
            or cross_protocol["input_sha256"].get(str(pool_path)) != sha256(pool_path)):
        raise ValueError("Crossplay summary refers to a different protocol or teammate pool")
    if not cross["all_diagonals_match_original"] or cross["episodes"] != 10368:
        raise ValueError("Incomplete or unexpected reference crossplay evaluation")
    config = read_json(config_path) if config_path.is_file() else None
    if config and "configuration" in config:
        config = config["configuration"]
    if config and (config["horizon"] != 400 or config["layout"] != "random3"):
        raise ValueError("Configuration does not use the documented Counter Circuit setting")
    if config and (config.get("partner_count") != 18
                   or config.get("partner_sampling") != "uniform_per_episode"
                   or config.get("partner_action_selection") != "stochastic"
                   or config.get("critic_extra_channels") != 2
                   or config.get("implementation") != "hsp-gpu-ego-rnn-v1"):
        raise ValueError("Configuration differs from this report's documented protocol")
    frozen_config = config_path.relative_to(ROOT).as_posix()
    ppo = config.get("ppo", {}) if config else {}
    unset = ("正式配置尚未写入", "Formal configuration not yet recorded")
    value_text = lambda value: format(value, ",") if isinstance(value, int) else str(value)
    configured = lambda key: value_text(config[key]) if config and key in config else unset
    ppo_value = lambda key: value_text(ppo[key]) if key in ppo else unset
    generated = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M UTC+8")
    ego_evaluation, ego_gate = verified_ego_evaluation(args.ego_run_dir, config, pool_path)
    sections = []

    sections.append(heading("01", "研究问题与实验范围", "Research question and scope", "question"))
    sections.append(text(
        "本轮训练一个共享 ego policy，使其能够与现有 18 个 HSP teammate 合作。研究问题是：在固定 teammate pool 内训练同一个 ego，能否改善既有 policy 之间的合作不兼容现象？",
        "This experiment trains one shared ego policy with the 18 existing HSP teammates. The question is whether a shared ego trained on this fixed population can accommodate the incompatibilities observed between existing policies."))
    sections.append(text(
        "本轮为 biased-only ego 实验。teammate pool 仅包含已选出的 HSP S1 biased policy，不包含 MEP policy，因此不能将结果表述为完整的官方 HSP S2 reproduction。环境与训练采用项目内的 GPU port。",
        "This is a biased-only ego experiment. The teammate pool contains selected HSP S1 biased policies and no MEP policies. Results therefore do not constitute a complete reproduction of the official HSP S2 procedure. The environment and trainer use the project's GPU port.", attributes='class="callout"'))
    sections.append(text(
        "术语说明：policy 根据 observation 决定动作；ego 是本轮唯一接受优化的 agent；teammate 是参数保持不变的协作 policy。episode 指一个完整任务过程，包含 400 个 step。task return 是累计共享任务得分，每送出一份汤增加 20 分，双方得分不重复相加。",
        "Terminology: a policy maps observations to actions; the ego is the only agent optimized in this experiment; a teammate is a frozen partner policy. An episode lasts 400 steps. Task return is the accumulated shared task score: each delivered soup adds 20 points, counted once for the pair."))
    sections.append('</section>')

    sections.append(heading("02", "训练协议与比较口径", "Training protocol and comparison rules", "protocol"))
    sections.append(text(
        "训练协议与 evaluation 指标分别记录。训练过程中观察到的 task return 用于描述 learning curve；最终能力结论必须依据固定 checkpoint 的独立 evaluation。完成预定训练步数不等于已达到 convergence。",
        "Training settings and evaluation metrics are recorded separately. Training task returns describe learning curves; capability claims require separate evaluation of a fixed checkpoint. Exhausting the training budget does not establish convergence."))
    protocol_rows = [
        (("环境", "Environment"), "Overcooked · Counter Circuit / random3"),
        (("训练对象", "Optimized model"), ("1 个共享 ego；18 个 teammate 参数冻结", "One shared ego; 18 frozen teammate policies")),
        (("teammate 采样", "Teammate sampling"), ("每个 episode 均匀采样，episode 内保持不变", "Uniform selection per episode; fixed within the episode")),
        (("物理站位", "Physical placement"), ("随机分配两个物理站位", "Random assignment to the two physical player positions")),
        (("teammate 动作", "Teammate action selection"), "Stochastic action selection"),
        (("ego 架构", "Ego architecture"), (f'Recurrent policy · GRU · hidden size {config.get("agent", {}).get("hidden_size", "—") if config else "—"} · 1 layer')),
        (("actor / critic 输入", "Actor / critic inputs"), ("actor 使用自身 26-channel observation；centralized critic 使用双方 observation 及两个 policy ID channel，共 54 channels，仅用于训练", "Actor: its own 26-channel observation; centralized critic: both observations plus two policy-ID channels, totaling 54 channels, used during training")),
        (("training seed", "Training seed"), configured("seed")),
        (("训练预算 / joint environment steps", "Budget / joint environment steps"), configured("total_environment_steps")),
        (("episode 长度", "Episode length"), "400 steps"),
        (("并行环境数", "Parallel environments"), ppo_value("num_envs")),
        (("rollout length", "Rollout length"), ppo_value("rollout_length")),
        (("PPO epochs / minibatches", "PPO epochs / minibatches"), f'{ppo.get("update_epochs", "—")} / {ppo.get("num_minibatches", "—")}'),
        (("ego reward", "Ego reward"), ("共享 task reward + dense reward shaping；不使用 teammate 的 hidden reward", "Shared task reward plus dense reward shaping; no teammate hidden reward")),
        (("reward shaping schedule", "Reward shaping schedule"), (f'由 {ppo.get("shaping_factor", "—")} 线性降至 0，跨 {configured("shaping_horizon") if config else "—"} joint environment steps', f'Linear decay from {ppo.get("shaping_factor", "—")} to 0 over {configured("shaping_horizon") if config else "—"} joint environment steps')),
        (("recurrent chunk length", "Recurrent chunk length"), f'{configured("recurrent_chunk_length") if config else "—"} steps'),
        (("checkpoint interval", "Checkpoint interval"), f'{configured("checkpoint_interval") if config else "—"} updates'),
        (("预定 evaluation", "Planned evaluation"), (f'每个 teammate、每个物理站位 {configured("final_eval_episodes_per_placement") if config else "—"} 个 episode；evaluation seed {configured("evaluation_seed") if config else "—"}', f'{configured("final_eval_episodes_per_placement") if config else "—"} episodes per teammate and placement; evaluation seed {configured("evaluation_seed") if config else "—"}')),
    ]
    sections.append(table([("设置", "Setting"), ("本轮协议", "This experiment")], protocol_rows))
    sections.append(text(
        "与官方 S2 的主要差异：官方配置使用 300 个并行环境及 36 个 partner（18 个 biased policy + 18 个 MEP policy）；本轮使用 8 个并行环境及 18 个 biased policy。较小 rollout batch 会改变每个 environment step 对应的更新频率，这些差异需随结果一起报告。",
        "Main differences from official S2: the released configuration uses 300 parallel environments and 36 partners (18 biased policies plus 18 MEP policies); this experiment uses 8 environments and 18 biased policies. The smaller rollout batch changes the update frequency per environment step. These differences must accompany the reported results."))
    sections.append(text("teammate 编号对应生成时的 training seed，不是预先定义的策略类别。", "Teammate identifiers are their generation seeds, not predefined strategy classes.", attributes='class="muted"'))
    sections.append('<div class="seed-list" aria-label="Teammate training seeds">' + ''.join(f'<span>{seed}</span>' for seed in SEEDS) + '</div></section>')

    sections.append(heading("03", "evaluation 结果", "Evaluation results", "results"))
    sections.append(text("既有 teammate evaluation：训练前参考", "Existing teammate evaluation: pre-training reference", "h3"))
    sections.append(text(
        "以下结果来自已完成的 teammate 检查，比较共同训练配对与 cross-play。它们反映既有 policy 的兼容性，不是本轮新训练 ego 的结果。",
        "The following measurements come from the completed teammate diagnostic, comparing co-trained pairs with cross-play. They describe compatibility among existing policies, not the results of the newly trained ego."))
    sections.append(table(
        [("指标", "Metric"), ("共同训练配对 · 18 组", "Co-trained pairs · 18 cells"), ("cross-play · 306 组", "Cross-play · 306 cells")],
        [(("平均 task return", "Mean task return"), f'{cross["diagonal_mean_return"]:.2f}', f'{cross["off_diagonal_mean_return"]:.2f}'),
         (("至少完成一份汤的 episode 比例", "Episodes delivering at least one soup"), f'{cross["diagonal_mean_success"]*100:.2f}%', f'{cross["off_diagonal_mean_success"]*100:.2f}%'),
         (("32 个 episode 均未出餐的组合数", "Cells with no deliveries in all 32 episodes"), "0", str(cross["off_diagonal_zero_return_cells"]))],
        ("每组 2 个物理站位 × 16 个 episode；共 10,368 个 episode。", "Two placements × 16 episodes per cell; 10,368 episodes in total.")))
    image_path = check_dir / "crossplay.png"
    if image_path.is_file():
        image_href = escape(os.path.relpath(image_path, output.parent), quote=True)
        sections.append(f'<figure><a href="{image_href}"><img src="{image_href}" alt="HSP teammate cross-play: task return, delivery success and return retention" loading="lazy"></a>')
        sections.append(text(
            "图 1｜行对应 role 0 teammate，列对应各自共同训练的 role 1 policy；列未被验证为 best response。此图不包含新训练的 ego。点击图像可查看原图。",
            "Figure 1 | Rows are role-0 teammates; columns are their co-trained role-1 policies, which have not been verified as best responses. The new ego is not included. Select the image to view the original.", "figcaption"))
        sections.append('</figure>')
    sections.append(text(
        "现有控制实验还发现：seed 12 与均匀随机替代对照的 task return 差值为 −0.6，95% confidence interval 为 [−3.2, 2.0]；现有证据不足以确定其优于随机替代。seed 10 在一个站位的表现低于原地停留对照。上述问题应保留在结果解释中，不应通过事后删除队友来掩盖。",
        "Existing controls also show that seed 12 differs from the uniform-random replacement by −0.6 task-return points, with a 95% confidence interval of [−3.2, 2.0]; a benefit over random replacement has not been established. Seed 10 performs worse than the stay control in one placement. These observations should remain part of the interpretation rather than be hidden through post-hoc teammate removal."))
    if ego_evaluation is None:
        sections.append(text("共享 ego evaluation：结果待测", "Shared ego evaluation: measurements pending", "h3"))
        sections.append(text(
            "尚未导入通过训练预算与模型来源校验的最终 ego evaluation。下表中的“—”表示未测量，不表示零 task return、失败或训练完成。preflight 和训练日志不用于填写最终结果。表中站位指 ego 的物理玩家编号。",
            "No final ego evaluation passing training-budget and model-provenance checks has been imported. A dash denotes an unmeasured value, not zero return, failure or completed training. Preflight and training logs do not populate final results. Placements refer to the ego's physical player index.", attributes='class="callout pending"'))
        ego_rows = [(str(seed), "—", "—", "—", "—") for seed in SEEDS]
        ego_caption = ("预留结果表：只填写正式训练结束后的独立 evaluation。", "Reserved result table: separate evaluation after formal training only.")
    else:
        sections.append(text("共享 ego evaluation：固定 checkpoint 结果", "Shared ego evaluation: fixed-checkpoint results", "h3"))
        sections.append(text(
            f'本次导入的 ego 已完成 {ego_evaluation["training_environment_steps"]:,} joint environment steps。独立 evaluation 共包含 {ego_evaluation["episodes"]:,} 个 episode，平均 task return 为 {ego_evaluation["task_return_mean"]:.2f}，成功数为 {ego_evaluation["successful_episodes"]}/{ego_evaluation["episodes"]}。上述数值为固定模型的描述性统计，不构成 convergence 或 unseen-teammate generalization 的验证。',
            f'The imported ego completed {ego_evaluation["training_environment_steps"]:,} joint environment steps. Separate evaluation includes {ego_evaluation["episodes"]:,} episodes, with a mean task return of {ego_evaluation["task_return_mean"]:.2f} and {ego_evaluation["successful_episodes"]}/{ego_evaluation["episodes"]} successful episodes. These are descriptive statistics for a fixed model, not evidence of convergence or unseen-teammate generalization.', attributes='class="callout"'))
        ego_rows = []
        for row in ego_evaluation["rows"]:
            positions = row["placements"]
            ego_rows.append((str(row["seed"]), f'{positions[0]["mean"]:.2f}', f'{positions[1]["mean"]:.2f}',
                             f'{positions[0]["successes"]}/{positions[0]["episodes"]}',
                             f'{positions[1]["successes"]}/{positions[1]["episodes"]}'))
        ego_caption = (f'站位指 ego 的物理玩家编号；evaluation seed 为 {ego_evaluation["evaluation_seed"]}。成功定义为至少完成一份汤。',
                       f'Placements refer to the ego physical player index; evaluation seed: {ego_evaluation["evaluation_seed"]}. Success means delivering at least one soup.')
    sections.append(table(
        [("teammate seed", "Teammate seed"), ("task return · ego 站位 0", "Task return · ego placement 0"),
         ("task return · ego 站位 1", "Task return · ego placement 1"),
         ("成功数 / episode 数 · ego 站位 0", "Successes / episodes · ego placement 0"),
         ("成功数 / episode 数 · ego 站位 1", "Successes / episodes · ego placement 1")],
        ego_rows, ego_caption))
    sections.append('</section>')

    sections.append(heading("04", "结论边界与后续验证", "Interpretation limits and next validation", "interpretation"))
    sections.append(table(
        [("研究问题", "Research question"), ("本轮可回答的范围", "What this experiment can address")],
        [("Motivation 1", ("共享 ego 能否与多个训练内 teammate 合作；不能仅凭表现提升认定决策差异与执行差异已被可靠区分。", "Whether one ego can cooperate with multiple training-pool teammates; an improvement alone does not establish a reliable separation of decision and execution differences.")),
         ("Motivation 2", ("尚需在相同固定伙伴下比较 trajectory distance 与响应迁移损失；本轮训练本身不构成该验证。", "Requires comparing trajectory distance and response-transfer loss under a common fixed partner; ego training alone does not provide this test.")),
         ("Motivation 3", ("尚需相同预算的不同 teammate pool 对照及留出测试；biased-only ego 不能证明嵌套结构优于简单合并。", "Requires equal-budget population comparisons and held-out tests; a biased-only ego cannot establish that nesting outperforms a simple union."))]))
    sections.append(text(
        "training-pool evaluation 衡量对已参与训练的 teammate 的适应能力，不能直接视为对 unseen teammate 的 generalization。每个 episode 的输出还应核查完整性、有限数值，以及 delivery event 与共享 task return 的一致性。",
        "Training-pool evaluation measures adaptation to teammates used during training; it is not evidence of generalization to unseen teammates. Every evaluated episode should also pass completeness, finite-value and delivery-event versus shared-return checks."))
    sections.append(text(
        "对 learning curve 的分析应同时考虑 task return、policy entropy 和 reward shaping 系数。convergence、因果解释及 NEST 设计优势均需要对应证据，不由训练步数或单个 checkpoint 的表现直接推定。",
        "Learning-curve analysis should consider task return, policy entropy and the reward-shaping coefficient together. Convergence, causal explanations and advantages of the NEST design require corresponding evidence; none follows solely from the training-step count or one checkpoint."))
    sections.append('</section>')

    sources = [
        (ROOT / "docs/hsp-population-check.md", "Teammate diagnostic report"),
        (check_dir / "behavior_audit.json", "Behavior audit JSON"),
        (check_dir / "crossplay_summary.json", "Cross-play summary JSON"),
        (pool_path, "Frozen teammate pool"),
    ]
    if config_path.is_file():
        sources.append((config_path, "Ego training configuration"))
    if ego_evaluation is not None:
        sources.extend([(ego_evaluation["evaluation_path"], "Final ego evaluation JSON"),
                        (ego_evaluation["metadata_path"], "Evaluated ego export metadata"),
                        (ego_evaluation["protocol_path"], "Ego run protocol")])
    source_html = ' · '.join(link(path, output, label) for path, label in sources)
    provenance = f'<p><code>{escape(frozen_config)}</code></p>'
    if config_path.is_file():
        provenance += f'<p class="hash">Config SHA-256: <code>{sha256(config_path)}</code></p>'
    provenance += f'<p class="hash">Teammate pool SHA-256: <code>{sha256(pool_path)}</code></p>'
    if ego_evaluation is not None:
        provenance += f'<p class="hash">Evaluated ego SHA-256: <code>{ego_evaluation["model_sha256"]}</code></p>'
        provenance += f'<p class="hash">Evaluation SHA-256: <code>{sha256(ego_evaluation["evaluation_path"])}</code></p>'
    html = TEMPLATE.replace("__BODY__", '\n'.join(sections)).replace("__SOURCES__", source_html)
    html = html.replace("__PROVENANCE__", provenance).replace("__GENERATED__", escape(generated))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return dict(output=str(output), config_recorded=config is not None,
                teammate_count=18, ego_evaluation_imported=ego_evaluation is not None,
                ego_evaluation_gate=ego_gate,
                report_sections=4, generated_at=generated)


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><meta name="theme-color" content="#5e3a89">
<title>HSP · Ego agent 实验报告</title>
<style>
:root{--purple:#60358c;--deep:#342047;--ink:#292332;--muted:#696172;--line:#e2d9ed;--pale:#f3edf8;--paper:#fff;--bg:#faf8fc}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:80px}body{margin:0;color:var(--ink);background:var(--bg);font:16px/1.85 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans SC","PingFang SC","Microsoft YaHei",sans-serif}.en{display:none}html[lang=en] .zh{display:none}html[lang=en] .en{display:initial}
a{color:var(--purple);text-underline-offset:4px}a:focus-visible,button:focus-visible{outline:3px solid #aa85d2;outline-offset:4px}header{background:rgba(250,248,252,.96);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5}.top{max-width:1160px;margin:auto;padding:13px 26px;display:flex;align-items:center;justify-content:space-between;gap:16px}.brand{color:var(--deep);font-size:15px;letter-spacing:.06em;font-weight:700;text-decoration:none}.brand span{font-weight:400;color:var(--muted);padding-left:13px;border-left:1px solid var(--line);margin-left:13px}.lang{display:flex;gap:4px}.lang button{font:inherit;font-size:13px;border:0;background:transparent;color:var(--muted);padding:5px 12px;border-radius:6px;cursor:pointer}.lang button[aria-pressed=true]{background:var(--purple);color:white}
main{max-width:1100px;margin:auto;padding:44px 26px 70px}.hero{padding:16px 0 30px;border-bottom:1px solid var(--line)}.eyebrow{font-size:12px;color:var(--purple);font-weight:650;letter-spacing:.13em;margin:0 0 14px}.hero h1{font-size:clamp(29px,4.2vw,46px);line-height:1.3;letter-spacing:-.02em;margin:0 0 18px;color:var(--deep)}.hero .lead{max-width:850px;color:var(--muted);font-size:17px}.meta{font-size:13px;color:var(--muted)}.scope{display:inline-block;padding:3px 11px;background:var(--pale);border-radius:4px;color:var(--purple);font-size:12px;margin-right:10px}
nav{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:28px 0 12px}nav a{border:1px solid var(--line);padding:12px 15px;border-radius:6px;text-decoration:none;background:white;font-size:14px}nav b{display:block;font-size:11px;font-weight:500;color:#9277ae}section{padding:35px 0 16px;border-bottom:1px solid var(--line)}.section-title{display:flex;gap:13px;align-items:center;margin-bottom:18px}.section-title .number{font-size:13px;color:var(--purple);border-bottom:2px solid var(--purple);line-height:1.6}h2{font-size:25px;color:var(--deep);margin:0;line-height:1.5}h3{font-size:18px;margin:29px 0 12px;color:var(--deep)}p{margin:12px 0}.callout{border-left:3px solid #9a70bf;padding:16px 20px;background:var(--pale);border-radius:0 6px 6px 0}.pending{background:#f7f4fa;border-left-color:#bca8ce}.muted{font-size:14px;color:var(--muted)}.table-wrap{overflow:auto;margin:18px 0}table{border-collapse:collapse;min-width:570px;width:100%;font-size:14px;background:var(--paper)}th,td{padding:12px 15px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{font-weight:600;color:var(--deep);background:var(--pale);line-height:1.6}tbody tr:last-child td{border-bottom:1px solid #cab7db}td:first-child{min-width:125px}caption{text-align:left;color:var(--muted);font-size:13px;padding:0 0 10px;caption-side:bottom;padding-top:9px}.seed-list{display:flex;gap:7px;flex-wrap:wrap;margin:10px 0 20px}.seed-list span{background:#eee6f5;border:1px solid var(--line);min-width:33px;text-align:center;border-radius:4px;color:var(--purple);font-size:13px}figure{margin:24px 0}figure img{display:block;max-width:100%;height:auto;border:1px solid var(--line);background:white;border-radius:5px}figcaption{font-size:13px;color:var(--muted);margin-top:10px}footer{padding-top:29px;color:var(--muted);font-size:13px}footer .sources{line-height:2.2}footer code{font-size:11px;overflow-wrap:anywhere}.hash{font-size:11px}.skip{position:absolute;top:-70px;left:10px;background:white;padding:10px;z-index:20}.skip:focus{top:0}
@media(max-width:720px){main{padding:25px 18px 50px}.top{padding:12px 18px}.brand span{display:none}nav{grid-template-columns:repeat(2,1fr)}h2{font-size:22px}.hero .lead{font-size:16px}section{padding-top:28px}th,td{padding:10px 12px}}
@media print{header{position:static;background:white}.lang,nav,.skip{display:none}body,main{background:white}main{padding:0;max-width:none}section{break-inside:auto}h2,h3{break-after:avoid}tr,figure,.callout{break-inside:avoid}.table-wrap{overflow:visible}table{min-width:0;font-size:10px}th,td{padding:6px 8px}.hero h1{font-size:28px}p{font-size:11px}a{color:inherit;text-decoration:none}.hash{font-size:8px}}
</style></head><body>
<a class="skip" href="#main"><span class="zh">跳转到正文</span><span class="en" lang="en">Skip to content</span></a>
<header><div class="top"><a class="brand" href="#main">NEST / HSP<span>EXPERIMENT REPORT</span></a><div class="lang" role="group" aria-label="Language"><button id="zh" type="button" aria-pressed="true">中文</button><button id="en" type="button" aria-pressed="false" lang="en">English</button></div></div></header>
<main id="main"><div class="hero"><p class="eyebrow">OVERCOOKED · COUNTER CIRCUIT</p><h1><span class="zh">HSP ego agent 实验报告</span><span class="en" lang="en">HSP ego agent experiment</span></h1><p class="lead"><span class="zh">基于固定 teammate pool 训练共享 ego，检验对不同协作伙伴的适应能力。</span><span class="en" lang="en">Train one shared ego on a fixed teammate pool to evaluate adaptation across collaboration partners.</span></p><p class="meta"><span class="scope">BIASED-ONLY · 18 TEAMMATES</span><span class="zh">协议、证据与结果解释</span><span class="en" lang="en">Protocol, evidence and interpretation</span></p></div>
<nav aria-label="Contents"><a href="#question"><b>01</b><span class="zh">研究问题</span><span class="en" lang="en">Research question</span></a><a href="#protocol"><b>02</b><span class="zh">训练协议</span><span class="en" lang="en">Training protocol</span></a><a href="#results"><b>03</b><span class="zh">evaluation 结果</span><span class="en" lang="en">Evaluation results</span></a><a href="#interpretation"><b>04</b><span class="zh">结论边界</span><span class="en" lang="en">Interpretation limits</span></a></nav>
__BODY__
<footer><p><strong><span class="zh">数据与复验依据</span><span class="en" lang="en">Sources and reproducibility</span></strong></p><p class="sources">__SOURCES__</p>__PROVENANCE__<p><span class="zh">报告生成时间：</span><span class="en" lang="en">Report generated: </span>__GENERATED__</p><p><span class="zh">报告中的未测量项保持空缺；后续更新不改变原始 evaluation 的适用范围。</span><span class="en" lang="en">Unmeasured values remain blank. Future updates preserve the scope of each original evaluation.</span></p></footer>
</main>
<script>
(()=>{const buttons=[document.getElementById('zh'),document.getElementById('en')];function setLanguage(lang){document.documentElement.lang=lang==='en'?'en':'zh-CN';buttons.forEach(button=>button.setAttribute('aria-pressed',String(button.id===lang)));document.title=lang==='en'?'HSP · Ego agent experiment':'HSP · Ego agent 实验报告';try{localStorage.setItem('hsp-report-language',lang)}catch(_){}}buttons.forEach(button=>button.addEventListener('click',()=>setLanguage(button.id)));try{if(localStorage.getItem('hsp-report-language')==='en')setLanguage('en')}catch(_){}})();
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hsp_ego_counter_circuit_biased18.json")
    parser.add_argument("--pool", type=Path, default=ROOT / "outputs/hsp_population_20261209/selected/selected_pool.json")
    parser.add_argument("--check-dir", type=Path, default=ROOT / "outputs/hsp_teammate_check_20261210")
    parser.add_argument("--ego-run-dir", type=Path, default=ROOT / "outputs/hsp_ego_biased18_20261210/train_001")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/hsp-ego/index.html")
    args = parser.parse_args()
    print(json.dumps(build(args), ensure_ascii=False))


if __name__ == "__main__":
    main()
