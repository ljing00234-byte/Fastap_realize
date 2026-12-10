"""Render a bilingual LBF interface report from a completed GPU probe; no simulation."""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lbf_gpu.config import LBFConfig

DEFAULT_PROBE = ROOT / "outputs/lbf_environment_20261210_final/probe.json"
DEFAULT_OUTPUT = ROOT / "reports/lbf-environment/index.html"


def text(zh, en, tag="span"):
    return f'<{tag}><span class="zh">{escape(str(zh))}</span><span class="en" lang="en">{escape(str(en))}</span></{tag}>'


def table(headers, rows):
    return ('<div class="table-wrap"><table><thead><tr>'
            + ''.join(text(*item, "th") for item in headers) + '</tr></thead><tbody>'
            + ''.join('<tr>' + ''.join(text(*cell, "td") for cell in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')


def read(path):
    return json.loads(path.read_text())


def load_passed(probe_path):
    """Do not populate results from failed, unmonitored or incomplete records."""
    try:
        probe = read(probe_path)
        tests = read(probe_path.parent / "tests.json")
        monitors = [read(p) for p in sorted(probe_path.parent.glob("launches/*/monitor.json"))]
        if (probe.get("status") != "passed" or probe.get("backend") != "gpu"
                or probe.get("physical_gpu") != 2 or probe.get("trained_agents") is not False
                or probe.get("scope") != "environment_interface_validation_only"
                or any(probe.get(k) is not True for k in (
                    "all_arrays_on_gpu", "same_key_replay_exact", "all_outputs_finite"))):
            return None
        if (tests != probe.get("tests") or tests.get("successful") is not True
                or type(tests.get("tests_run")) is not int or tests["tests_run"] < 1
                or any(tests.get(k) != 0 for k in ("failures", "errors", "skipped"))):
            return None
        accepted = [m for m in monitors if m.get("status") == "complete" and m.get("returncode") == 0
                    and not m.get("error") and m.get("initial_snapshot", {}).get("physical_index") == 2
                    and m.get("initial_snapshot", {}).get("uuid") == probe.get("gpu_uuid")]
        if not accepted:
            return None
        monitor = accepted[-1]
        if (monitor.get("sampled_process_peak_mib", 0) <= 0
                or monitor["sampled_process_peak_mib"] > probe["expected_peak_mib"]
                or monitor["sampled_project_peak_mib"] > monitor["effective_budget_mib"]):
            return None
        config = LBFConfig.from_dict(probe["spec"]["config"])
        if (probe["spec"].get("engine_version") != "1.1.0"
                or probe["adapter_protocol"]["config"] != config.to_dict()):
            return None
        board = probe["initial_board"]
        if (board["grid_size"] != config.grid_size or len(board["agents"]) != config.num_agents
                or len(board["foods"]) != config.num_food):
            return None
        for entity in board["agents"] + board["foods"]:
            if (len(entity["position"]) != 2 or any(type(x) is not int or not 0 <= x < config.grid_size
                                                    for x in entity["position"])
                    or type(entity["level"]) is not int or entity["level"] < 1
                    or type(entity["id"]) is not int):
                return None
        return probe, tests, monitor
    except (OSError, ValueError, TypeError, KeyError):
        return None


def board_svg(board):
    """Draw only the saved initial state; no game transition is computed here."""
    size, cell, margin = board["grid_size"], 52, 30
    extent = size * cell + 2 * margin
    items = [f'<svg class="board" viewBox="0 0 {extent} {extent}" role="img" aria-labelledby="board-title">',
             '<title id="board-title">Recorded LBF initial state / 实际 LBF 初始棋盘</title>',
             f'<rect width="{extent}" height="{extent}" rx="14" fill="#faf7ff"/>']
    for row in range(size):
        for col in range(size):
            x, y = margin + col * cell, margin + row * cell
            items.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="#fff" stroke="#ded2ed"/>')
    for index in range(size):
        middle = margin + index * cell + cell / 2
        items += [f'<text x="{middle}" y="19" text-anchor="middle" fill="#77638b" font-size="11">{index}</text>',
                  f'<text x="15" y="{middle+4}" text-anchor="middle" fill="#77638b" font-size="11">{index}</text>']
    for group, prefix in (("foods", "F"), ("agents", "A")):
        for entity in board[group]:
            row, col = entity["position"]
            x, y = margin + col * cell + cell / 2, margin + row * cell + cell / 2
            if group == "agents":
                items.append(f'<circle cx="{x}" cy="{y}" r="22" fill="#71459f"/>')
                fill = "#fff"
            else:
                items.append(f'<rect x="{x-20}" y="{y-20}" width="40" height="40" rx="8" fill="#e9dcf7" stroke="#a681c8"/>')
                fill = "#543376"
            items += [f'<text x="{x}" y="{y-3}" text-anchor="middle" fill="{fill}" font-size="12" font-weight="700">{prefix}{entity["id"]}</text>',
                      f'<text x="{x}" y="{y+12}" text-anchor="middle" fill="{fill}" font-size="11">L{entity["level"]}</text>']
    return ''.join(items) + '</svg>'


STYLE = """
:root{--ink:#30243f;--muted:#736480;--purple:#70439f;--line:#e4d8ee;--soft:#f2ebfa}*{box-sizing:border-box}
body{margin:0;background:#faf8fd;color:var(--ink);font:16px/1.8 system-ui,-apple-system,'Segoe UI',sans-serif}.en{display:none}html[data-lang=en] .zh{display:none}html[data-lang=en] .en{display:initial}
.shell{max-width:1200px;margin:auto;padding:36px 26px 60px}.top{display:flex;justify-content:space-between;align-items:center;color:var(--muted);font-size:13px}button{border:1px solid #c4acd9;background:#fff;color:var(--purple);padding:8px 16px;border-radius:24px;cursor:pointer}a{color:var(--purple);overflow-wrap:anywhere;text-underline-offset:3px}a:focus-visible,button:focus-visible{outline:3px solid #af8dd0;outline-offset:3px}
header{padding:22px 0 30px;border-bottom:1px solid var(--line)}h1{font-size:clamp(28px,4vw,42px);line-height:1.3;margin:12px 0}header p{max-width:870px;color:var(--muted)}.layout{display:grid;grid-template-columns:205px minmax(0,1fr);gap:30px;margin-top:30px}nav{position:sticky;top:22px;align-self:start;background:var(--soft);padding:20px;border-radius:15px;font-size:14px}nav a{display:block;padding:10px 0;text-decoration:none}
section{background:#fff;border:1px solid var(--line);border-radius:17px;padding:26px 28px;margin-bottom:24px;scroll-margin-top:24px}h2{font-size:24px;margin:0 0 18px;line-height:1.4}h3{font-size:18px}.table-wrap{overflow:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;min-width:130px}th{background:#f6f1fb;color:#563573}p{margin:15px 0}.note{background:var(--soft);border-left:3px solid #a77dc8;padding:12px 17px;border-radius:0 8px 8px 0}.muted,figcaption{color:var(--muted);font-size:13px}figure{margin:24px 0}.board{display:block;width:min(100%,440px);height:auto;margin:auto}figcaption{margin:14px auto 0;max-width:600px}.legend{display:flex;gap:22px;justify-content:center;font-size:14px;color:var(--muted)}pre{background:#f4eff9;border-radius:10px;padding:16px;overflow:auto;font-size:13px;line-height:1.65}code{font-size:.9em}footer{font-size:13px;color:var(--muted);padding-top:18px;border-top:1px solid var(--line)}
@media(max-width:820px){.shell{padding:24px 16px}.layout{grid-template-columns:1fr;gap:20px}nav{position:static;display:flex;gap:14px;flex-wrap:wrap}section{padding:23px 18px}}@media print{nav,button{display:none}.layout{display:block}section{break-inside:avoid;border:0;padding:12px 0}body{background:white}}
"""


def build(probe_path=DEFAULT_PROBE, output=DEFAULT_OUTPUT):
    probe_path, output = Path(probe_path).resolve(), Path(output).resolve()
    probe_path.relative_to(ROOT)
    output.relative_to(ROOT)
    accepted = load_passed(probe_path)
    probe, tests, monitor = accepted if accepted else ({}, {}, {})
    cfg = LBFConfig.from_dict(probe["spec"]["config"]) if accepted else LBFConfig()
    config = cfg.to_dict()
    headings = (("environment", "环境说明", "Environment"), ("interface", "接口约定", "Interface"),
                ("validation", "验证结果", "Validation"), ("usage", "使用示例", "Usage"))
    body = '<div class="shell"><div class="top">' + text("环境与接口说明", "ENVIRONMENT AND INTERFACE")
    body += '<button id="language" type="button" aria-label="Switch language">English</button></div><header>'
    body += text("LBF：独立 GPU 环境", "LBF: independent GPU environment", "h1")
    body += text("通过清晰的 state、observation 与 joint actions 接口连接游戏和学习方法。此页记录环境设置及验证证据，不呈现未进行的 agent 训练结果。",
                 "The game connects to learning methods through explicit state, observation and joint-action interfaces. This page documents the environment and validation evidence, without presenting unperformed agent-training results.", "p")
    body += '</header><div class="layout"><nav aria-label="Contents">'
    for index, (anchor, zh, en) in enumerate(headings, 1):
        body += f'<a href="#{anchor}">' + text(f"{index:02d}　{zh}", f"{index:02d}  {en}") + '</a>'
    body += '</nav><main><section id="environment">' + text("环境说明", "Environment", "h2")
    body += text("游戏使用 Jumanji 1.1.0 的原生 Level-Based Foraging transition。默认参数对应本项目 JaxAHT 的 lbf_7x7_nolevels 设置；环境模块本身不加载 JaxAHT 的 agent 或 training pipeline。",
                 "Game transitions use native Level-Based Foraging from Jumanji 1.1.0. The default parameters correspond to this project's JaxAHT lbf_7x7_nolevels setup; the environment module does not load JaxAHT agents or its training pipeline.", "p")
    rows = [(("Grid / agent / food", "Grid / agents / food"), (f"{cfg.grid_size}×{cfg.grid_size} / {cfg.num_agents} / {cfg.num_food}",)*2),
            (("fov / horizon", "fov / horizon"), (f"{cfg.fov} / {cfg.horizon}",)*2),
            (("agent level", "Agent level"), (f"1–{cfg.max_agent_level}",)*2),
            (("force_coop / normalize_reward", "force_coop / normalize_reward"), (f"{cfg.force_coop} / {cfg.normalize_reward}",)*2),
            (("penalty / team_reward_reduction", "penalty / team_reward_reduction"), (f"{cfg.penalty} / {cfg.team_reward_reduction}",)*2)]
    body += table((("参数", "Parameter"), ("取值", "Value")), rows)
    body += text("默认任务名称中的 nolevels 不表示所有 level 都为 1：两名 agent 的 level 从 1–2 取值，food level 为两者之和。horizon 显式设为 100，依据 Jumanji 1.1.0 constructor 的实际参数；其 docstring 中的 200 与代码不一致。",
                 "The default task name nolevels does not mean every level is 1: the two agents have levels sampled from 1–2, and each food level is their sum. The horizon is explicitly 100, following the actual Jumanji 1.1.0 constructor; its docstring's value of 200 differs from the code.", "p")
    if accepted:
        body += '<figure>' + board_svg(probe["initial_board"])
        body += '<div class="legend">' + text("圆形 A：agent；方形 F：food；L：level", "Circle A: agent; square F: food; L: level") + '</div>'
        body += text(f"图示来自已保存的 initial_board：seed {probe['seed']}，batch 中第 0 个环境的初始 state。行列编号从 0 开始；本图没有重新运行或模拟游戏。",
                     f"Recorded initial_board: seed {probe['seed']}, initial state of batch environment 0. Rows and columns start at 0. No game simulation was performed to render this figure.", "figcaption") + '</figure>'
    body += '</section><section id="interface">' + text("接口约定", "Interface", "h2")
    body += table((("接口", "API"), ("职责", "Responsibility")), [
        (("reset(key)",)*2, ("返回 observation 与 state；随机性由 PRNG key 显式传入。", "Return observation and state; randomness is supplied explicitly through a PRNG key.")),
        (("observe / action_mask / global_state",)*2, ("分别读取 agent observation、动作 mask 与供 centralized critic 选用的全局 state。", "Read agent observations, action masks and a global state available to a centralized critic.")),
        (("step(key, state, joint_actions)",)*2, ("推进一次真实 transition，不隐式 auto-reset。", "Advance one actual transition without implicit auto-reset.")),
        (("step_and_reset(...)",)*2, ("显式选择 auto-reset；info 保留 final_observation 与 final_state。", "Opt into auto-reset; info retains final_observation and final_state.")),
        (("spec",)*2, ("记录 shape、dtype、动作语义、reward 和角色顺序。", "Document shapes, dtypes, action meanings, rewards and agent order."))])
    body += text("默认 agents_view 为 [2, 15]，action_mask 为 [2, 6]，global_state 为 [21]。LBFTransition 返回原生 agent_rewards、独立 team_reward、terminated 和 truncated。环境不生成 policy、不分配 ego、不采样 teammate，也不管理 optimizer 或 recurrent hidden state。",
                 "Default agents_view is [2, 15], action_mask is [2, 6], and global_state is [21]. LBFTransition returns native agent_rewards, a separate team_reward, terminated and truncated. The environment creates no policies, assigns no ego role, samples no teammates and manages neither optimizers nor recurrent hidden state.", "p")
    body += text("默认 team_reward = mean(agent_rewards)，与 JaxAHT 的共享 mean 口径一致。收完三份 food 时，累计原生 reward 的 sum 为 1，累计 team_reward 为 0.5。报告需明确采用哪一种 return，不能把两者混用；本模块没有 hidden reward shaping。",
                 "By default, team_reward = mean(agent_rewards), matching JaxAHT's shared-mean convention. Collecting all three food items gives a cumulative sum of native rewards of 1 and cumulative team_reward of 0.5. Reports must state the return convention rather than interchange them; this module adds no hidden reward shaping.", "p")
    body += text("terminated 对应 food 全部采完；truncated 对应达到 horizon 且尚未完成。timeout bootstrap 应读取 final observation，不能读取 auto-reset 后的新棋盘。训练器负责明确自己的 bootstrap 约定。",
                 "terminated means all food has been collected; truncated means the horizon was reached before completion. Timeout bootstrap must use the final observation rather than the board after auto-reset. The trainer owns its bootstrap convention.", "p")
    body += '</section><section id="validation">' + text("验证结果", "Validation", "h2")
    if accepted:
        checked_at = datetime.fromisoformat(probe["checked_at_utc"]).astimezone(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M UTC+8")
        body += text(f"已核对 passed probe、独立 tests 记录和成功结束的 GPU monitor。记录时间：{checked_at}。", f"The passed probe, separate test record and successfully completed GPU monitor were checked. Recorded at {checked_at}.", "p")
        values = [(("Contract tests",)*2, (f"{tests['tests_run']} passed; 0 failed / errors / skipped",)*2),
                  (("并行环境 × rollout steps", "Parallel environments × rollout steps"), (f"{probe['batch_size']} × {probe['rollout_steps']}",)*2),
                  (("两次 probe 合计 environment steps", "Environment steps across both probes"), (f"{probe['total_probe_environment_steps']:,}",)*2),
                  (("GPU / PRNG replay / finite",)*2, ("所有数组在 GPU；同 key replay 严格一致；输出有限。", "All arrays on GPU; exact same-key replay; finite outputs.")),
                  (("设备与采样显存峰值", "Device and sampled memory peak"), (f"physical GPU 2 / {monitor['sampled_process_peak_mib']} MiB",)*2),
                  (("共享显存预算", "Shared memory budget"), (f"{monitor['effective_budget_mib']:,} MiB",)*2),
                  (("首次 rollout（含 compilation）", "First rollout, including compilation"), (f"{probe['first_rollout_seconds_including_compile']:.4f} s",)*2),
                  (("重复 rollout（已完成 compilation）", "Repeated rollout after compilation"), (f"{probe['steady_rollout_seconds']:.4f} s",)*2)]
        body += table((("检查项", "Check"), ("观察结果", "Observed result")), values)
    else:
        body += '<div class="note">' + text("尚无同时通过 probe、tests 和 GPU monitor 核对的完整记录，因此不填入验证数值或棋盘。", "No complete record has passed probe, test and GPU-monitor checks, so validation values and the board remain unfilled.", "p") + '</div>'
    body += text("这些记录验证游戏与接口的运行，不是 agent 训练。probe 使用合法动作 mask 下的随机动作；其采食事件不代表学会合作，因此此页不报告合作成功率。rollout 用时也不能直接当作包含网络更新的训练速度。",
                 "These records validate the game and interface, not agent training. The probe samples random actions under legal-action masks; food collection does not imply learned cooperation, so no cooperation success rate is reported. Rollout timing is not a training-throughput measurement including network updates.", "p")
    body += text("尚未建立与完整 JaxAHT wrapper stack 或原始 CPU lbforaging 的全面 parity，也尚未执行 HSP、BRDiv、TrajeDi 或 NEST 的 LBF 训练。", "Full parity with the complete JaxAHT wrapper stack or original CPU lbforaging has not been established. No HSP, BRDiv, TrajeDi or NEST training on LBF is reported here.", "p")
    body += '</section><section id="usage">' + text("使用示例", "Usage", "h2")
    command = "source scripts/lbf-env.sh\nenvs/jaxaht/bin/python -B scripts/check_lbf_gpu_env.py \\\n  outputs/lbf_env_check_02 --config configs/lbf_gpu_7x7.json"
    body += '<pre><code>' + escape(command) + '</code></pre>'
    body += text("每次检查使用新的 output directory。入口会检查共享显存预算并绑定物理 GPU 2；cache 与 temporary files 保存在项目内，不启用 CPU fallback。", "Use a fresh output directory for each check. The launcher checks the shared memory budget and binds physical GPU 2; caches and temporary files stay inside the project, with no CPU fallback.", "p")
    example = "# Inside a monitored worker after GPU initialization:\nfrom lbf_gpu import LBFConfig, LBFEnvironment\nimport jax\nimport jax.numpy as jnp\n\nenv = LBFEnvironment(LBFConfig())\nreset_key, step_key = jax.random.split(jax.random.PRNGKey(7))\nobservation, state = env.reset(reset_key)\ntransition = env.step(step_key, state, jnp.array([0, 0], jnp.int32))\n# Batch externally with jax.vmap(env.reset) and jax.vmap(env.step)."
    body += '<pre><code>' + escape(example) + '</code></pre>'
    body += text("接口指南与配置", "Interface guide and configuration", "h3")
    for path, zh, en in ((ROOT / "docs/lbf-gpu-interface.md", "完整接口指南", "Full interface guide"),
                        (ROOT / "configs/lbf_gpu_7x7.json", "默认环境配置", "Default configuration"),
                        (ROOT / "requirements-lbf-gpu.txt", "依赖版本", "Dependency versions")):
        body += '<p><a href="' + escape(os.path.relpath(path, output.parent), quote=True) + '">' + text(zh, en) + '</a></p>'
    body += '<p><a href="https://instadeepai.github.io/jumanji/environments/lbf/">' + text("Jumanji 官方 LBF 文档", "Official Jumanji LBF documentation") + '</a></p>'
    body += text("在线文档可能对应其他版本。本页的参数与行为说明以已固定的 Jumanji 1.1.0 实际源码为准，尤其是 horizon 和 level 的取值。", "Online documentation may describe another version. Parameter and behavior descriptions here follow the pinned Jumanji 1.1.0 source, particularly horizon and level values.", "p")
    if accepted:
        relative = escape(os.path.relpath(probe_path, output.parent), quote=True)
        body += '<p><a href="' + relative + '">' + text("本地原始验证记录", "Local raw validation record") + '</a></p>'
    body += '</section></main></div><footer>' + text("本页由保存的环境记录生成；没有运行 CPU 游戏模拟或训练 agent。", "Generated from saved environment records; no CPU game simulation or agent training was performed.") + '</footer></div>'
    script = "document.getElementById('language').addEventListener('click',()=>{const root=document.documentElement;const en=root.dataset.lang!=='en';root.dataset.lang=en?'en':'zh';root.lang=en?'en':'zh-CN';document.getElementById('language').textContent=en?'中文':'English';document.title=en?'LBF · Independent GPU environment':'LBF · 独立 GPU 环境';});"
    html = '<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>LBF · 独立 GPU 环境</title><style>' + STYLE + '</style></head><body>' + body + '<script>' + script + '</script></body></html>\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    return dict(output=str(output), verified_probe_imported=bool(accepted), sections=4,
                tests_run=tests.get("tests_run"), sampled_peak_mib=monitor.get("sampled_process_peak_mib"),
                trained_agents=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.probe, args.output)))


if __name__ == "__main__":
    main()
