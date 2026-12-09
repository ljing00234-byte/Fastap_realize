"""Export measured frozen-BRDiv-pool ego artifacts to HTML and PNG/PDF.

HTML export uses the standard library. Plotting uses the existing Matplotlib
installation and never imports a learning framework or starts a GPU workload.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def payload_for(run, pipeline_check=False):
    records, warnings = [], []
    path = run / "training.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                warnings.append("The final incomplete training-log line was not included.")
                break
            raise
    names = ("config.json", "training.jsonl", "validation.json", "evaluation.json",
             "episode_traces.json")
    return {"exported_at": datetime.now(timezone.utc).isoformat(), "run_name": run.name,
            "purpose": "pipeline_check" if pipeline_check else "seen_pool_ego_evaluation",
            "config": read_json(run / "config.json", {}), "training": records,
            "validation": read_json(run / "validation.json", []),
            "evaluation": read_json(run / "evaluation.json", {}),
            "traces": read_json(run / "episode_traces.json", {}),
            "present_files": [name for name in names if (run / name).exists()],
            "warnings": warnings}


def export_html(run, payload):
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for source, replacement in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                                ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        encoded = encoded.replace(source, replacement)
    target = run / "report" / "standalone.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(HTML.replace("__MEASURED_PAYLOAD__", encoded))
    return target


def export_figures(run, payload):
    cache = ROOT / ".cache" / "nest" / "matplotlib"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    records, evaluation = payload["training"], payload["evaluation"]
    rows = evaluation.get("results", [])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    x = [r["environment_steps"] / 1e6 for r in records]
    y = [np.nan if r.get("episode_mean_return") is None else r["episode_mean_return"] for r in records]
    axes[0].plot(x, y, color="#60378c", label="Training episode mean", linewidth=1.6)
    markers = ("o", "s", "^", "D", "v", "P", "X", "*")
    for offset, member in enumerate(sorted({r["member"] for r in rows})):
        points = [(v["environment_steps"] / 1e6, item["mean"])
                  for v in payload["validation"] for item in v.get("results", [])
                  if item["member"] == member]
        if points:
            axes[0].plot(*zip(*points), linestyle="none", marker=markers[offset % len(markers)],
                         markersize=4, label=f"Validation: teammate {member}")
    axes[0].set(title="One shared ego: learning", xlabel="Environment transitions (million)",
                ylabel="Sparse team return")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7, frameon=False)
    axes[0].grid(alpha=0.15)
    axes[1].plot(x, [r.get("entropy", np.nan) for r in records], color="#60378c", label="Ego action entropy")
    axes[1].axhline(np.log(6), color="#999", linewidth=.8, linestyle=":")
    axes[1].set(title="Exploration and shaping", xlabel="Environment transitions (million)",
                ylabel="Ego action entropy (nats)")
    twin = axes[1].twinx()
    twin.plot(x, [r.get("shaping_weight", np.nan) for r in records], color="#277e80", linestyle="--", label="Shaping weight")
    twin.set_ylabel("Training shaping coefficient", color="#277e80")
    axes[1].legend(loc="upper left", fontsize=8)
    twin.legend(loc="upper right", fontsize=8)
    for axis in axes[:2]:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        if x:
            axis.set_xlim(0, max(max(x), 1e-6) * 1.02)
    positions = np.arange(len(rows))
    if rows:
        errors = [r.get("standard_error") for r in rows]
        errors = errors if all(isinstance(x, (float, int)) for x in errors) else None
        axes[2].bar(positions-.18, [r["mean"] for r in rows], width=.34, color="#60378c",
                    yerr=errors, capsize=2, label="Shared ego (mean ± SE)")
        if all(isinstance(r.get("reference_selfplay_mean"), (float, int)) for r in rows):
            axes[2].bar(positions+.18, [r["reference_selfplay_mean"] for r in rows], width=.34,
                        color="#c4b1d7", label="Original matched BRDiv pair")
        for key, label, color, marker in (("ego_stay_mean", "Ego stays", "#277e80", "x"),
                                           ("ego_random_mean", "Random ego", "#bb8743", ".")):
            if all(isinstance(r.get(key), (float, int)) for r in rows):
                axes[2].plot(positions, [r[key] for r in rows], linestyle="none", marker=marker,
                             color=color, label=label)
        axes[2].set_xticks(positions, [str(r["member"]) for r in rows])
    else:
        axes[2].text(.5, .5, "Evaluation not yet recorded", ha="center", transform=axes[2].transAxes)
    axes[2].set(title=f"Seen teammates: {evaluation.get('episodes_per_member', '—')} episodes each",
                xlabel="Frozen role-1 teammate", ylabel="Sparse team return")
    axes[2].legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=1, fontsize=7, frameon=False)
    axes[2].grid(axis="y", alpha=.15)
    scope = ("PIPELINE CHECK ONLY; not a trained result" if payload["purpose"] == "pipeline_check"
             else "Single seed; training-pool evaluation, not unseen-teammate generalization")
    seed = evaluation.get("training_seed", payload["config"].get("seed", "—"))
    fig.suptitle(f"PPO ego (agent_0) with frozen BRDiv teammates · Counter Circuit · seed {seed}\n{scope}", fontsize=10)
    destination = run / "figures"
    destination.mkdir(exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(destination / f"ego_results.{extension}", dpi=180)
    plt.close(fig)
    return destination


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ego / BRDiv</title>
<style>
:root{--ink:#30213f;--muted:#766981;--purple:#60378c;--pale:#f4eff9;--line:#ddd3e8;--paper:#faf8fc;--teal:#277e80}*{box-sizing:border-box}body{margin:0;border-top:5px solid var(--purple);background:var(--paper);color:var(--ink);font:16px/1.7 "Noto Sans CJK SC","PingFang SC",system-ui,sans-serif}header,main,footer{width:min(1120px,calc(100% - 40px));margin:auto}header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:24px 0;border-bottom:1px solid var(--line)}header b{color:var(--purple);letter-spacing:.07em}h1,h2,h3,p{margin:0}h1,h2{font-family:"Noto Serif CJK SC","Songti SC",Georgia,serif;font-weight:600}h1{font-size:clamp(30px,4vw,48px);line-height:1.35;margin:14px 0}h2{font-size:25px;margin-bottom:12px}h3{font-size:17px;margin-bottom:12px}.hero{padding:36px 0 24px}.eyebrow{color:var(--purple);font-size:12px;letter-spacing:.1em;font-weight:700}.muted,small{color:var(--muted)}.small{font-size:13px}.notice{border-left:3px solid #9b7cb5;background:#eee6f6;padding:13px 17px;border-radius:3px;margin:18px 0;font-size:14px}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:10px 0 32px}.metric,.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:20px;min-width:0}.metric span{display:block;font-size:13px;color:var(--muted)}.metric strong{display:block;font-size:25px;color:var(--purple);overflow-wrap:anywhere}.section{border-top:1px solid var(--line);padding:30px 0}.section>.card{margin-top:18px}.plot{display:block;width:100%;min-height:180px}.plot text{font:12px system-ui,sans-serif;fill:var(--muted)}.plot .axis{stroke:#ded5e7;stroke-width:1}.legend{display:flex;flex-wrap:wrap;gap:10px 24px;font-size:13px;color:var(--muted);margin:10px 0}.legend i{display:inline-block;width:22px;height:7px;margin-right:7px}.lang{display:flex;border:1px solid var(--line);border-radius:7px;padding:3px;background:#fff}button,select,input{font:inherit}button,select{border:1px solid var(--line);border-radius:6px;padding:6px 13px;background:white;color:var(--purple);cursor:pointer}.lang button{font-size:13px;border:0}.lang button[aria-pressed=true],button.primary{background:var(--purple);color:#fff}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #b893da;outline-offset:3px}.scroll{width:100%;max-width:100%;overflow-x:auto;overscroll-behavior-x:contain}.bars{display:block;min-width:620px;width:100%;height:auto}.bars text{font:13px system-ui,sans-serif;fill:var(--ink)}table{border-collapse:collapse;width:100%;min-width:790px;font-size:13px}th,td{text-align:right;padding:9px 12px;border-bottom:1px solid #eee7f4;white-space:nowrap}th{font-weight:500;color:var(--muted)}th:first-child,td:first-child{text-align:left}.empty{padding:30px 12px;background:var(--pale);text-align:center;color:var(--muted);border-radius:6px}.replaygrid{display:grid;grid-template-columns:1.6fr 1fr;gap:22px;margin-top:18px}canvas{display:block;width:100%;height:auto;border-radius:8px;background:#eee7f4}.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:14px}.controls input{flex:1;min-width:100px;accent-color:var(--purple)}.controls label{font-size:13px}.frameinfo{display:grid;grid-template-columns:1fr 1fr;gap:9px;font-size:14px;margin-top:18px}.frameinfo div{padding:9px 11px;background:var(--pale);border-radius:6px}.frameinfo span{display:block;font-size:12px;color:var(--muted)}.trace-toolbar{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:16px 0;font-size:14px}.trace-toolbar select{max-width:100%}.trace-note{font-size:13px;overflow-wrap:anywhere;margin-top:12px}.sources{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:18px}pre{font:12px/1.8 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:0}details{margin:15px 0}summary{cursor:pointer;color:var(--purple);font-size:14px}footer{padding:25px 0 40px;font-size:12px;color:var(--muted)}[hidden]{display:none!important}@media(max-width:760px){header,main,footer{width:calc(100% - 28px)}header b{font-size:13px}.lang button{padding:6px 9px}.metrics{grid-template-columns:1fr 1fr}.metric,.card{padding:15px}.metric strong{font-size:21px}.replaygrid,.sources{grid-template-columns:1fr}.section{padding:24px 0}.hero{padding-top:25px}}@media print{.lang,.controls{display:none}body{background:#fff}header,main,footer{width:100%}.card{break-inside:avoid}}
</style></head><body>
<header><b>EGO / BRDiv TEAMMATES</b><div class="lang"><button data-language="zh" aria-pressed="true">中文</button><button data-language="en" aria-pressed="false">English</button></div></header>
<main><div class="hero"><div class="eyebrow" data-i18n="eyebrow"></div><h1 data-i18n="title"></h1><p class="muted" data-i18n="lead"></p><div class="notice" id="scope" data-i18n="scope"></div></div>
<div class="metrics"><div class="metric"><span data-i18n="steps"></span><strong id="steps">—</strong></div><div class="metric"><span data-i18n="functional"></span><strong id="functional-members">—</strong></div><div class="metric"><span data-i18n="episodes"></span><strong id="episodes">—</strong></div><div class="metric"><span data-i18n="seed"></span><strong id="seed">—</strong></div></div>
<section class="section"><h2 data-i18n="trainingTitle"></h2><p class="small muted" data-i18n="trainingNote"></p><div class="card"><div id="training-plot"></div><details><summary data-i18n="auxiliary"></summary><div id="shaping-plot"></div><div id="entropy-plot"></div><div id="lr-plot"></div></details></div></section>
<section class="section"><h2 data-i18n="evaluationTitle"></h2><p class="small muted" data-i18n="evaluationNote"></p><div class="notice" id="evaluation-status"></div><div class="card"><div class="legend"><span><i style="background:#60378c"></i><span data-i18n="ego"></span></span><span><i style="background:#c4b1d7"></i><span data-i18n="reference"></span></span></div><div class="scroll" id="bars"></div><p class="small muted" data-i18n="referenceNote"></p></div><div class="card"><h3 data-i18n="detailTitle"></h3><div class="scroll" id="results-table"></div><p class="small muted" data-i18n="tailNote"></p></div></section>
<section class="section"><h2 data-i18n="replayTitle"></h2><p class="small muted" data-i18n="replayNote"></p><div class="trace-toolbar"><label for="trace-member" data-i18n="chooseTrace"></label><select id="trace-member"></select></div><div id="replay-empty" class="empty" data-i18n="waitingTrace"></div><div class="replaygrid" id="replay" hidden><div class="card"><canvas id="board" role="img" width="960" height="600"></canvas><div class="controls"><button id="play" class="primary" data-i18n="play"></button><button id="restart" data-i18n="restart"></button><input id="scrub" type="range" min="0" step="1" value="0"><label><span data-i18n="speed"></span> <select id="speed"><option value="5">5 fps</option><option value="10" selected>10 fps</option><option value="20">20 fps</option><option value="40">40 fps</option></select></label></div></div><div class="card"><h3 id="trace-label"></h3><p class="small muted" data-i18n="roles"></p><div class="frameinfo" id="frameinfo"></div><p class="trace-note" id="trace-seed"></p><p class="trace-note muted" data-i18n="fixedTrace"></p></div></div></section>
<section class="section"><h2 data-i18n="provenanceTitle"></h2><div class="sources"><div class="card"><h3 data-i18n="files"></h3><pre id="provenance"></pre></div><div class="card"><h3 data-i18n="configTitle"></h3><pre id="config"></pre></div></div></section>
</main><footer data-i18n="footer"></footer>
<script type="application/json" id="measured-data">__MEASURED_PAYLOAD__</script><script>
'use strict';
const DATA=JSON.parse(document.getElementById('measured-data').textContent);
const TEXT={zh:{eyebrow:'共享 EGO · 冻结 BRDiv 队友',title:'与 BRDiv 队友合作的 ego',lead:'在 Overcooked Counter Circuit 中训练一个共享 PPO ego，分别观察它与八个学习得到的队友如何配合。',scope:'一个前馈 PPO ego 固定为玩家 0；BRDiv 玩家 1 队友的参数冻结，回合开始时抽取队友，回合内不换。ego 不接收队友编号。这是单训练种子的训练池内评估，不代表未见队友泛化，也不等于复现原论文的 ad-hoc 学习器或验证 NEST 的三项动机。',pipeline:'这是短程全流程检查，只核对采样、训练、保存、重载、评估和回放链路，不能作为充分训练后的性能证据。',pipelineTitle:'Ego 全流程检查',steps:'环境交互步数',functional:'合作功能检查通过',episodes:'每队友评估回合',seed:'训练随机种子',trainingTitle:'共享 ego 的学习过程',trainingNote:'曲线显示训练中已完成回合的原始团队回报；无完整回合的记录保留缺失，不补零、不平滑。',auxiliary:'查看奖励塑形、探索和学习率',evaluationTitle:'分别与冻结队友评估',evaluationNote:'所有评估均使用原始出餐回报，不含奖励塑形；每份评估使用重新加载的同一个 ego。',ego:'共享 ego',reference:'原 BRDiv 同编号搭档参考',referenceNote:'浅紫色参考来自原 BRDiv 两个同编号角色的自配对结果，不是最佳响应、性能上限或等训练预算比较。参考与本轮 ego 的评估随机种子不保证一致。',detailTitle:'逐队友结果与低回报情况',tailNote:'“有出餐”仅表示该回合至少出餐一次，不等于稳定高产。最低回报保留低分回合；随机和等待对照中队友仍使用自己的冻结策略。',member:'队友',mean:'平均回报',se:'标准误',minimum:'最低回报',positive:'有出餐回合',random:'随机 ego',stay:'等待 ego',referenceShort:'原搭档参考',replayTitle:'保存的真实轨迹',replayNote:'这里只播放真实环境保存的状态，不在浏览器重新模拟；单个回合不能代表总体表现。',chooseTrace:'选择队友回放',waitingTrace:'轨迹尚未生成',roles:'紫色玩家 0 为共享 ego，绿色玩家 1 为冻结的 BRDiv 队友。',fixedTrace:'每个队友使用预先固定的独立种子保存一个回合，不按最高回报挑选。画面显示动作后的状态。',play:'播放',pause:'暂停',restart:'回到开头',speed:'速度',provenanceTitle:'数据与训练设置',files:'输入记录与核验',configTitle:'运行配置',footer:'离线报告 · 只显示实测数据 · 缺失数据不会由预期结果替代',waiting:'等待实测数据',notrecorded:'未记录',pass:'通过',fail:'未通过',reload:'ego 模型重载',frozen:'队友冻结核验',check:'功能门槛：平均原始回报至少 20，且至少 80% 回合有出餐。这不证明收敛或最佳响应。',shaping:'奖励塑形权重',entropy:'ego 策略熵（nats）',lr:'学习率',xaxis:'环境步数（百万）',yaxis:'原始团队回报',return:'当前步回报',step:'时间步',cumReturn:'累计回报',traceReturn:'本局总回报',traceSeed:'回放随机种子',actions:'动作',inventory:'手持物品',recorded:'保存的环境状态',actionUnknown:'未记录',unseen:'未知',empty:'空手',wall:'台面',floor:'地面',onion:'洋葱',onionSource:'洋葱来源',plate:'盘子',plateSource:'盘子来源',goal:'出餐口',pot:'锅',soup:'汤',up:'上',down:'下',right:'右',left:'左',stayAction:'等待',interact:'交互',potEmpty:'空锅',potReady:'可出餐'},
en:{eyebrow:'SHARED EGO · FROZEN BRDiv TEAMMATES',title:'An ego for BRDiv teammates',lead:'One shared PPO ego learns to cooperate with eight learned teammates in Overcooked Counter Circuit.',scope:'One feed-forward PPO ego occupies player 0. BRDiv player-1 policies stay frozen; a teammate is sampled at episode start and kept for that episode. The ego receives no teammate ID. This is a single-training-seed, seen-pool evaluation, not unseen-teammate generalization, reproduction of the paper’s ad-hoc learner, or validation of the three NEST motivations.',pipeline:'This is a short pipeline check of sampling, training, persistence, reload, evaluation and replay. It is not evidence of adequately trained performance.',pipelineTitle:'Ego pipeline check',steps:'Environment transitions',functional:'Passing cooperation check',episodes:'Episodes per teammate',seed:'Training seed',trainingTitle:'Learning one shared ego',trainingNote:'The curve shows raw team returns from completed training episodes. Missing completed-episode values stay missing; data are not zero-filled or smoothed.',auxiliary:'Inspect shaping, exploration and learning rate',evaluationTitle:'Evaluation with each frozen teammate',evaluationNote:'Evaluation uses sparse delivery rewards without shaping. Every condition uses the same reloaded ego.',ego:'Shared ego',reference:'Original matched BRDiv pair',referenceNote:'The pale reference uses the original same-index BRDiv role pair. It is not a best response, upper bound, or equal-training-budget comparison. Its evaluation seeds need not match this ego evaluation.',detailTitle:'Per-teammate outcomes and low returns',tailNote:'A positive episode has at least one delivery; this does not imply consistently high output. Minimum returns preserve low-score episodes. Teammates retain their frozen policies in the random-ego and stay-ego controls.',member:'Teammate',mean:'Mean return',se:'Standard error',minimum:'Minimum return',positive:'Episodes with delivery',random:'Random ego',stay:'Ego stays',referenceShort:'Original pair',replayTitle:'Recorded environment trajectories',replayNote:'Only saved simulator states are played here; the browser does not simulate an episode. A single episode is not aggregate performance evidence.',chooseTrace:'Choose teammate replay',waitingTrace:'No recorded trajectory yet',roles:'Purple player 0 is the shared ego; green player 1 is the frozen BRDiv teammate.',fixedTrace:'One independently seeded episode per teammate, predetermined rather than selected for its return. Frames show post-action states.',play:'Play',pause:'Pause',restart:'Restart',speed:'Speed',provenanceTitle:'Data and training settings',files:'Input records and checks',configTitle:'Run configuration',footer:'Offline report · Measured data only · Expected outcomes never replace missing measurements',waiting:'Waiting for measured data',notrecorded:'Not recorded',pass:'Passed',fail:'Not passed',reload:'Ego checkpoint reload',frozen:'Frozen-teammate verification',check:'Functionality threshold: mean sparse return ≥20 and a delivery in at least 80% of episodes. This does not certify convergence or a best response.',shaping:'Shaping weight',entropy:'Ego action entropy (nats)',lr:'Learning rate',xaxis:'Environment transitions (million)',yaxis:'Sparse team return',return:'Step reward',step:'Step',cumReturn:'Cumulative return',traceReturn:'Episode return',traceSeed:'Replay seed',actions:'Actions',inventory:'Held items',recorded:'Saved environment state',actionUnknown:'Not recorded',unseen:'Unknown',empty:'Empty',wall:'Counter',floor:'Floor',onion:'Onion',onionSource:'Onion source',plate:'Plate',plateSource:'Plate source',goal:'Delivery',pot:'Pot',soup:'Soup',up:'Up',down:'Down',right:'Right',left:'Left',stayAction:'Stay',interact:'Interact',potEmpty:'Empty pot',potReady:'Ready'}};
let lang=new URLSearchParams(location.search).get('lang')==='en'?'en':'zh',frameIndex=0,timer=null;
const $=id=>document.getElementById(id),t=key=>TEXT[lang][key]||key,finite=x=>typeof x==='number'&&Number.isFinite(x);
const num=(x,d=1)=>finite(x)?x.toLocaleString(lang==='zh'?'zh-CN':'en-US',{maximumFractionDigits:d}):'—';
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const cfg=DATA.config||{},evaluation=DATA.evaluation||{},records=DATA.training||[],results=evaluation.results||[],traceList=DATA.traces?.traces||[];
let traceIndex=0,trace=traceList[0]||{},frames=trace.frames||[];
function chart(target,series,ylabel){
 const width=900,height=250,left=64,right=20,top=30,bottom=44,plotWidth=width-left-right,plotHeight=height-top-bottom;
 const valid=series.flatMap(s=>records.filter(r=>finite(r.environment_steps)&&finite(r[s.key])).map(r=>({x:r.environment_steps,y:r[s.key]})));
 if(!valid.length){$(target).innerHTML='<div class="empty">'+esc(t('waiting'))+'</div>';return;}
 const xmax=Math.max(...valid.map(p=>p.x),1),xmin=Math.min(0,...valid.map(p=>p.x)),ymin=Math.min(0,...valid.map(p=>p.y));let ymax=Math.max(...valid.map(p=>p.y));if(ymax<=ymin)ymax=ymin+1;
 const x=v=>left+(v-xmin)/(xmax-xmin)*plotWidth,y=v=>top+(ymax-v)/(ymax-ymin)*plotHeight;
 let svg=`<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(ylabel)}"><text x="${left}" y="16">${esc(ylabel)}</text>`;
 for(let q=0;q<=4;q++){const yy=ymin+(ymax-ymin)*q/4,xx=xmin+(xmax-xmin)*q/4;svg+=`<line class="axis" x1="${left}" y1="${y(yy)}" x2="${width-right}" y2="${y(yy)}"/><text x="${left-8}" y="${y(yy)+4}" text-anchor="end">${num(yy,Math.abs(ymax)<.01?6:1)}</text><text x="${x(xx)}" y="${height-24}" text-anchor="middle">${num(xx/1e6,2)}</text>`;}
 for(const s of series){let path='',newSegment=true;for(const r of records){if(!finite(r.environment_steps)||!finite(r[s.key])){newSegment=true;continue;}path+=`${newSegment?'M':'L'}${x(r.environment_steps).toFixed(2)},${y(r[s.key]).toFixed(2)} `;newSegment=false;}svg+=`<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;const points=records.filter(r=>finite(r.environment_steps)&&finite(r[s.key]));if(points.length===1){const p=points[0];svg+=`<circle cx="${x(p.environment_steps)}" cy="${y(p[s.key])}" r="3" fill="${s.color}"/>`;}}
 svg+=`<text x="${left+plotWidth/2}" y="${height-4}" text-anchor="middle">${esc(t('xaxis'))}</text></svg>`;$(target).innerHTML=svg;
}

function resultBars(){
 if(!results.length){$('bars').innerHTML='<div class="empty">'+esc(t('waiting'))+'</div>';return;}
 const width=900,left=110,right=65,top=30,rowHeight=48,height=top+results.length*rowHeight+35,max=Math.max(1,...results.flatMap(r=>[r.mean,r.reference_selfplay_mean]).filter(finite));
 const scale=(width-left-right)/max;
 let svg=`<svg class="bars" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(t('evaluationTitle'))}">`;
 for(let tick=0;tick<=4;tick++){const v=max*tick/4,x=left+v*scale;svg+=`<line x1="${x}" y1="20" x2="${x}" y2="${height-30}" stroke="#eee7f4"/><text x="${x}" y="${height-8}" text-anchor="middle">${num(v)}</text>`;}
 results.forEach((r,i)=>{const y=top+i*rowHeight;svg+=`<text x="${left-12}" y="${y+18}" text-anchor="end">${esc(t('member'))} ${num(r.member,0)}</text>`;for(const [key,dy,color] of [['mean',0,'#60378c'],['reference_selfplay_mean',19,'#c4b1d7']]){if(finite(r[key]))svg+=`<rect x="${left}" y="${y+dy}" width="${Math.max(0,r[key]*scale)}" height="15" rx="2" fill="${color}"/><text x="${left+r[key]*scale+6}" y="${y+dy+12}">${num(r[key])}</text>`;}});
 $('bars').innerHTML=svg+'</svg>';
}
function resultTable(){
 if(!results.length){$('results-table').innerHTML='<div class="empty">'+esc(t('waiting'))+'</div>';return;}
 const headings=['member','mean','se','minimum','positive','referenceShort','random','stay'];let html='<table><thead><tr>'+headings.map(k=>'<th>'+esc(t(k))+'</th>').join('')+'</tr></thead><tbody>';
 for(const r of results){const values=r.returns||[],positive=finite(r.positive_episode_fraction)?num(r.positive_episode_fraction*100)+'%':'—';const cells=[num(r.member,0),num(r.mean),num(r.standard_error,2),values.length?num(Math.min(...values)):'—',positive,num(r.reference_selfplay_mean),num(r.ego_random_mean),num(r.ego_stay_mean)];html+='<tr data-member="'+r.member+'">'+cells.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>';}
 $('results-table').innerHTML=html+'</tbody></table>';
}
const objectKey={0:'unseen',1:'empty',2:'wall',3:'onion',4:'onionSource',5:'plate',6:'plateSource',7:'goal',8:'pot',9:'soup',10:'floor'};
const directions=[[0,-1],[0,1],[1,0],[-1,0]],actionKeys=['up','down','right','left','stayAction','interact'];
function circle(ctx,x,y,r,fill,stroke){ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke();}}
function item(ctx,id,x,y,size){if(id===3){circle(ctx,x,y,size*.23,'#e8b54d','#a97a20');ctx.strokeStyle='#5b904b';ctx.beginPath();ctx.moveTo(x,y-size*.2);ctx.lineTo(x+size*.07,y-size*.37);ctx.stroke();}else if(id===5||id===9){circle(ctx,x,y,size*.26,'#fdfcff','#aaa0b9');if(id===9)circle(ctx,x,y,size*.18,'#e5a83e');}}
function drawFrame(){
 if(!frames.length)return;const frame=frames[frameIndex],grid=frame.grid;if(!Array.isArray(grid)||!grid.length)return;
 const canvas=$('board'),ctx=canvas.getContext('2d'),rows=grid.length,cols=grid[0].length,size=100;
 canvas.width=cols*size;canvas.height=rows*size;canvas.setAttribute('aria-label',`${t('recorded')} ${t('step')} ${frame.step??frameIndex}`);
 ctx.textAlign='center';ctx.textBaseline='middle';
 for(let yy=0;yy<rows;yy++)for(let xx=0;xx<cols;xx++){
   const id=grid[yy][xx],x=xx*size,y=yy*size,cx=x+size/2,cy=y+size/2;
   ctx.fillStyle=[0].includes(id)?'#d9d0e2':[1,10].includes(id)?'#f6f1e9':'#b9a9cb';ctx.fillRect(x+2,y+2,size-4,size-4);
   if(id===2){ctx.fillStyle='#cbbbdc';ctx.fillRect(x+9,y+9,size-18,size-18);}
   if(id===3||id===5||id===9)item(ctx,id,cx,cy,size);
   if(id===4||id===6){item(ctx,id===4?3:5,cx,cy-8,size);ctx.font='13px system-ui';ctx.fillStyle='#352447';ctx.fillText(t(objectKey[id]),cx,y+81);}
   if(id===7){ctx.fillStyle='#cce4dc';ctx.fillRect(x+10,y+16,80,60);ctx.font='14px system-ui';ctx.fillStyle='#245349';ctx.fillText(t('goal'),cx,cy);}
   if(id===8){circle(ctx,cx,cy-5,30,'#4b4656','#2e2939');const status=frame.pot_status?.[yy]?.[xx];if(finite(status)&&status<=20)circle(ctx,cx,cy-5,23,status===0?'#e7b64c':'#bf9045');else if(finite(status)&&status<23){for(let q=0;q<23-status;q++)circle(ctx,cx-9+q*15,cy-5,7,'#e9bb59');}ctx.font='13px system-ui';ctx.fillStyle='#30213f';const text=finite(status)?status===23?t('potEmpty'):status===0?t('potReady'):status>=20?`${23-status}/3`:`${status}`:t('pot');ctx.fillText(text,cx,y+83);}
 }
 (frame.agent_pos||[]).forEach((position,role)=>{const [xx,yy]=position,x=(xx+.5)*size,y=(yy+.5)*size,color=role===0?'#713fa3':'#237f82';circle(ctx,x,y,32,color,'white');ctx.fillStyle='white';ctx.font='bold 19px system-ui';ctx.fillText(`${role}`,x,y);const dir=directions[frame.agent_dir_idx?.[role]];if(dir){const [dx,dy]=dir,px=-dy,py=dx;ctx.beginPath();ctx.moveTo(x+dx*44,y+dy*44);ctx.lineTo(x+dx*30+px*8,y+dy*30+py*8);ctx.lineTo(x+dx*30-px*8,y+dy*30-py*8);ctx.closePath();ctx.fillStyle=color;ctx.fill();}item(ctx,frame.agent_inv?.[role],x+24,y+25,size*.55);});
 const actions=(frame.actions||[]).map(a=>t(actionKeys[a]??'actionUnknown')).join(' / '),inventory=(frame.agent_inv||[]).map(a=>t(objectKey[a]??'unseen')).join(' / ');
 const fields=[[t('step'),num(frame.step??frameIndex,0)],[t('cumReturn'),num(frame.cumulative_return)],[t('actions'),actions||'—'],[t('inventory'),inventory||'—'],[t('traceReturn'),num(trace.return)],[t('return'),num(frame.reward)]];
 $('frameinfo').innerHTML=fields.map(([label,value])=>`<div><span>${esc(label)}</span><b>${esc(value)}</b></div>`).join('');$('scrub').value=String(frameIndex);
}
function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent=t('play');}
function play(){stop();if(frameIndex>=frames.length-1)frameIndex=0;$('play').textContent=t('pause');timer=setInterval(()=>{if(frameIndex>=frames.length-1){stop();return;}frameIndex++;drawFrame();},1000/Number($('speed').value));}

function renderTrace(){
 $('trace-member').innerHTML=traceList.map((item,i)=>`<option value="${i}">${esc(t('member'))} ${num(item.member??item.pair?.[1],0)}</option>`).join('');$('trace-member').value=String(traceIndex);$('trace-member').disabled=!traceList.length;
 $('replay').hidden=!frames.length;$('replay-empty').hidden=!!frames.length;$('scrub').max=String(Math.max(0,frames.length-1));$('scrub').setAttribute('aria-label',t('step'));
 $('trace-label').textContent=`ego + ${t('member')} ${num(trace.member??trace.pair?.[1],0)}`;$('trace-seed').textContent=`${t('traceSeed')}: ${num(trace.seed,0)}`;drawFrame();if(timer!==null)$('play').textContent=t('pause');
}
function selectTrace(index){if(!Number.isInteger(index)||index<0||index>=traceList.length)return;stop();traceIndex=index;trace=traceList[index];frames=trace.frames||[];frameIndex=0;renderTrace();}
function render(){
 document.documentElement.lang=lang==='zh'?'zh-CN':'en';document.title=t('title')+' · Overcooked';document.querySelectorAll('[data-i18n]').forEach(e=>e.textContent=t(e.dataset.i18n));document.querySelectorAll('[data-language]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.language===lang)));
 if(DATA.purpose==='pipeline_check'){$('scope').textContent=t('pipeline');document.querySelector('h1').textContent=t('pipelineTitle');document.title=t('pipelineTitle');}
 $('steps').textContent=num(evaluation.environment_steps??records.at(-1)?.environment_steps,0);$('functional-members').textContent=Number.isInteger(evaluation.functional_member_count)?`${evaluation.functional_member_count} / ${results.length}`:'—';$('episodes').textContent=num(evaluation.episodes_per_member,0);$('seed').textContent=num(evaluation.training_seed??cfg.seed,0);
 chart('training-plot',[{key:'episode_mean_return',color:'#60378c'}],t('yaxis'));chart('shaping-plot',[{key:'shaping_weight',color:'#277e80'}],t('shaping'));chart('entropy-plot',[{key:'entropy',color:'#60378c'}],t('entropy'));chart('lr-plot',[{key:'learning_rate',color:'#8d60a8'}],t('lr'));
 $('evaluation-status').textContent=results.length?t('check'):t('waiting');resultBars();resultTable();renderTrace();
 const flag=x=>x===true?t('pass'):x===false?t('fail'):t('notrecorded');$('provenance').textContent=[DATA.run_name,DATA.exported_at,`${t('reload')}: ${flag(evaluation.checkpoint_reloaded)}`,`${t('frozen')}: ${flag(evaluation.frozen_population_verified)}`,...DATA.present_files,...DATA.warnings].join('\n');$('config').textContent=JSON.stringify(cfg,null,2);
}
document.querySelectorAll('[data-language]').forEach(b=>b.onclick=()=>{lang=b.dataset.language;render();});$('play').onclick=()=>timer===null?play():stop();$('restart').onclick=()=>{stop();frameIndex=0;drawFrame();};$('scrub').oninput=()=>{stop();frameIndex=Number($('scrub').value);drawFrame();};$('speed').onchange=()=>{if(timer!==null)play();};$('trace-member').onchange=()=>selectTrace(Number($('trace-member').value));render();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--pipeline-check", action="store_true")
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    if ROOT / "outputs" not in run.parents:
        raise ValueError("The report must remain in a project outputs/ run")
    payload = payload_for(run, args.pipeline_check)
    print(export_html(run, payload))
    if not args.html_only:
        print(export_figures(run, payload))


if __name__ == "__main__":
    main()
