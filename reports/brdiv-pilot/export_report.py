"""Export measured BRDiv pilot artifacts to a portable bilingual HTML report.

This exporter uses only the standard library and never imports a training
framework. Missing artifacts stay missing; no example trajectories or scores
are inserted. The canvas replays recorded simulator states, not a new rollout.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_object(path):
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_training(path):
    if not path.exists():
        return [], []
    lines = path.read_text().splitlines()
    records, warnings = [], []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                warnings.append("The final incomplete training-log line was not included.")
                break
            raise
        if not isinstance(record, dict):
            raise ValueError(f"Training record {index + 1} is not an object")
        records.append(record)
    return records, warnings


def export_report(run_dir, output_dir=None, pipeline_check=False):
    run_dir = Path(run_dir).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else run_dir / "report"
    for path in (run_dir, output_dir):
        if ROOT / "outputs" not in path.parents:
            raise ValueError("BRDiv run and report must remain inside project outputs/")
    training, warnings = read_training(run_dir / "training.jsonl")
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_dir.name,
        "purpose": "pipeline_check" if pipeline_check else "population_evaluation",
        "config": read_object(run_dir / "config.json"),
        "training": training,
        "evaluation": read_object(run_dir / "evaluation.json"),
        "trace": read_object(run_dir / "episode_trace.json"),
        "traces": read_object(run_dir / "episode_traces.json"),
        "manifest": read_object(run_dir / "population_manifest.json"),
        "warnings": warnings,
        "present_files": [name for name in ("config.json", "training.jsonl", "evaluation.json", "episode_trace.json",
                                            "episode_traces.json", "population_manifest.json")
                          if (run_dir / name).exists()],
    }
    # HTML script parsing must not interpret strings contained in artifact JSON.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for source, replacement in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                                ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        encoded = encoded.replace(source, replacement)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "standalone.html"
    target.write_text(HTML.replace("__MEASURED_PAYLOAD__", encoded))
    return target


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BRDiv · Overcooked pilot</title><style>
:root{--ink:#292139;--muted:#72657e;--purple:#60378c;--deep:#3e245e;--line:#ddd4e8;--pale:#f4eff9;--paper:#faf8fc;--teal:#277e80}
*{box-sizing:border-box}body{margin:0;border-top:5px solid var(--purple);background:var(--paper);color:var(--ink);font:16px/1.7 "Noto Sans CJK SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif}main,header,footer{width:min(1120px,calc(100% - 40px));margin:auto}header{display:flex;align-items:center;justify-content:space-between;gap:20px;padding:24px 0;border-bottom:1px solid var(--line)}header b{letter-spacing:.08em;color:var(--deep)}h1,h2,h3,p{margin:0}h1,h2{font-family:"Noto Serif CJK SC","Songti SC",Georgia,serif}h1{font-size:clamp(30px,4vw,48px);font-weight:600;line-height:1.35;margin:14px 0}h2{font-size:25px;font-weight:600;margin-bottom:12px}h3{font-size:17px;margin-bottom:12px}.hero{padding:38px 0 24px;max-width:900px}.eyebrow{font-size:12px;letter-spacing:.12em;color:var(--purple);font-weight:700}.muted,small{color:var(--muted)}.notice{border-left:3px solid #9b7cb5;background:#efe7f6;padding:13px 17px;border-radius:3px;margin:18px 0;font-size:14px}.metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:24px 0 34px}.metric,.card{background:white;border:1px solid var(--line);border-radius:12px;padding:20px;min-width:0}.metric span{display:block;font-size:13px;color:var(--muted)}.metric strong{display:block;font-size:25px;color:var(--deep);margin-top:5px;overflow-wrap:anywhere}.section{border-top:1px solid var(--line);padding:30px 0}.section p{max-width:900px}.twocol{display:grid;grid-template-columns:1.15fr 1fr;gap:20px;margin-top:18px}.card+ .card{margin-top:18px}.twocol>.card+.card,.replaygrid>.card+.card{margin-top:0}.plot{width:100%;display:block;min-height:180px}.plot text{font:12px system-ui,sans-serif;fill:var(--muted)}.plot .axis{stroke:#d8d0e1;stroke-width:1}.legend{display:flex;gap:20px;flex-wrap:wrap;font-size:13px;color:var(--muted);margin:8px 0}.legend i{display:inline-block;width:22px;height:3px;vertical-align:middle;margin-right:7px}.empty{padding:30px 12px;text-align:center;color:var(--muted);background:var(--pale);border-radius:6px}.lang{display:flex;padding:3px;border:1px solid var(--line);border-radius:7px;background:#fff}button,select,input{font:inherit}button,select{border:1px solid var(--line);border-radius:6px;padding:6px 13px;color:var(--deep);background:white;cursor:pointer}.lang button{border:0;font-size:13px}.lang button[aria-pressed=true],button.primary{background:var(--purple);color:white}button:disabled{opacity:.45;cursor:default}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #b893da;outline-offset:3px}.matrixwrap{width:100%;max-width:100%;overflow-x:auto;overscroll-behavior-x:contain}.matrix.large button{min-width:54px;font-size:17px}.matrix.large th:first-child{min-width:78px}.trace-toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:16px 0;font-size:14px}.trace-toolbar select{max-width:100%}.manifest{min-width:520px}.model-files{font:12px/1.8 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.matrix{border-spacing:5px;width:100%;text-align:center;margin:8px 0}.matrix th{font-size:13px;font-weight:500;color:var(--muted)}.matrix button{width:100%;min-width:72px;min-height:65px;border:1px solid transparent;font-size:21px;font-variant-numeric:tabular-nums}.matrix button.diag{outline:2px solid #9b79b8;outline-offset:-3px}.matrix button.selected{box-shadow:0 0 0 3px #aab8db}.matrix button.missing{background:repeating-linear-gradient(135deg,#faf7fd,#faf7fd 6px,#eee8f5 6px,#eee8f5 8px)}.small{font-size:13px}.stats{display:flex;flex-wrap:wrap;gap:20px;margin:12px 0}.stats b{color:var(--deep)}.events{width:100%;border-collapse:collapse;font-size:13px}.events th,.events td{padding:7px 9px;border-bottom:1px solid #eee8f4;text-align:right}.events th:first-child,.events td:first-child{text-align:left}.events th{font-weight:500;color:var(--muted)}.events caption{text-align:left;font-weight:650;color:var(--deep);margin:10px 0}.replaygrid{display:grid;grid-template-columns:1.6fr 1fr;gap:22px;margin-top:20px}canvas{width:100%;height:auto;display:block;background:#eee7f4;border-radius:8px}.controls{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin-top:14px}.controls input{flex:1;min-width:100px;accent-color:var(--purple)}.controls label{font-size:13px}.frameinfo{display:grid;grid-template-columns:1fr 1fr;gap:9px;font-size:14px;margin-top:18px}.frameinfo div{padding:9px 11px;background:var(--pale);border-radius:6px}.frameinfo span{display:block;font-size:12px;color:var(--muted)}.tilelegend{display:flex;flex-wrap:wrap;gap:7px;margin-top:14px}.tilelegend span{background:var(--pale);border:1px solid var(--line);border-radius:4px;padding:3px 7px;font-size:12px}.trace-note{font-size:13px;overflow-wrap:anywhere;margin-top:12px}.provenance{font:12px/1.8 ui-monospace,SFMono-Regular,monospace;overflow-wrap:anywhere;white-space:pre-wrap}.sources{display:grid;grid-template-columns:1fr 1fr;gap:20px}details{margin:15px 0}summary{cursor:pointer;color:var(--purple);font-size:14px}footer{padding:25px 0 40px;color:var(--muted);font-size:12px}a{color:var(--purple)}[hidden]{display:none!important}
@media(max-width:760px){main,header,footer{width:calc(100% - 28px)}.twocol,.replaygrid,.sources{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}.metric:last-child:nth-child(odd){grid-column:1/-1}.metric,.card{padding:15px}.hero{padding-top:25px}.metric strong{font-size:21px}header{gap:10px}header b{font-size:14px}.lang button{padding:6px 9px}.section{padding:24px 0}.plot{min-height:160px}}@media print{body{background:#fff}.lang,.controls{display:none}main,header,footer{width:100%}.card{break-inside:avoid}.section{break-inside:avoid}.metrics{margin:16px 0}canvas{max-height:320px;object-fit:contain}}
</style></head><body>
<header><b>BRDiv / OVERCOOKED</b><div class="lang" aria-label="Language"><button data-language="zh" aria-pressed="true">中文</button><button data-language="en" aria-pressed="false">English</button></div></header>
<main><div class="hero"><div class="eyebrow" data-i18n="eyebrow"></div><h1 data-i18n="title"></h1><p class="muted" data-i18n="lead"></p><div class="notice" data-i18n="scope"></div></div>
<div class="metrics"><div class="metric"><span data-i18n="members"></span><strong id="members">—</strong></div><div class="metric"><span data-i18n="functionalMembers"></span><strong id="functional-members">—</strong></div><div class="metric"><span data-i18n="steps"></span><strong id="steps">—</strong></div><div class="metric"><span data-i18n="evalepisodes"></span><strong id="episodes">—</strong></div><div class="metric"><span data-i18n="seed"></span><strong id="seed">—</strong></div></div>
<section class="section"><h2 data-i18n="trainingtitle"></h2><p class="muted small" data-i18n="trainingnote"></p><div class="card" style="margin-top:18px"><div class="legend"><span><i style="background:#60378c"></i><span data-i18n="sp"></span></span><span><i style="background:#277e80"></i><span data-i18n="xp"></span></span></div><div id="training-plot"></div><details><summary data-i18n="auxiliary"></summary><p class="small muted" data-i18n="auxnote"></p><div id="shaping-plot"></div><div id="entropy-plot"></div></details></div></section>
<section class="section"><h2 data-i18n="evaluationtitle"></h2><p class="muted small" data-i18n="evaluationnote"></p><div class="notice" id="evaluation-status" hidden></div><div class="twocol"><div class="card"><h3 data-i18n="matrixheading"></h3><div class="matrixwrap" id="matrix"></div><p class="small muted" data-i18n="matrixnote"></p><div class="stats small"><span><span data-i18n="random"></span>: <b id="random">—</b></span><span><span data-i18n="stay"></span>: <b id="stay">—</b></span></div></div><div class="card"><h3 id="pair-heading"></h3><p id="pair-summary" class="small muted"></p><div id="pair-stay" class="stats small"></div><div id="events"></div></div></div><p id="evaluation-note" class="trace-note muted"></p><div id="manifest-section" class="card" style="margin-top:18px" hidden><h3 data-i18n="manifestTitle"></h3><p class="small muted" data-i18n="candidateNote"></p><div id="manifest-table" class="matrixwrap"></div><details><summary data-i18n="modelFiles"></summary><div id="model-files" class="model-files"></div></details></div></section>
<section class="section"><h2 data-i18n="replaytitle"></h2><p class="muted small" data-i18n="replaynote"></p><div class="trace-toolbar" id="trace-switcher" hidden><label for="trace-member" data-i18n="traceMember"></label><select id="trace-member"></select><span class="small muted" data-i18n="traceIndependent"></span></div><div id="replay-empty" class="empty" style="margin-top:18px" data-i18n="waitingtrace"></div><div class="replaygrid" id="replay" hidden><div class="card"><canvas id="board" width="960" height="600" role="img"></canvas><div class="controls"><button class="primary" id="play" data-i18n="play"></button><button id="restart" data-i18n="restart"></button><input id="scrub" type="range" min="0" value="0" step="1"><label><span data-i18n="speed"></span> <select id="speed"><option value="5">5 fps</option><option value="10" selected>10 fps</option><option value="20">20 fps</option><option value="40">40 fps</option></select></label></div><div class="tilelegend" id="tilelegend"></div></div><div class="card"><h3 id="trace-pair"></h3><p class="small muted" data-i18n="recorded"></p><div class="frameinfo" id="frameinfo"></div><p id="trace-selection" class="trace-note"></p><p id="trace-seed" class="trace-note muted"></p></div></div></section>
<section class="section"><h2 data-i18n="provenancetitle"></h2><div class="sources"><div class="card"><h3 data-i18n="sourcefiles"></h3><div class="provenance" id="provenance"></div></div><div class="card"><h3 data-i18n="configtitle"></h3><div class="provenance" id="config"></div></div></div></section>
</main><footer data-i18n="footer"></footer>
<script id="measured-data" type="application/json">__MEASURED_PAYLOAD__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('measured-data').textContent);
const TEXT={zh:{pipelineLabel:'仅限全流程检查',pipelineTitle:'BRDiv 全流程检查',pipelineLead:'检查完整队友集的训练、评估和导出链路，不评价充分训练后的性能。',pipelineNote:'这是短程管线检查，只用于核对采样、更新、保存、重载、评估和回放链路。零分记录不代表充分训练后的表现；本页不能作为训练成功、方法优劣或动机验证的证据。',eyebrow:'真实种群 · 单种子迁移验证',title:'BRDiv 队友集',lead:'在现有 Overcooked Counter Circuit 环境中，检查学习得到的队友能否完成合作任务。',scope:'本页展示单个训练种子的实测记录。生成的策略是候选伙伴，尚未被证明为最佳响应；这些结果不代表 NEST 自动生成，也不直接验证三个动机。',functionalMembers:'功能检查通过',manifestTitle:'队友集清单',candidateNote:'每个成员含两个角色的策略。功能检查通过仅说明达到当前出餐门槛，不等于最佳响应或泛化能力已验证。',modelFiles:'保存的角色策略',member:'成员',traceMember:'选择成员回放',traceIndependent:'回放选择与热图选择相互独立',functional:'通过功能检查',notFunctional:'未通过功能检查',reload:'独立重载一致',allFunctional:'全部成员通过',partialFunctional:'部分成员通过',noneFunctional:'尚无成员通过',role0Stays:'角色 0 等待',role1Stays:'角色 1 等待',members:'种群成员（每个角色）',steps:'已记录环境步数',evalepisodes:'每个配对的评估回合',seed:'训练随机种子',trainingtitle:'训练过程',trainingnote:'曲线显示日志中已完成回合的原始任务回报。自配对与交叉配对分开记录；无完整回合的数据点保留缺失，不补零、不平滑。',sp:'自配对（同编号）',xp:'交叉配对（不同编号）',auxiliary:'查看奖励塑形与探索记录',auxnote:'奖励塑形权重和策略熵使用各自的纵轴；它们不能单独证明伙伴已学会合作。',evaluationtitle:'冻结策略后的独立评估',evaluationnote:'颜色和数字均为原始任务回报，不含奖励塑形。行表示 agent_0 的成员编号，列表示 agent_1 的成员编号。',matrixheading:'配合回报矩阵',matrixnote:'紫色边框表示同编号配对。点击格子查看行为计数；缺失值用 — 表示，零分仍显示为 0。',random:'均匀随机基线',stay:'双方等待基线',replaytitle:'保存轨迹回放',replaynote:'回放来自一次实际环境运行，只播放保存的状态，不在浏览器中重新模拟。单局不能代表总体表现。',waitingtrace:'轨迹尚未生成',play:'播放',pause:'暂停',restart:'回到开头',speed:'速度',recorded:'角色编号仅用于识别两个玩家，不代表人为指定的任务分工。',provenancetitle:'数据与配置',sourcefiles:'输入记录',configtitle:'运行配置',footer:'离线报告 · 所有数据随文件嵌入 · 缺失数据不会由预期结果替代',waiting:'等待实测数据',notrecorded:'未记录',return:'回报',step:'时间步',actions:'动作',inventory:'手持物品',mean:'平均回报',positive:'正回报回合比例',pair:'配对',events:'每回合行为次数',agent:'玩家',shaping:'奖励塑形权重',entropy:'策略熵（nats）',xaxis:'环境步数（百万）',yaxis:'原始任务回报',traceReturn:'本局总回报',cumReturn:'累计回报',actionUnknown:'未记录',empty:'空手',wall:'台面',onion:'洋葱',onionSource:'洋葱来源',plate:'盘子',plateSource:'盘子来源',goal:'出餐口',pot:'锅',soup:'汤',floor:'地面',unseen:'未知',up:'上',down:'下',right:'右',left:'左',stayAction:'等待',interact:'交互',potEmpty:'空锅',potReady:'可出餐',selection:'选局规则',traceSeed:'回放随机种子',onion_source_pickups:'从来源取洋葱',counter_onion_pickups:'从台面取洋葱',onion_pot_placements:'洋葱入锅',counter_onion_drops:'洋葱放至台面',plate_pickups:'取盘',soup_pickups:'装汤',deliveries:'出餐'},
en:{pipelineLabel:'PIPELINE CHECK ONLY',pipelineTitle:'BRDiv pipeline check',pipelineLead:'Checking the training, evaluation, and export pipeline for a complete population, not performance after sufficient training.',pipelineNote:'This short run checks sampling, updates, saving, reloading, evaluation, and replay. Its zero-return records are not performance after sufficient training. This page is not evidence of training success, method quality, or motivation validity.',eyebrow:'LEARNED POPULATION · SINGLE-SEED TRANSFER CHECK',title:'The BRDiv teammate population',lead:'Checking whether learned teammates can complete cooperative tasks in the existing Overcooked Counter Circuit environment.',scope:'This page contains measurements from one training seed. Generated policies are candidate partners, not certified best responses. These results do not demonstrate NEST generation or validate the three motivations.',functionalMembers:'Passing the functionality check',manifestTitle:'Population inventory',candidateNote:'Each member contains one policy per player role. Passing the delivery threshold does not establish a best response or generalization.',modelFiles:'Saved role policies',member:'Member',traceMember:'Choose a member replay',traceIndependent:'Replay selection is independent of the heatmap',functional:'Passed functionality check',notFunctional:'Did not pass functionality check',reload:'Independent reload matched',allFunctional:'All members passed',partialFunctional:'Some members passed',noneFunctional:'No members passed yet',role0Stays:'Role 0 stays',role1Stays:'Role 1 stays',members:'Population members per role',steps:'Recorded environment steps',evalepisodes:'Evaluation episodes per pair',seed:'Training seed',trainingtitle:'Training progress',trainingnote:'Curves show raw task returns from completed episodes in the training log. Self-play and cross-play are separate. Missing points remain missing; there is no zero filling or smoothing.',sp:'Self-play (matching indices)',xp:'Cross-play (different indices)',auxiliary:'Inspect shaping and exploration',auxnote:'Shaping weights and policy entropy have separate vertical axes. Neither alone establishes successful cooperation.',evaluationtitle:'Independent evaluation of frozen policies',evaluationnote:'Colors and numbers show raw task returns without reward shaping. Rows identify the agent_0 population member; columns identify the agent_1 member.',matrixheading:'Cross-play return matrix',matrixnote:'Purple borders identify matching indices. Select a cell to inspect behavior counts. Missing values appear as —; measured zeros remain 0.',random:'Uniform-random baseline',stay:'Both-stay baseline',replaytitle:'Recorded episode replay',replaynote:'This replay uses saved states from a real environment rollout. It does not simulate a new episode in the browser. One episode is not a population-level result.',waitingtrace:'Episode trace not yet available',play:'Play',pause:'Pause',restart:'Restart',speed:'Speed',recorded:'Role indices identify the two players; they do not specify hand-designed task responsibilities.',provenancetitle:'Data and configuration',sourcefiles:'Input records',configtitle:'Run configuration',footer:'Offline report · Data embedded in this file · Expected outcomes never replace missing measurements',waiting:'Waiting for measured data',notrecorded:'Not recorded',return:'Return',step:'Step',actions:'Actions',inventory:'Inventory',mean:'Mean return',positive:'Fraction of positive-return episodes',pair:'Pair',events:'Events per episode',agent:'Player',shaping:'Reward-shaping weight',entropy:'Policy entropy (nats)',xaxis:'Environment steps (millions)',yaxis:'Raw task return',traceReturn:'Episode return',cumReturn:'Cumulative return',actionUnknown:'Not recorded',empty:'Empty',wall:'Counter',onion:'Onion',onionSource:'Onion source',plate:'Plate',plateSource:'Plate source',goal:'Delivery',pot:'Pot',soup:'Soup',floor:'Floor',unseen:'Unknown',up:'Up',down:'Down',right:'Right',left:'Left',stayAction:'Stay',interact:'Interact',potEmpty:'Empty pot',potReady:'Ready',selection:'Episode selection',traceSeed:'Replay seed',onion_source_pickups:'Onions from source',counter_onion_pickups:'Onions from counters',onion_pot_placements:'Onions placed in pots',counter_onion_drops:'Onions placed on counters',plate_pickups:'Plate pickups',soup_pickups:'Soup pickups',deliveries:'Deliveries'}};
let lang=new URLSearchParams(location.search).get('lang')==='en'?'en':'zh',selected=[0,0],frameIndex=0,timer=null;
const $=id=>document.getElementById(id), t=key=>TEXT[lang][key]||key;
const finite=x=>typeof x==='number'&&Number.isFinite(x);
const num=(x,d=1)=>finite(x)?x.toLocaleString(lang==='zh'?'zh-CN':'en-US',{maximumFractionDigits:d}):'—';
const str=x=>typeof x==='object'&&x!==null?(x[lang]??x.en??x.zh??JSON.stringify(x)):String(x??'');
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const cfg=DATA.config?.config||DATA.config||{},evaluation=DATA.evaluation||{},records=DATA.training||[];
const traceList=Array.isArray(DATA.traces?.traces)&&DATA.traces.traces.length?DATA.traces.traces:(DATA.trace?[DATA.trace]:[]);
let traceIndex=0,trace=traceList[0]||{},frames=trace.frames||[];
const K=evaluation.population_size??cfg.population_size??DATA.manifest?.population_size;
const recordedFunctionalCount=Number.isInteger(evaluation.functional_member_count)?evaluation.functional_member_count:(Array.isArray(evaluation.functional_members)?evaluation.functional_members.length:null);
const functionalCount=recordedFunctionalCount!==null&&recordedFunctionalCount>=0&&recordedFunctionalCount<=K?recordedFunctionalCount:null;
const knownNotes={
'One independently seeded episode for every self-pair, fixed before training; all members retained, no return-based episode selection.': '每个自配对均保存一个训练前固定的独立种子回合；保留全部成员，不按回报挑选轨迹。',
'Rows select role-0 actors; columns select role-1 actors. Both policies are learned. Low cross-play alone does not establish a motivation or a baseline defect. All ordered pairs are evaluated; no symmetry is assumed.': '行选择角色 0 的策略，列选择角色 1 的策略。双方均为学习得到的策略。低交叉配对回报本身不证明某个动机或基线缺陷；所有有序配对均被独立评估，不假设矩阵对称。',
'Pair (0,0) and independent seed fixed before training; not a best-return episode. Frames show post-action states.': '配对 (0,0) 与独立随机种子在训练前固定，未按最高回报挑选回合；每帧展示执行动作后的状态。'
};
const noteText=value=>{if(lang==='zh'&&typeof value==='string'){if(knownNotes[value])return knownNotes[value];const match=value.match(/^Self-pair \((\d+),(\d+)\) and independent seed fixed before training; not a best-return episode\. Frames show post-action states\.$/);if(match)return `自配对 (${match[1]},${match[2]}) 与独立随机种子在训练前固定，未按最高回报挑选回合；每帧展示执行动作后的状态。`;}return str(value);};
function chart(target,series,ylabel){
 const width=900,height=250,left=64,right=20,top=30,bottom=44,plotWidth=width-left-right,plotHeight=height-top-bottom;
 const valid=series.flatMap(s=>records.filter(r=>finite(r.environment_steps)&&finite(r[s.key])).map(r=>({x:r.environment_steps,y:r[s.key]})));
 if(!valid.length){$(target).innerHTML='<div class="empty">'+esc(t('waiting'))+'</div>';return;}
 const xmax=Math.max(...valid.map(p=>p.x),1),xmin=Math.min(0,...valid.map(p=>p.x)),ymin=Math.min(0,...valid.map(p=>p.y));let ymax=Math.max(...valid.map(p=>p.y));if(ymax<=ymin)ymax=ymin+1;
 const x=v=>left+(v-xmin)/(xmax-xmin)*plotWidth,y=v=>top+(ymax-v)/(ymax-ymin)*plotHeight;
 let svg=`<svg class="plot" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(ylabel)}"><text x="${left}" y="16">${esc(ylabel)}</text>`;
 for(let q=0;q<=4;q++){const yy=ymin+(ymax-ymin)*q/4,xx=xmin+(xmax-xmin)*q/4;svg+=`<line class="axis" x1="${left}" y1="${y(yy)}" x2="${width-right}" y2="${y(yy)}"/><text x="${left-8}" y="${y(yy)+4}" text-anchor="end">${num(yy)}</text><text x="${x(xx)}" y="${height-24}" text-anchor="middle">${num(xx/1e6,2)}</text>`;}
 for(const s of series){let path='',newSegment=true;for(const r of records){if(!finite(r.environment_steps)||!finite(r[s.key])){newSegment=true;continue;}path+=`${newSegment?'M':'L'}${x(r.environment_steps).toFixed(2)},${y(r[s.key]).toFixed(2)} `;newSegment=false;}svg+=`<path d="${path}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;const points=records.filter(r=>finite(r.environment_steps)&&finite(r[s.key]));if(points.length===1){const p=points[0];svg+=`<circle cx="${x(p.environment_steps)}" cy="${y(p[s.key])}" r="3" fill="${s.color}"/>`;}}
 svg+=`<text x="${left+plotWidth/2}" y="${height-4}" text-anchor="middle">${esc(t('xaxis'))}</text></svg>`;$(target).innerHTML=svg;
}
function matrix(){
 const values=evaluation.mean_returns;if(!Array.isArray(values)||!values.length){$('matrix').innerHTML='<div class="empty">'+esc(t('waiting'))+'</div>';return;}
 const n=values.length,max=Math.max(1,...values.flat().filter(finite));let html=`<table class="matrix${n>4?' large':''}"><thead><tr><th>agent_0 ↓<br>agent_1 →</th>`;
 for(let j=0;j<n;j++)html+=`<th>${j}</th>`;html+='</tr></thead><tbody>';
 for(let i=0;i<n;i++){html+=`<tr><th>${i}</th>`;for(let j=0;j<n;j++){const value=values[i]?.[j],ratio=finite(value)?Math.max(0,Math.min(1,value/max)):0;const classes=[i===j?'diag':'',selected[0]===i&&selected[1]===j?'selected':'',!finite(value)?'missing':''].join(' ');const bg=finite(value)?`hsl(274 33% ${96-ratio*62}%)`:'';html+=`<td><button data-pair="${i},${j}" class="${classes}" style="background-color:${bg};color:${ratio>.62?'white':'#3e245e'}" aria-label="${esc(t('pair'))} ${i}, ${j}: ${num(value)}">${num(value)}</button></td>`;}html+='</tr>';}
 $('matrix').innerHTML=html+'</tbody></table>';$('matrix').querySelectorAll('[data-pair]').forEach(button=>button.onclick=()=>{selected=button.dataset.pair.split(',').map(Number);matrix();pairDetails();});
}
function pairDetails(){
 const [i,j]=selected;$('pair-heading').textContent=`${t('pair')} (${i}, ${j})`;
 const rate=evaluation.positive_episode_fraction?.[i]?.[j];$('pair-summary').textContent=`${t('mean')}: ${num(evaluation.mean_returns?.[i]?.[j])} · ${t('positive')}: ${finite(rate)?num(rate*100)+'%':'—'}`;
 const controls=i===j?(evaluation.selfplay_stay_controls||[]).find(p=>p.member===i):null;
 const stay0=controls?.role_0_stays?.mean_return??(i===0&&j===0?evaluation.baseline?.member0_agent0_stays_mean_return:null),stay1=controls?.role_1_stays?.mean_return??(i===0&&j===0?evaluation.baseline?.member0_agent1_stays_mean_return:null);
 $('pair-stay').innerHTML=finite(stay0)||finite(stay1)?`<span>${esc(t('role0Stays'))}: <b>${num(stay0)}</b></span><span>${esc(t('role1Stays'))}: <b>${num(stay1)}</b></span>`:'';
 const entry=(evaluation.pair_behavior||[]).find(p=>p.pair?.[0]===i&&p.pair?.[1]===j),agents=entry?.agents;
 if(!agents){$('events').innerHTML='<div class="empty">'+esc(t('notrecorded'))+'</div>';return;}
 const events=['onion_source_pickups','counter_onion_pickups','onion_pot_placements','counter_onion_drops','plate_pickups','soup_pickups','deliveries'];
 let html=`<table class="events"><caption>${esc(t('events'))}</caption><thead><tr><th></th><th>agent_0</th><th>agent_1</th></tr></thead><tbody>`;
 for(const event of events){html+=`<tr><th>${esc(t(event))}</th>`;for(let role=0;role<2;role++){const a=agents[role]??agents[`agent_${role}`]??{};const value=(a.event_counts??a.mean_role_events??{})[event];html+=`<td>${num(value,2)}</td>`;}html+='</tr>';}$('events').innerHTML=html+'</tbody></table>';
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
function renderManifest(){
 const members=DATA.manifest?.members;$('manifest-section').hidden=!Array.isArray(members)||!members.length;if($('manifest-section').hidden)return;
 let html=`<table class="events manifest"><thead><tr><th>${esc(t('member'))}</th><th>${esc(t('mean'))}</th><th>${esc(t('positive'))}</th><th>${esc(t('functionalMembers'))}</th><th>${esc(t('reload'))}</th></tr></thead><tbody>`;
 for(const member of members){const roles=member.roles||[],reloaded=roles.length===2&&roles.every(role=>role.independent_reload_exact===true);html+=`<tr><th>${num(member.member,0)}</th><td>${num(member.selfplay_mean_return)}</td><td>${finite(member.selfplay_positive_episode_fraction)?num(member.selfplay_positive_episode_fraction*100)+'%':'—'}</td><td>${member.functional===true?'✓':member.functional===false?'×':'—'}</td><td>${reloaded?'✓':'—'}</td></tr>`;}
 $('manifest-table').innerHTML=html+'</tbody></table>';$('model-files').textContent=members.map(member=>`${t('member')} ${member.member}\n`+(member.roles||[]).map(role=>`  ${role.agent_name??('agent_'+role.role)}: ${role.path??'—'}`).join('\n')).join('\n\n');
}
function renderTrace(){
 $('trace-switcher').hidden=traceList.length<2;
 $('trace-member').innerHTML=traceList.map((item,index)=>`<option value="${index}">${esc(t('pair'))} (${esc((item.pair||[]).join(', '))})</option>`).join('');$('trace-member').value=String(traceIndex);
 $('replay').hidden=!frames.length;$('replay-empty').hidden=!!frames.length;$('scrub').max=String(Math.max(0,frames.length-1));$('scrub').setAttribute('aria-label',t('step'));
 $('trace-pair').textContent=`${t('pair')} (${(trace.pair||[]).join(', ')})`;$('trace-selection').textContent=`${t('selection')}: ${noteText(trace.selection_note??DATA.traces?.selection_note)||t('notrecorded')}`;$('trace-seed').textContent=`${t('traceSeed')}: ${num(trace.seed??trace.eval_seed,0)}`;
 $('tilelegend').innerHTML=['onionSource','plateSource','pot','goal','onion','plate','soup'].map(k=>`<span>${esc(t(k))}</span>`).join('');drawFrame();if(timer!==null)$('play').textContent=t('pause');
}
function selectTrace(index){
 if(!Number.isInteger(index)||index<0||index>=traceList.length)return;
 stop();traceIndex=index;trace=traceList[index];frames=trace.frames||[];frameIndex=0;renderTrace();
}
function render(){
 document.documentElement.lang=lang==='zh'?'zh-CN':'en';document.title=t('title')+' · Overcooked';document.querySelectorAll('[data-i18n]').forEach(e=>e.textContent=t(e.dataset.i18n));document.querySelectorAll('[data-language]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.language===lang)));
 if(DATA.purpose==='pipeline_check'){document.title=t('pipelineTitle')+' · Overcooked';document.querySelector('.eyebrow').textContent=t('pipelineLabel');document.querySelector('h1').textContent=t('pipelineTitle');document.querySelector('.hero>.muted').textContent=t('pipelineLead');document.querySelector('.hero .notice').textContent=t('pipelineNote');}
 $('members').textContent=num(K,0);$('functional-members').textContent=functionalCount!==null?`${functionalCount} / ${num(K,0)}`:'—';const latest=records.filter(r=>finite(r.environment_steps)).at(-1);$('steps').textContent=num(latest?.environment_steps,0);$('episodes').textContent=num(evaluation.episodes_per_pair,0);$('seed').textContent=num(cfg.seed??DATA.config?.identity?.seed??DATA.config?.seed,0);
 chart('training-plot',[{key:'sp_episode_return',color:'#60378c'},{key:'xp_episode_return',color:'#277e80'}],t('yaxis'));
 chart('shaping-plot',[{key:'shaping_weight',color:'#9463b5'}],t('shaping'));chart('entropy-plot',[{key:'entropy',color:'#277e80'}],t('entropy'));
 $('random').textContent=num(evaluation.baseline?.random_mean_return);$('stay').textContent=num(evaluation.baseline?.stay_mean_return);matrix();pairDetails();$('evaluation-note').textContent=noteText(evaluation.note);
 const populationStatus=evaluation.population_status??(functionalCount===null?null:functionalCount===K?'all_members_functional':functionalCount>0?'partially_functional':'no_functional_members');
 const statusKeys={all_members_functional:'allFunctional',partially_functional:'partialFunctional',no_functional_members:'noneFunctional'};
 const legacyStatus=evaluation.status==='functional_cooperation_observed'||evaluation.status==='no_reliable_delivery_yet';
 $('evaluation-status').hidden=!(statusKeys[populationStatus]||legacyStatus);
 if(!$('evaluation-status').hidden){$('evaluation-status').textContent=functionalCount!==null?`${t('functionalMembers')}: ${functionalCount} / ${num(K,0)} · ${t(statusKeys[populationStatus]||'notrecorded')}`:(lang==='zh'?'已完成当前配对的功能评估。':'The current pairs have been evaluated for functionality.');if(evaluation.functional_check?.startsWith('Self-pair mean >=20'))$('evaluation-status').textContent+=lang==='zh'?' 门槛为平均原始回报 ≥20，且至少 80% 评估回合有出餐。这不代表收敛或最佳响应。':' The threshold is a mean raw return of at least 20 and a delivery in at least 80% of evaluation episodes. This does not establish convergence or a best response.';}
 renderManifest();renderTrace();
 $('provenance').textContent=[DATA.run_name,DATA.exported_at,...(DATA.present_files||[]),...(DATA.warnings||[])].join('\n');$('config').textContent=JSON.stringify(cfg,null,2);
}
document.querySelectorAll('[data-language]').forEach(button=>button.onclick=()=>{lang=button.dataset.language;render();});$('play').onclick=()=>timer===null?play():stop();$('restart').onclick=()=>{stop();frameIndex=0;drawFrame();};$('scrub').oninput=()=>{stop();frameIndex=Number($('scrub').value);drawFrame();};$('speed').onchange=()=>{if(timer!==null)play();};$('trace-member').onchange=()=>selectTrace(Number($('trace-member').value));render();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pipeline-check", action="store_true",
                        help="Label a short functionality/serialization check; not a learned result")
    args = parser.parse_args(argv)
    print(export_report(args.run_dir, args.output_dir, args.pipeline_check))


if __name__ == "__main__":
    main()
