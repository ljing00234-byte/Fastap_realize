"""Build a bilingual snapshot of audited experiment findings without GPU work."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from html import escape
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def bi(zh, en):
    return f'<span class="zh">{escape(str(zh))}</span><span class="en" lang="en">{escape(str(en))}</span>'


def listing(items):
    if items is None:
        return ''
    if isinstance(items, dict):
        items = [f'{key}: {value}' for key, value in items.items()]
    if not isinstance(items, list):
        items = [items]
    return '<ul>' + ''.join(f'<li>{escape(str(value))}</li>' for value in items) + '</ul>'


def dual_listing(zh, en):
    return '<div class="zh">' + listing(zh) + '</div><div class="en" lang="en">' + listing(en) + '</div>'


def status_labels(value):
    text=str(value)
    if text=='prepared_not_started' or '等待' in text:
        return '等待开始', 'WAITING'
    if '终止' in text or '停止' in text:
        return '已停止', 'STOPPED'
    if any(word in text for word in ('正在', '进行中', 'running')):
        return '正在进行', 'IN PROGRESS'
    if text=='completed_with_failure' or '功能未通过' in text:
        return '已完成 · 功能未通过', 'Completed · task failure'
    if text=='completed_diagnostic':
        return '已完成诊断预算', 'Diagnostic budget completed'
    if text=='completed_diagnosis_cause_unresolved':
        return '已完成诊断 · 原因待查', 'Diagnosis completed · cause unresolved'
    if text=='completed_with_limits':
        return '已完成限定范围验证', 'Scoped verification completed'
    if text=='completed' or '已完成' in text or '已通过' in text:
        return '已完成', 'COMPLETED'
    return text, text


def add_fcp():
    base = 'outputs/overcooked_rebuild/'
    population = read(base + 'fcp_002/status.json')
    suite = read(base + 'ego_fcp_suite_001/status.json')
    cards = [dict(id='fcp-population', title='FCP Overcooked 队友集', status='已完成训练预算',
        method='FCP GPU adaptation', environment='Overcooked · Counter Circuit',
        observations=[f'12 个独立 self-play policies 均完成 10M steps，总计 {population["environment_steps"]:,} joint environment steps；形成 36 个 checkpoints。',
                      'Checkpoint roundtrip、GPU state 和 observation storage 检查通过。'],
        settings=['100 parallel environments；400-step rollout；15 PPO epochs；1 minibatch。',
                  '每个 policy 取 earliest / half-final-training-return / final；init 不是未经训练的随机模型，mid 不是训练时间中点。'],
        limits=['36 个 checkpoints 不等于 36 种策略；尚未验证 convergence 或独立 held-out cooperation。'],
        motivation='提供 FCP baseline 队友池，尚不能证明 NEST 的嵌套结构有效。',
        evidence=[base+'fcp_002/status.json', base+'fcp_002/validation.json', base+'pools/fcp36.json'],
        en=dict(title='FCP Overcooked population',status='Training budget completed',
                observations=['12 self-play policies completed 10M joint steps each; 36 checkpoints were selected.',
                              'Checkpoint roundtrip, GPU state and observation-storage checks passed.'],
                settings=['100 environments; 400-step rollouts; 15 PPO epochs; one minibatch.',
                          'Earliest saved, half-final-training-return and final checkpoints; these are not 36 independent policies.'],
                limits=['Convergence, behavioral diversity and held-out cooperation are unverified.'],
                motivation='A FCP baseline pool, not a test of NEST nesting.'))]
    fcp_rows = []
    for seed in (1, 2, 3):
        run = base + f'ego_fcp_suite_001/seed_{seed}/'
        status = read(run + 'status.json')
        records = (ROOT / run / 'metrics.jsonl').read_text().splitlines()
        latest = json.loads(records[-1])
        complete = status.get('status') == 'complete' and status.get('target_complete') is True
        observations = [f'{latest["environment_steps"]:,} steps；{latest["update"]}/833 updates（{latest["update"]/833:.1%}）。']
        english = [f'{latest["environment_steps"]:,} steps; {latest["update"]}/833 updates ({latest["update"]/833:.1%}).']
        evidence = [run+'status.json', run+'metrics.jsonl']
        for filename, label in [('evaluation.json', 'Final'), ('evaluation_best.json', 'Validation-selected')]:
            if (ROOT / run / filename).exists():
                evaluation = read(run + filename)
                result = f'{label}: task return {evaluation["task_return_mean"]:.3f}；delivery success {evaluation["delivery_success_rate"]:.3%}；{evaluation["evaluated_episodes"]:,} episodes。'
                observations.append(result)
                english.append(result.replace('；', '; ').replace('。', '.'))
                fcp_rows.append([str(seed), label, f'{evaluation["task_return_mean"]:.3f}', f'{evaluation["delivery_success_rate"]:.3%}', str(evaluation['evaluated_episodes'])])
                evidence.append(run+filename)
        cards.append(dict(id=f'fcp-ego-{seed}', title=f'FCP Overcooked ego · seed {seed}',
            status='已完成训练与评测' if complete else '正在进行', method='FCP', environment='Overcooked',
            observations=observations, settings=['300 environments；400-step rollout；目标 833 updates / 99.96M steps。',
                '每个 checkpoint：36 个训练 partners × 2 个 physical seats × 100 episodes = 7,200 episodes。'],
            limits=['Success 表示双方在一个 400-step episode 内合计至少交付一份汤，不代表 ego 个人独立完成任务。',
                    '这是 training-partner evaluation；三个 ego seeds 共用同一个生成队友池。'],
            motivation='检验 ego 能否在固定训练队友池上学习合作；尚不验证 held-out generalization 或 NEST。', evidence=evidence,
            en=dict(title=f'FCP Overcooked ego · seed {seed}', status='Training and evaluation completed' if complete else 'IN PROGRESS',
                observations=english, settings=['300 environments; 400-step rollouts; 833 updates / 99.96M steps per seed.',
                    '36 training partners × 2 ego seats × 100 episodes = 7,200 episodes per evaluated checkpoint.'],
                limits=['Success means at least one soup delivered jointly in a 400-step episode, not an individual ego contribution.',
                        'Training-partner evaluation; all ego seeds share one generated population.'],
                motivation='Tests learning on a frozen training pool, not held-out generalization or NEST.')))
    pipeline = read('outputs/fcp_scene_pipeline_001/status.json')
    report_done = (ROOT/'reports/fcp-overcooked-ego/report_manifest.json').exists()
    cards.append(dict(id='fcp-figures-lbf', title='FCP 正式绘图与 LBF 后续实验', status='等待开始' if pipeline['status']=='waiting_for_overcooked' else pipeline['status'],
        method='FCP', environment='Overcooked → LBF',
        observations=['正式三-seed 绘图尚待 Overcooked 全部完成。' if not report_done else '正式报告 manifest 已生成，请以其完成标记为准。',
                      'LBF 适配与配置已准备，先执行 GPU profile 和接口检查，再训练 12×10M 队友集及三个约 100M ego seeds。'],
        settings=['保留 LBF 7×7、2 agents、3 food、force_coop、100-step episode；PPO rollout 为 400 steps。',
                  'PPO 核心复用；LBF observation 使用 float32，task reward 不添加 hidden utility 或 dense shaping。'],
        limits=['代码准备和 host-side 检查不等于实际 LBF GPU 检查通过或训练完成。'],
        motivation='后续建立第二环境的 FCP baseline；当前尚无 LBF FCP 性能结果。',
        evidence=['outputs/fcp_scene_pipeline_001/status.json','configs/fcp_scene_pipeline.json','docs/lbf-fcp-training.md'],
        en=dict(title='FCP figures and subsequent LBF experiments',status='WAITING' if pipeline['status']=='waiting_for_overcooked' else pipeline['status'],
            observations=['Final three-seed figures wait for the Overcooked suite to finish.',
                'LBF code/configuration are prepared; GPU profile and checks precede a12×10M population and three~100M ego seeds.'],
            settings=['7×7 LBF; two agents; three food items; forced cooperation;100-step episodes and400-step PPO rollouts.',
                'Existing PPO core; signed float32 observations and native task reward.'],
            limits=['Host preparation is not a passed GPU check or completed experiment.'],
            motivation='A future second-environment FCP baseline; no LBF FCP performance result yet.')))
    return cards, fcp_rows, suite, pipeline


def render_card(card):
    en = card.get('en', {})
    if not isinstance(en, dict):
        en = {}
    status, status_en = status_labels(card.get('status', '未知'))
    live = status=='正在进行'
    html = f'<article id="{escape(card["id"])}"><h3>' + bi(card['title'],en.get('title',card['title'])) + '</h3>'
    html += '<p><b class="badge '+ ('live' if live else '')+'">'+bi(status,status_en)+'</b> '
    html += escape(str(card.get('method',''))) + ' · ' + escape(str(card.get('environment',''))) + '</p>'
    for key, zh, english in [('observations','实测结果','Observed results'),('settings','设置','Settings'),('limits','解释边界','Limits'),('motivation','与 motivation 的关系','Relation to the motivation')]:
        if card.get(key):
            fallback='Full configuration is recorded in the linked source records.' if key=='settings' else card[key]
            html += '<h4>'+bi(zh,english)+'</h4>'+dual_listing(card[key],en.get(key,fallback))
    if card.get('next_steps'):
        html += '<h4>'+bi('后续验证','Next validation')+'</h4>'+dual_listing(card['next_steps'],en.get('next_steps',card['next_steps']))
    links = []
    for source in card.get('evidence',[]):
        source = source.get('path','') if isinstance(source,dict) else str(source)
        path = ROOT / source
        if source and path.exists():
            links.append(f'<li><a href="../../{escape(source,quote=True)}">{escape(source)}</a></li>')
    html += '<details><summary>'+bi('原始记录与复核依据','Source records')+'</summary><ul>'+''.join(links)+'</ul></details></article>'
    return html


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog-dir',type=Path,default=ROOT/'.tmp/experiment-summary-20261212')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/experiment-summary')
    args=parser.parse_args()
    output=args.output.resolve();output.relative_to(ROOT);output.mkdir(parents=True,exist_ok=True)
    groups=[]
    (output/'catalog').mkdir(exist_ok=True)
    for filename,title,en_title in [('early.json','早期受控实验与 BRDiv / TrajeDi','Early controlled experiments and BRDiv / TrajeDi'),
            ('overcooked_hsp.json','HSP · Overcooked','HSP · Overcooked'),('lbf_hsp.json','HSP · LBF','HSP · LBF')]:
        data=json.loads((args.catalog_dir/filename).read_text());groups.append((title,en_title,data['cards']))
        (output/'catalog'/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    cards, fcp_rows, suite, pipeline=add_fcp();groups.append(('FCP 与当前任务','FCP and current work',cards))
    timestamp=datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y-%m-%d %H:%M:%S')
    all_cards=[card for _,_,items in groups for card in items]
    body='<header><p>NEST · EXPERIMENT REVIEW</p><h1>'+bi('实验汇报与阶段总结','Experiment review and research status')+'</h1><p>'+bi('数据截至 '+timestamp+'（Asia/Singapore）。正在进行的实验以橙色标出。', 'Snapshot at '+timestamp+' (Asia/Singapore). Active experiments are marked in orange.')+'</p></header>'
    body+='<nav><a href="#conclusions">'+bi('主要结论','Main findings')+'</a><a href="#overview">'+bi('全部实验','Experiment index')+'</a><a href="#results">'+bi('重点结果','Key results')+'</a><a href="#motivation">'+bi('Motivation 对照','Motivation assessment')+'</a><a href="#records">'+bi('详细记录','Detailed evidence')+'</a></nav>'
    body+='<section id="conclusions"><h2>'+bi('目前可以报告什么','What can be reported now')+'</h2>'
    body+=dual_listing([
        '已建立 GPU 环境、队友生成、cross-play、ego training 与模型校验流程。完成预算、接口正确和学习效果是不同结论。',
        'HSP 在 Overcooked 与 LBF 均出现原配对成绩高、交换 partner 后下降的现象；这说明 partner compatibility 值得研究，但还没有区分 decision differences 与 execution differences。',
        '旧 Overcooked 8-environment ego 的末期表现退化；重建后的300-environment诊断明显改善，同时还包含数值执行修复，不能将改善唯一归因于 parallel environments。',
        'FCP Overcooked 队友集已完成；两个 ego seeds 已完成且与训练队友配合成功率高，第三个仍在训练。NEST 自动生成与两层嵌套优势尚未得到实验验证。'],[
        'GPU environments, population generation, cross-play, ego training and integrity checks are implemented. Budget completion, implementation correctness and learning performance are distinct.',
        'HSP shows strong co-trained pairing but weaker partner swaps in both environments. This motivates studying compatibility; decision and execution differences are not yet isolated.',
        'The historical8-environment Overcooked ego deteriorated. The300-environment reconstruction improved, but also changed numerical execution; environment count is not an isolated causal explanation.',
        'The FCP Overcooked population and two ego seeds are complete; seed3 is active. Strong training-partner performance does not validate automatic NEST generation or nesting.'])+'</section>'
    body+='<section id="overview"><h2>'+bi('实验完成情况','Experiment status')+'</h2><p>'+bi('覆盖本会话的 NEST 动机验证、BRDiv、TrajeDi、HSP 和 FCP 路线；同一运行的续训不重复算作新 seed。已停止和准备中的工作也保留，避免被误认为已经完成。','Covers this conversation’s NEST motivation, BRDiv, TrajeDi, HSP and FCP experiments. Resumed segments are not new seeds. Stopped and prepared work remain visible.')+'</p>'
    rows=[]
    for card in all_cards:
        en=card.get('en',{}) if isinstance(card.get('en'),dict) else {}
        status,status_en=status_labels(card.get('status','未知'));css='live' if status=='正在进行' else ''
        rows.append([f'<a href="#{escape(card["id"])}">'+bi(card['title'],en.get('title',card['title']))+'</a>',escape(str(card.get('environment',''))),'<b class="badge '+css+'">'+bi(status,status_en)+'</b>'])
    body+=table([bi('实验','Experiment'),bi('环境','Environment'),bi('状态','Status')],rows)+'</section>'
    body+='<section id="results"><h2>'+bi('关键结果对照','Key measured results')+'</h2>'
    rows=[['HSP · Overcooked','99.31% · 572/576','16.54% · 1,620/9,792','0.52% · 6/1,152'],
          ['HSP · LBF','99.57% · 2,294/2,304','22.23% · 8,707/39,168','98.26% · 2,264/2,304']]
    body+=table([bi('历史实验','Historical experiment'),bi('原配对（cross-play 对角线）','Original pairing (cross-play diagonal)'),bi('交换 partner（非对角线）','Partner swaps (off-diagonal)'),bi('旧设置 ego 与训练队友','Historical ego / training partners')],rows)
    body+='<p class="note">'+bi('两种环境的 success 定义不同：Overcooked 为400步内至少交付一份汤；LBF 为100步内采集全部food。以上是不同检查对象的描述，不能据此直接比较环境难度或方法排名。LBF task return满分0.5；Overcooked每份汤20。','Success differs: at least one soup within400 steps in Overcooked; all food within100 steps in LBF. These checks are not a method ranking or a direct comparison of task difficulty. Maximum LBF team return is0.5; each soup contributes20 in Overcooked.')+'</p>'
    body+='<h3>'+bi('重建后 Overcooked 诊断','Reconstructed Overcooked diagnostic')+'</h3><p>'+bi('沿用18个偏好队友，300 environments下完成19.92M steps；final task return为99.994，success为98.47%（3,545/3,600）。这是约20M诊断终点，不是完整100M HSP，也不是严格单变量实验。','With the same18 biased partners and300 environments, the19.92M-step diagnostic achieved final task return99.994 and98.47% success (3,545/3,600). This is a~20M diagnostic, not full100M HSP or a strict single-variable experiment.')+'</p>'
    body+='<h3>'+bi('FCP Overcooked 已完成 ego 的评测','Completed FCP Overcooked ego evaluations')+'</h3>'+table(['Ego seed','Checkpoint','Task return','Delivery success','Episodes'],fcp_rows)
    body+='<p class="note">'+bi('每项都是36个训练checkpoints、两个座位各100局的结果。Final 与 validation-selected 分开报告；缺少的seed不填入均值。LBF HSP ego与未入选、但同utility family的partners为90.76%（2,091/2,304），不能称为独立新策略泛化。','Each row uses36 training checkpoints and100 episodes per ego seat. Final and validation-selected models are separate; incomplete seeds do not enter a mean. LBF HSP achieved90.76% (2,091/2,304) on unselected partners from the same utility family, not independently novel strategies.')+'</p></section>'
    body+='<section id="motivation"><h2>'+bi('与最初 motivation 的对应关系','Relation to the original motivations')+'</h2>'
    rows=[
        [bi('1. Decision differences 与 execution differences 需要区别处理','1. Treat decision and execution differences separately'),bi('相关现象已有；受控区分尚未完成','Related observations; controlled distinction incomplete'),bi('Cross-play下降体现兼容性问题。还需能力校准、可互换应对分组及行为核对。','Cross-play losses show compatibility issues. Calibrated partners, response groups and behavior checks are still needed.')],
        [bi('2. Trajectory distance 不能可靠定义上层边界','2. Trajectory distance cannot reliably define the upper boundary'),bi('尚未获得正式验证','Not formally tested'),bi('需要固定伙伴下的trajectory distance与response loss对照，不能从低回报直接推断。','Requires trajectory-distance versus response-loss comparisons under a fixed partner; low returns are insufficient.')],
        [bi('3. 单层库和简单Union不足，嵌套覆盖更有效','3. Single-layer/Union pools are insufficient and nesting improves coverage'),bi('尚未验证','Not tested'),bi('尚缺公平的TrajeDi/BRDiv/Union/实际NEST条件、外部面板与重复seeds。','Requires fair TrajeDi/BRDiv/Union/actual NEST conditions, external panels and repeated seeds.')]]
    body+=table(['Motivation',bi('证据状态','Evidence status'),bi('依据及缺口','Evidence and missing tests')],rows)
    body+='<p>'+bi('后续总计划的漏洞1（策略重复）、2（组内做法不足）、3（专属约定依赖）和5（Union补不上）目前均不能作为已经证明的结论。官方BRDiv的基本任务失败首先属于复现/学习质量问题；历史自实现结果不能替代官方实现证据。','The later plan’s hypotheses1(strategy repetition),2(insufficient within-group execution variation),3(specialized-convention dependence) and5(Union gaps) are not established. Official-baseline BRDiv task failure first raises reproduction/learning-quality questions; historical custom results cannot replace released-implementation evidence.')+'</p></section>'
    body+='<section id="records"><h2>'+bi('分项实验记录','Experiment records')+'</h2>'
    for title,en_title,items in groups:
        body+='<h2 class="group">'+bi(title,en_title)+'</h2>'+''.join(render_card(card) for card in items)
    body+='</section><footer>'+bi('报告为实测记录的时间截面，不会自行将待执行任务改为已完成。原始模型和训练输出保留于项目outputs目录；本次汇报不修改正在运行的训练配置。','This is a measured snapshot, not a live status board. Models and training outputs remain in project outputs. Producing this report does not change running training configurations.')+'</footer>'
    css='''*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f1fa;color:#30233e;font:16px/1.8 system-ui,-apple-system,sans-serif}.shell{max-width:1220px;margin:auto;padding:28px}header{background:linear-gradient(125deg,#342144,#7345a1);color:white;padding:35px 40px;border-radius:18px}header p{margin:8px 0}h1{font-size:30px;margin:12px 0}h2{font-size:24px}h3{font-size:19px}h4{font-size:15px;margin-bottom:2px}nav{display:flex;gap:20px;flex-wrap:wrap;padding:20px 3px}a{color:#7042a0;overflow-wrap:anywhere}section{background:white;padding:25px 30px;margin:20px 0;border-radius:15px;border:1px solid #e4d8ee;scroll-margin-top:20px}article{border-top:1px solid #e5dcee;padding:10px 0 25px}ul{margin:6px 0;padding-left:25px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:12px;border-bottom:1px solid #e4d8ee;vertical-align:top}th{background:#f4eefb;white-space:nowrap}.badge{font-size:13px;display:inline-block;background:#eee5f8;color:#63378b;padding:3px 10px;border-radius:8px;white-space:nowrap}.live{background:#fff0d6;color:#8b5100}.note{border-left:4px solid #9670b8;background:#f8f3fc;padding:14px 18px}details{font-size:13px;margin-top:12px}summary{cursor:pointer;color:#7042a0}.group{padding-top:15px;color:#68408d}button{border:0;background:#fff;color:#63378b;border-radius:8px;padding:9px 15px;cursor:pointer;float:right;font:inherit}.en{display:none}body.english .zh{display:none}body.english .en{display:revert}footer{font-size:13px;color:#74647f;padding:20px}@media(max-width:700px){.shell{padding:12px}section,header{padding:20px}h1{font-size:24px}}'''
    html='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NEST 实验汇报 / Experiment review</title><style>'+css+'</style></head><body><div class="shell"><button id="lang">English</button>'+body+'</div><script>document.getElementById("lang").onclick=function(){let e=document.body.classList.toggle("english");document.documentElement.lang=e?"en":"zh-CN";this.textContent=e?"中文":"English";};</script></body></html>'
    (output/'index.html').write_text(html)
    sources={}
    for card in all_cards:
        for path in card.get('evidence',[]):
            path=path.get('path','') if isinstance(path,dict) else str(path)
            source=ROOT/path
            if source.is_file():sources[path]=hashlib.sha256(source.read_bytes()).hexdigest()
    snapshot=dict(generated_at=timestamp,timezone='Asia/Singapore',cards=all_cards,suite_status=suite,pipeline_status=pipeline,source_sha256=sources)
    (output/'summary-data.json').write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(report=str(output/'index.html'),experiment_entries=len(all_cards),evidence_files=len(sources),generated_at=timestamp),ensure_ascii=False))


if __name__=='__main__':main()
