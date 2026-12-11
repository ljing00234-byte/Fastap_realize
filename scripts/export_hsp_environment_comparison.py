"""Compare saved Overcooked and LBF HSP evidence; never execute a policy.

Reports use environment-specific task criteria. Percentages are descriptive,
not a common task score or an estimate over independent training seeds.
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
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_hsp_ego_report import verified_ego_evaluation, object_sha256
from scripts.export_lbf_hsp_report import STYLE, text, table

OC = ROOT / 'outputs/hsp_ego_biased18_20261210/train_002'
LB = ROOT / 'outputs/lbf_hsp_ego_20261211'
OC_CHECK = ROOT / 'outputs/hsp_teammate_check_20261210'
LB_CROSS = ROOT / 'outputs/lbf_hsp_crossplay_20261211'
LB_POP = ROOT / 'outputs/lbf_hsp_population_20261210_v2'
OC_POOL = ROOT / 'outputs/hsp_population_20261209/selected/selected_pool.json'
DEFAULT_OUTPUT = ROOT / 'reports/hsp-environment-comparison/index.html'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pct(value):
    return f'{100*value:.2f}%'


def record_metrics(paths):
    rows = []
    for path in paths:
        with path.open() as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    if [r['update'] for r in rows] != list(range(1, 31251)):
        raise ValueError('Training history must contain every update exactly once')
    return rows


def curve(rows, bin_updates=500):
    points = []
    for start in range(0, len(rows), bin_updates):
        group = rows[start:start+bin_updates]
        count = sum(r['metrics']['completed_episodes'] for r in group)
        if not count:
            continue
        points.append(dict(steps=group[-1]['environment_steps'], episodes=count,
            task_return=sum(r['metrics']['completed_episode_task_return_mean']*r['metrics']['completed_episodes'] for r in group)/count,
            entropy=sum(r['metrics']['entropy'] for r in group)/len(group)))
    return points


def interval_summary(rows, lower, upper):
    group = [r for r in rows if lower < r['environment_steps'] <= upper]
    count = sum(r['metrics']['completed_episodes'] for r in group)
    return dict(from_steps=lower,to_steps=upper,updates=len(group),completed_episodes=count,
        task_return=sum(r['metrics']['completed_episode_task_return_mean']*r['metrics']['completed_episodes'] for r in group)/count,
        entropy=sum(r['metrics']['entropy'] for r in group)/len(group))


def evidence():
    oc_protocol, lb_protocol = read(OC/'protocol.json'), read(LB/'protocol.json')
    oc_cfg, lb_cfg = oc_protocol['configuration'], lb_protocol['configuration']
    verified, gate = verified_ego_evaluation(OC, oc_cfg, OC_POOL)
    if verified is None:
        raise ValueError(gate)
    oc_eval, lb_eval = read(OC/'evaluation.json'), read(LB/'evaluation.json')
    lb_status = read(LB/'status.json')
    if (lb_status.get('target_complete') is not True or lb_status.get('status') != 'complete'
            or lb_eval['training_environment_steps'] != 100_000_000
            or lb_eval['ego_export_sha256'] != sha(LB/'agents/ego.msgpack')
            or lb_eval.get('evaluation_uses_reloaded_exports') is not True
            or lb_eval.get('all_arrays_on_gpu') is not True):
        raise ValueError('Final LBF ego evaluation/export is incomplete or mismatched')
    for path, value in lb_protocol['input_sha256'].items():
        if sha(ROOT/path) != value:
            raise ValueError(f'Frozen LBF input changed: {path}')
    if read(str(LB/'agents/ego.msgpack')+'.json')['provenance'] != lb_protocol:
        raise ValueError('LBF ego export belongs to another protocol')
    oc_cross = read(OC_CHECK/'crossplay/crossplay.json')
    oc_summary = read(OC_CHECK/'crossplay_summary.json')
    oc_cp = read(OC_CHECK/'crossplay/protocol.json')
    if (oc_cross['protocol_sha256'] != object_sha256(oc_cp)
            or oc_summary['protocol_sha256'] != oc_cross['protocol_sha256']
            or oc_cross['row_seeds'] != oc_protocol['partner_seeds']
            or oc_cross['total_cells'] != 324 or not oc_cross['all_diagonals_match_original']):
        raise ValueError('Overcooked cross-play provenance mismatch')
    lb_cross, lb_cp = read(LB_CROSS/'crossplay.json'), read(LB_CROSS/'protocol.json')
    from scripts.evaluate_lbf_hsp_crossplay import collect_cells
    from lbf_gpu.crossplay import matrix_summary
    reconstructed = matrix_summary(collect_cells(LB_CROSS, lb_cp), lb_cp)
    if any(lb_cross.get(key) != value for key,value in reconstructed.items()):
        raise ValueError('LBF cross-play summary differs from saved cells')
    lb_manifest = read(LB_POP/'manifest.json')
    by_id = {e['candidate_id']:e for e in lb_manifest['candidates']}
    selected = {e['candidate_id'] for e in lb_protocol['partners']}
    if (len(lb_eval['candidates']) != 36 or {e['candidate_id'] for e in lb_eval['candidates']} != set(by_id)
            or selected != set(lb_cross['row_candidate_ids'])):
        raise ValueError('LBF training/evaluation population mismatch')
    lb_partners = []
    for entry in lb_eval['candidates']:
        count, successes = len(entry['episodes']), sum(e['completed'] for e in entry['episodes'])
        if (count != 128 or entry['summary']['successful_episodes'] != successes
                or entry['selected_for_training'] != (entry['candidate_id'] in selected)
                or not math.isclose(entry['summary']['success_rate'],successes/count)):
            raise ValueError('LBF ego summary disagrees with episode records')
        source = by_id[entry['candidate_id']]
        lb_partners.append(dict(candidate_id=entry['candidate_id'], selected=entry['selected_for_training'],
            side=source['preferred_side'], successful_episodes=successes, n_episodes=count,
            success_rate=successes/count, mean_team_return=entry['summary']['mean_team_return'],
            mean_food_collected=entry['summary']['mean_food_collected'],
            original_pair_success_rate=source['quality']['success_rate']))
    for group, flag in [('selected',True),('unselected',False)]:
        rows=[e for e in lb_partners if e['selected']==flag]
        summary=lb_eval['group_summaries'][group]
        if (summary['n_episodes'] != sum(e['n_episodes'] for e in rows)
                or summary['successful_episodes'] != sum(e['successful_episodes'] for e in rows)):
            raise ValueError('LBF group totals do not match individual partners')
    oc_partners = []
    for row in verified['rows']:
        placements=row['placements']; count=sum(p['episodes'] for p in placements.values())
        successes=sum(p['successes'] for p in placements.values())
        oc_partners.append(dict(seed=row['seed'],successful_episodes=successes,n_episodes=count,
            success_rate=successes/count,placements=placements,
            mean_team_return=sum(p['mean']*p['episodes'] for p in placements.values())/count))
    pool = read(OC_POOL)
    objective_counts=dict(task_weight_zero=[e['seed'] for e in pool['teammates'] if e['hidden_weights'][13]==0],
        negative_own_delivery=[e['seed'] for e in pool['teammates'] if e['hidden_weights'][11]<0])
    oc_metrics_paths=[OC.parent/name/'metrics.jsonl' for name in ['preflight_002','train_001','train_002']]
    oc_metrics, lb_metrics = record_metrics(oc_metrics_paths), record_metrics([LB/'metrics.jsonl'])
    intervals=[(0,10_000_000),(10_000_000,30_000_000),(30_000_000,60_000_000),
               (60_000_000,90_000_000),(90_000_000,100_000_000)]
    sources=[OC/'protocol.json',OC/'evaluation.json',OC/'status.json',OC/'config.json',
        OC_POOL,OC_CHECK/'crossplay/crossplay.json',OC_CHECK/'crossplay_summary.json',
        OC_CHECK/'crossplay/protocol.json',LB/'protocol.json',LB/'evaluation.json',LB/'status.json',
        LB/'validation.json',LB_CROSS/'crossplay.json',LB_CROSS/'protocol.json',
        LB_POP/'manifest.json',LB_POP/'selection.json',LB_POP/'protocol.json',
        ROOT/'configs/hsp_counter_circuit_first_teammate_fullbatch.json',
        *oc_metrics_paths,LB/'metrics.jsonl']
    return dict(format='hsp-environment-comparison-v1',generated_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds'),
        overcooked=dict(configuration=oc_cfg,ego_summary=dict(n_episodes=verified['episodes'],
            successful_episodes=verified['successful_episodes'],success_rate=verified['successful_episodes']/verified['episodes'],
            mean_team_return=verified['task_return_mean']),partners=oc_partners,
            crossplay={k:v for k,v in oc_summary.items() if isinstance(v,(int,float,bool))},
            success_matrix=oc_cross['matrices']['delivery_success_rate'],objective_counts=objective_counts,
            training_curve=curve(oc_metrics),training_intervals=[interval_summary(oc_metrics,*i) for i in intervals]),
        lbf=dict(configuration=lb_cfg,ego_groups=lb_eval['group_summaries'],partners=lb_partners,
            crossplay=lb_cross['summaries'],success_matrix=lb_cross['matrices']['success_rate'],
            crossplay_ids=lb_cross['row_candidate_ids'],training_curve=curve(lb_metrics),
            training_intervals=[interval_summary(lb_metrics,*i) for i in intervals]),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        limitations=['Different success criteria, task horizons, encoders, reward/utility designs and S1 batch sizes.',
            'One ego training seed in each environment; episodes and matrix cells share policies and random streams.',
            'Cross-play and ego use different policies, episode counts and evaluation seeds; not a paired intervention.',
            'Both pools contain biased policies only, without the MEP portion of the full HSP S2 release.'])


def figures(data, output_dir):
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/lbf/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    oc,lb=data['overcooked'],data['lbf']
    def save(fig,name,title):
        path=output_dir/name
        fig.savefig(path,format='svg',bbox_inches='tight',metadata={'Date':None,'Title':title})
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
        plt.close(fig)
    with plt.rc_context({'font.size':10,'svg.fonttype':'none','svg.hashsalt':'hsp-environment-comparison'}):
        fig,axes=plt.subplots(1,2,figsize=(16,7),layout='constrained')
        for ax,env,labels,title in [(axes[0],oc,[str(e['seed']) for e in oc['partners']],
                'Overcooked: at least one delivery\n32 episodes per cell'),
                (axes[1],lb,lb['crossplay_ids'],'LBF: all three foods collected\n128 episodes per cell')]:
            heat=ax.imshow(env['success_matrix'],vmin=0,vmax=1,cmap='Purples')
            ax.set_xticks(range(18),labels,rotation=90,fontsize=7);ax.set_yticks(range(18),labels,fontsize=7)
            ax.set_title(title);ax.set_xlabel('Co-trained adaptive partner of the column candidate')
            ax.set_ylabel('Biased candidate')
            fig.colorbar(heat,ax=ax,shrink=.7,label='Environment-specific criterion rate')
        save(fig,'crossplay-comparison.svg','HSP cross-play; criteria differ between environments')
        fig,axes=plt.subplots(1,2,figsize=(15,4.6),layout='constrained')
        for ax,env,title in [(axes[0],oc,'Overcooked: 20 task points per soup'),(axes[1],lb,'LBF: 0.5 task return for complete collection')]:
            ax.plot([p['steps']/1e6 for p in env['training_curve']],
                    [p['task_return'] for p in env['training_curve']],color='#70439f')
            ax.set_title(title);ax.set_xlabel('Joint environment steps (millions)')
            ax.set_ylabel('Native task return per completed training episode');ax.grid(alpha=.2)
        save(fig,'learning-curves.svg','Episode-weighted task returns in 500-update bins; separate reward scales')
        fig,axes=plt.subplots(1,2,figsize=(17,5.5),layout='constrained')
        for ax,rows,title in [(axes[0],oc['partners'],'Overcooked ego: at least one delivery (64 episodes/partner)'),
                              (axes[1],lb['partners'],'LBF ego: all food collected (128 episodes/partner)')]:
            labels=[str(r.get('seed',r.get('candidate_id'))) for r in rows]
            colors=['#70439f' if r.get('selected',True) else '#c4a9df' for r in rows]
            ax.bar(range(len(rows)),[100*r['success_rate'] for r in rows],color=colors)
            ax.set_xticks(range(len(rows)),labels,rotation=90,fontsize=7);ax.set_ylim(0,105)
            ax.set_ylabel('Environment-specific criterion rate (%)');ax.set_title(title)
            ax.grid(axis='y',alpha=.2)
        from matplotlib.patches import Patch
        axes[1].legend(handles=[Patch(color='#70439f',label='Selected: ego training partners'),
                               Patch(color='#c4a9df',label='Unselected: same utility family')],loc='lower left',fontsize=8)
        save(fig,'ego-by-partner.svg','Final recurrent ego evaluations by partner; criteria differ')


def build(output=DEFAULT_OUTPUT):
    output=Path(output).resolve();output.relative_to(ROOT);output.parent.mkdir(parents=True,exist_ok=True)
    data=evidence();figures(data,output.parent)
    oc,lb=data['overcooked'],data['lbf'];oe=oc['ego_summary'];le=lb['ego_groups'];cp=oc['crossplay'];lc=lb['crossplay']
    paragraph=lambda zh,en:text(zh,en,'p')
    headers=[('比较项目','Comparison'),('Overcooked · Counter Circuit',)*2,('LBF · 7×7 force_coop',)*2]
    rows=[(('成功定义','Criterion'),('至少出一份汤','At least one soup delivered'),('全部三份 food 采集完成','All three foods collected')),
          (('共同训练配对','Co-trained pairs'),(f"{pct(cp['diagonal_mean_success'])} · 572/576",)*2,(f"{pct(lc['diagonal']['success_rate'])} · 2294/2304",)*2),
          (('交换 partner：off-diagonal','Swapped partners: off-diagonal'),(f"{pct(cp['off_diagonal_mean_success'])} · 1620/9792",)*2,(f"{pct(lc['off_diagonal']['success_rate'])} · 8707/39168",)*2),
          (('100M ego × 训练队友','100M ego × training partners'),(f"{pct(oe['success_rate'])} · 6/1152",)*2,(f"{pct(le['selected']['success_rate'])} · 2264/2304",)*2),
          (('100M ego × 未入选队友','100M ego × unselected partners'),('未评估','Not evaluated'),(f"{pct(le['unselected']['success_rate'])} · 2091/2304",)*2),
          (('ego 平均 native task return','Mean ego native task return'),(f"{oe['mean_team_return']:.4f}（每份汤 +20）",f"{oe['mean_team_return']:.4f} (+20 per soup)"),
           (f"{le['selected']['mean_team_return']:.4f}（训练队友；全部采集为 0.5）",f"{le['selected']['mean_team_return']:.4f} (training partners; full collection = 0.5)"))]
    sections=[('findings','主要发现与比较口径','Main findings and criteria'),('protocol','训练设置与可比性','Protocol and comparability'),
              ('diagnosis','失败分布与 learning curves','Failures and learning curves'),('motivation','Motivation 支持范围与下一步','Motivation evidence and next validation')]
    body='<div class="shell"><div class="top">'+text('HSP · 双环境实验对比','HSP · CROSS-ENVIRONMENT COMPARISON')+'<button id="language">English</button></div>'
    body+='<header>'+text('HSP 在 Overcooked 与 LBF 上的表现','HSP performance in Overcooked and LBF','h1')
    body+=paragraph('比较已保存并通过来源核验的实验结果。本文不新增训练，也不将不同任务的成功率合成统一排名。',
        'This report compares saved, provenance-verified experiments. It performs no additional training and does not combine different task criteria into a common ranking.')+'</header><div class="layout"><nav>'
    for i,(anchor,zh,en) in enumerate(sections,1):body+=f'<a href="#{anchor}">'+text(f'{i:02d} · {zh}',f'{i:02d} · {en}')+'</a>'
    body+='</nav><main><section id="findings">'+text(sections[0][1],sections[0][2],'h2')
    body+=paragraph('主要结论：当前 LBF 设置中的 shared recurrent ego 已能适应大多数队友；当前 Overcooked 设置中的 ego 未能保持稳定合作。两种环境的既有 policies 在交换 partner 后均出现明显性能下降，但共享 ego 的训练结果不同。',
        'The shared recurrent ego accommodates most partners in the current LBF setting. The ego does not sustain reliable cooperation in the current Overcooked setting. Swapping existing partners substantially reduces performance in both settings, but the shared-ego outcomes differ.')
    body+=table(headers,rows)
    body+='<div class="note">'+paragraph('两列成功标准不等价：Overcooked 只要求 400 步内至少出一份汤；LBF 要求最多 100 步内采集全部三份 food。它们分别描述各自任务中的表现，不能把 98.26% 与 0.52% 直接解释为 HSP 在两个环境中的统一能力差值。两者均只使用 18 个 biased policies，缺少官方完整 HSP Stage 2 中的 MEP policies。',
        'The criteria differ: Overcooked requires at least one delivery within 400 steps, whereas LBF requires all three foods within at most 100 steps. The percentages describe their respective tasks and do not measure a common cross-environment ability gap. Both experiments use 18 biased policies and omit the MEP policies from the full released HSP Stage 2 population.')+'</div>'
    body+='<figure><img src="crossplay-comparison.svg" alt="Cross-play matrices with environment-specific success criteria">'+text(
        '图 1｜行是 selected biased candidates，列是各 candidate 共同训练的 adaptive partner。对角线为共同训练配对，非对角线为交换配对。两图使用不同任务成功标准；所有 cell 共用既定 policies 和 evaluation 随机规则，不能视为独立 training-seed 重复。',
        'Figure 1 | Rows are selected biased candidates; columns are their co-trained adaptive partners. Diagonals show co-trained pairs and off-diagonals swapped pairs. Criteria differ. Cells share policies and evaluation randomization rules and are not independent training-seed replications.','figcaption')+'</figure>'
    body+=paragraph('Cross-play 与 ego evaluation 使用不同的 policy、样本数和 evaluation seeds。因此可以比较已测得的合作表现，但不能将表中阶段差值当作对同一批 episodes 的严格干预效果；共同训练的 adaptive partners 也未被验证为 best responses。',
        'Cross-play and ego evaluations use different policies, sample sizes and evaluation seeds. Their measured behavior can be compared descriptively, but differences are not paired intervention effects on identical episodes. Co-trained adaptive partners have not been verified as best responses.')
    body+='</section><section id="protocol">'+text(sections[1][1],sections[1][2],'h2')
    protocol_rows=[(('实现范围','Implementation'),('JaxMARL GPU port；完整 transition/observation parity 未验证','JaxMARL GPU port; full transition/observation parity unverified'),('Jumanji LBF adaptation；官方 HSP 无 LBF pipeline','Jumanji LBF adaptation; no official HSP LBF pipeline')),
        (('Population 与 S1 steps','Population and S1 steps'),('36 → 18；每个 pair 10,000,000 steps','36 → 18; 10,000,000 steps per pair'),('36 → 18；每个 pair 10,009,600 steps','36 → 18; 10,009,600 steps per pair')),
        (('S1 hidden utility','S1 hidden utility'),('采样正、负、零 event weights；task weight 为 0 或 1','Sampled positive, negative and zero event weights; task weight 0 or 1'),('4 sides × 3 positive weights × 3 seeds；task weight 恒为 1','4 sides × 3 positive weights × 3 seeds; task weight always 1')),
        (('S1 PPO batch','S1 PPO batch'),('8 environments × 400 rollout',)*2,('32 environments × 400 rollout',)*2),
        (('Ego model','Ego model'),('CNN + GRU64；5×8×26 observation','CNN + GRU64; 5×8×26 observation'),('MLP [64,64] + GRU64；15维 observation','MLP [64,64] + GRU64; 15-dimensional observation')),
        (('Ego 共同设置','Shared ego settings'),('100M steps；8×400；15 epochs；1 minibatch；chunk10','100M steps; 8×400; 15 epochs; 1 minibatch; chunk10'),('相同；均为一个 ego training seed（1）','Same; one ego training seed (1) each')),
        (('Ego 采样','Ego sampling'),('18 frozen partners；episode 边界 uniform sampling','18 frozen partners; uniform sampling at episode boundaries'),('相同；无额外 self-play 或 prioritized sampling','Same; no added self-play or prioritized sampling')),
        (('Ego reward','Ego reward'),('native task reward + 衰减至零的 dense shaping','Native task reward plus dense shaping annealed to zero'),('仅 native task reward；dense reward 恒为零','Native task reward only; zero dense reward')),
        (('Episode 条件','Episode conditions'),('固定布局与初态；400步','Fixed layout and initial state; 400 steps'),('随机 boards/levels；最多100步；完成可提前结束','Random boards/levels; up to 100 steps; early completion')),
        (('Ego evaluation','Ego evaluation'),('18 selected × 2 placements × 32 episodes','18 selected × 2 placements × 32 episodes'),('36 candidates × 2 placements × 64 episodes','36 candidates × 2 placements × 64 episodes'))]
    body+=table(headers,protocol_rows)
    body+=paragraph('已核对实际 selected pool：Overcooked 有 11/18 个 biased policies 的 task weight 为 0，6/18 个对自身 delivery event 使用负权重；LBF 全部保留 task weight=1，并只奖励成功采集时的指定站位。这是需要控制的训练目标差异，不是已经查明的失败原因。',
        'In the actual selected Overcooked pool, 11/18 biased policies have zero task weight and 6/18 have a negative weight for their own delivery event. Every LBF candidate retains task weight 1 and receives only a positive bonus for successful collection from a preferred side. These objective differences are confounders to control, not established causes of failure.')
    body+=paragraph('负向 delivery weight 针对 biased role 自己的出餐事件，并不等于鼓励其阻止 partner 出餐；task weight=0 的 policy 仍可能获得 dense shaping 并承担专门分工，不能据此称其为无效或对抗队友。相同 ego 步数也不消除任务长度、编码器、探索难度和 S1 更新频率的差别。',
        'A negative delivery weight concerns the biased role’s own delivery, not preventing its partner from delivering. A zero-task-weight policy may still receive dense shaping and perform a specialized role; this does not establish invalid or adversarial behavior. Equal ego steps also do not remove differences in episode length, encoder, exploration or S1 update frequency.')
    body+='</section><section id="diagnosis">'+text(sections[2][1],sections[2][2],'h2')
    body+=text('Overcooked：合作表现先出现，随后明显下降','Overcooked: initial cooperation followed by deterioration','h3')
    body+=paragraph('最终 ego 的 6 次成功均来自 seed 1 队友，且只发生在 ego physical player 0（6/32）；其余 17 个队友均为 0/64。保存的训练记录也显示后期 task return 接近零，因此不能将异常仅归于最终 evaluation。',
        'All six final ego successes occur with teammate seed 1 and ego physical player 0 (6/32); the other 17 teammates each yield 0/64. Saved training records also show near-zero task return late in training, so the problem cannot be attributed solely to final evaluation.')
    intervals=[]
    for a,b in zip(oc['training_intervals'],lb['training_intervals'],strict=True):
        label=f"{a['from_steps']/1e6:g}–{a['to_steps']/1e6:g}M"
        intervals.append(((label,)*2,(f"{a['task_return']:.4f}",)*2,(f"{b['task_return']:.4f}",)*2))
    body+=table([('训练区间','Training interval'),('Overcooked native task return',)*2,('LBF native task return',)*2],intervals)
    body+='<figure><img src="learning-curves.svg" alt="Training curves on separate native reward scales">'+text(
        '图 2｜每 500 次 update 为一组，按完成 episodes 数加权的 native task return。Overcooked 串接 preflight_002、train_001、train_002；两环境均核验 update 1–31,250 连续且无重复。纵轴使用各环境原生单位，不是跨环境统一得分；训练 rollout 不等于 frozen evaluation，也不能据曲线单独认定 convergence。',
        'Figure 2 | Native task returns in 500-update bins, weighted by completed episodes. Overcooked joins preflight_002, train_001 and train_002. Both histories contain updates 1–31,250 without gaps or duplicates. Axes use native units rather than a common score. Training rollouts are not frozen evaluations or proof of convergence.','figcaption')+'</figure>'
    body+=text('LBF：训练内适应充分，未入选 South policies 仍有缺口','LBF: strong training-pool adaptation with gaps on unselected South policies','h3')
    selected_rows=[p for p in lb['partners'] if p['selected']]
    unselected_rows=[p for p in lb['partners'] if not p['selected']]
    south=[p for p in unselected_rows if p['side']=='south']
    sn=sum(p['n_episodes'] for p in south);ss=sum(p['successful_episodes'] for p in south)
    body+=paragraph(f"训练队友逐 partner 完整采集率为 {pct(min(p['success_rate'] for p in selected_rows))}–100%；未入选组为 {pct(min(p['success_rate'] for p in unselected_rows))}–{pct(max(p['success_rate'] for p in unselected_rows))}。未入选 South 五个 policies 合计 {ss}/{sn}（{pct(ss/sn)}），说明总体 90.76% 仍掩盖局部迁移缺口。",
        f"Per-partner full-collection rates range from {pct(min(p['success_rate'] for p in selected_rows))} to 100% in the training pool, and from {pct(min(p['success_rate'] for p in unselected_rows))} to {pct(max(p['success_rate'] for p in unselected_rows))} among unselected policies. The five unselected South policies yield {ss}/{sn} ({pct(ss/sn)}), revealing a transfer gap hidden by the overall 90.76% rate.")
    worst=sorted(unselected_rows,key=lambda p:p['success_rate'])[:4]
    body+=table([('未入选 partner','Unselected partner'),('ego 完整采集','Ego full collection'),('原 co-trained 完整采集率','Original co-trained full-collection rate')],
        [((p['candidate_id'],)*2,(f"{p['successful_episodes']}/{p['n_episodes']} · {pct(p['success_rate'])}",)*2,(pct(p['original_pair_success_rate']),)*2) for p in worst])
    body+=paragraph('这些 South policies 与各自原 partner 的配合仍较好；相同 South、weight=0.05 的 selected seed 12 与 ego 为 128/128。这说明同一 utility 标签不能保证迁移到另一 trained policy。原配对与 ego 使用不同 evaluation seed，此处是描述性参照，不是严格 paired effect。未入选 policies 来自同一候选池和 utility 家族，不构成全新策略测试。',
        'These South policies still cooperate well with their original partners. Selected seed 12, also South with weight 0.05, achieves 128/128 with ego. A shared utility label therefore does not guarantee transfer to another trained policy. Original-pair and ego evaluations use different seeds, so this is a descriptive reference rather than a paired effect. Unselected policies share the candidate pool and utility family and are not novel-strategy tests.')
    body+='<figure><img src="ego-by-partner.svg" alt="Final ego criterion rates for individual partners">'+text(
        '图 3｜最终 ego 的逐 partner 结果。LBF 深紫为训练使用的 selected18，浅紫为未入选18；Overcooked 只评估 selected18。两环境成功定义和每个 partner 的 episode 数不同。',
        'Figure 3 | Final ego performance by partner. Dark purple marks LBF selected18 training partners; light purple marks unselected18. Overcooked evaluates selected18 only. Criteria and episode counts differ.','figcaption')+'</figure>'
    body+='<div class="note">'+paragraph('结果解释与待验证假设：Overcooked 的训练目标组合、reward shaping 与探索过程、不同分工的兼容性、编码器或训练实现均可能影响结果；目前未通过对照实验确定根因。LBF 的 South 集中失败同样只是观察，不能直接归因于方向本身。源文件、checkpoint 和模型来源核验用于排除记录混淆，不等于证明实现与原论文完全等价。',
        'Interpretation and hypotheses: the Overcooked objective mixture, reward shaping and exploration, role compatibility, encoder or training implementation may contribute. No controlled experiment has established the cause. Concentrated South failures in LBF are also an observation, not proof that direction causes failure. Source/checkpoint provenance checks rule out record mix-ups, not all differences from the original paper.')+'</div>'
    body+='</section><section id="motivation">'+text(sections[3][1],sections[3][2],'h2')
    body+=table([('最初的研究动机','Original motivation'),('当前证据','Current evidence'),('仍缺少的验证','Missing validation')],[
        (('Motivation 1：decision / execution differences 应区别处理','Motivation 1: distinguish decision and execution differences'),
         ('部分现象支持：两环境均有配对不兼容；LBF 的 shared ego 可适应多数队友。低 cross-play 不必然表示需要不同的独立 policy。','Partial motivation: both show incompatible pairings, and one LBF ego accommodates most partners. Low cross-play does not necessarily require separate policies.'),
         ('尚未可靠划分两类差异。recurrent ego 可依据 observation/history 改变行为，一个共享 policy 不等于始终采用同一种应对策略；Overcooked 需先查明训练下降。','No reliable partition yet. A recurrent policy can change behavior with observation/history; one policy does not imply one unchanged response strategy. First diagnose Overcooked deterioration.')),
        (('Motivation 2：trajectory distance 不能决定上层边界','Motivation 2: trajectory distance cannot define the upper boundary'),
         ('尚未验证。同 side 仍失配只表明预设标签不充分，不等于 trajectory methods 已被否定。','Not tested. Same-side mismatch shows labels are insufficient, not that trajectory methods are invalid.'),
         ('以同一固定 partner 收集轨迹，再比较 trajectory distance 与响应迁移损失；现有 event vectors 在不同 co-trained partners 下收集。','Collect trajectories under a common fixed partner and compare distance with response-transfer loss. Current event vectors use different co-trained partners.')),
        (('Motivation 3：两层必须嵌套','Motivation 3: the two levels must be nested'),
         ('尚未验证。普通 HSP biased pool + shared ego 在当前 LBF 上已取得较好结果，需明确 NEST 额外改善的具体缺口。','Not tested. A conventional HSP biased pool plus shared ego already performs well on current LBF; specify the remaining gap NEST should improve.'),
         ('在相同预算下比较 trajectory-only、strategy-only、union、nested 四种库，加入留出测试与多个 ego training seeds。','Compare trajectory-only, strategy-only, union and nested pools at equal budgets, with held-out tests and multiple ego training seeds.'))])
    body+=paragraph('建议顺序：先对 Overcooked 的性能下降做针对性排查，保留所有失败队友；对 LBF 优先分析未入选 South 的失败轨迹和同 utility 的迁移差异。随后补多个 ego training seeds，再开展固定 partner 度量对照及四种队友库实验。本次只完成对比分析与报告，没有启动这些新增实验。',
        'Suggested order: first diagnose the Overcooked deterioration while retaining all failing partners; in LBF, inspect unselected South failure trajectories and transfer within the same utility. Add multiple ego training seeds before the fixed-partner metric comparison and four-pool experiment. This task produced analysis and a report only; it did not launch these additional experiments.')
    body+=paragraph('所有统计均为当前固定模型与样本下的描述性结果。两个环境各只有一个 ego training seed。相同 policies、棋盘和随机流被重复使用，不能把所有 episodes 或 cells 当作独立实验重复，也不报告未经验证的 statistical significance。',
        'All statistics describe the current fixed models and samples. Each environment has one ego training seed. Reused policies, boards and random streams prevent treating every episode or cell as an independent replication; no unverified statistical-significance claim is made.')
    body+='<details><summary>'+text('来源与可复验记录','Sources and reproducibility')+'</summary><ul>'
    for path in data['source_sha256']:
        href=os.path.relpath(ROOT/path,output.parent)
        body+=f'<li><a href="{escape(href,quote=True)}">{escape(path)}</a></li>'
    body+='</ul><a href="comparison-data.json">Comparison data and SHA-256 manifest</a></details></section></main></div>'
    body+='<footer>'+text(f"报告生成时间：{data['generated_at']}。",f"Generated: {data['generated_at']}.")+'</footer></div>'
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    script="document.getElementById('language').addEventListener('click',()=>{const r=document.documentElement;const en=r.dataset.lang!=='en';r.dataset.lang=en?'en':'zh';r.lang=en?'en':'zh-CN';document.getElementById('language').textContent=en?'中文':'English';document.title=en?'HSP: Overcooked and LBF':'HSP：Overcooked 与 LBF 对比';});"
    html='<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HSP：Overcooked 与 LBF 对比</title><style>'+STYLE+'</style></head><body>'+body+'<script id="report-data" type="application/json">'+encoded+'</script><script>'+script+'</script></body></html>\n'
    output.write_text(html)
    (output.parent/'comparison-data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return dict(output=str(output),sections=4,verified=True,overcooked_ego=oe['success_rate'],lbf_ego=le['selected']['success_rate'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    print(json.dumps(build(parser.parse_args().output),ensure_ascii=False))
