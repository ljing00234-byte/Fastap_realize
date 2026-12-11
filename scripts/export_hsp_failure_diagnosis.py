"""Read saved Overcooked ego evidence; no simulation, training or model changes."""
from datetime import datetime
from html import escape
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.export_hsp_environment_comparison import OC, OC_POOL, read, sha, record_metrics
from scripts.export_hsp_ego_report import verified_ego_evaluation
from scripts.export_lbf_hsp_report import STYLE, text, table


def flatten(value):
    if isinstance(value,dict):
        for v in value.values():yield from flatten(v)
    elif isinstance(value,list):
        for v in value:yield from flatten(v)
    else:yield value


def collect():
    segments=[OC.parent/n for n in ('preflight_002','train_001','train_002')]
    paths=[p/'metrics.jsonl' for p in segments]
    protocol=read(OC/'protocol.json');cfg=protocol['configuration']
    verified,gate=verified_ego_evaluation(OC,cfg,OC_POOL)
    if verified is None:raise ValueError(gate)
    if not all(read(p/'protocol.json')==protocol for p in segments):raise ValueError('Segment protocols differ')
    rows=record_metrics(paths)
    nonfinite=sum(not math.isfinite(x) for r in rows for x in flatten(r['metrics']) if isinstance(x,(int,float)))
    if nonfinite:raise ValueError('Nonfinite metrics; diagnosis must include this failure')
    windows=[]
    for lo in range(0,12_000_000,500_000):
        group=[r for r in rows if lo<r['environment_steps']<=lo+500_000]
        count=sum(r['metrics']['completed_episodes'] for r in group)
        mean=lambda key:sum(r['metrics'][key] for r in group)/len(group)
        windows.append(dict(lo=lo,hi=lo+500_000,episodes=count,
            task_return=sum(r['metrics']['completed_episode_task_return_mean']*r['metrics']['completed_episodes'] for r in group)/count,
            success_rate=sum(sum(flatten(r['metrics']['partner_success_counts'])) for r in group)/count,
            shaping_factor=mean('shaping_factor'),entropy=mean('entropy'),
            approx_kl_mean=mean('approx_kl'),approx_kl_max=max(r['metrics']['approx_kl'] for r in group)))
    coverage=[sum(sum(p)>0 for p in r['metrics']['partner_episode_counts']) for r in rows]
    counts=list(flatten(rows[-1]['metrics']['cumulative_partner_episode_counts']))
    max_kl=max(rows,key=lambda r:r['metrics']['approx_kl'])
    schedule_error=max(abs(r['metrics']['shaping_factor']-(1-(r['environment_steps']-3200)/100_000_000)) for r in rows)
    evaluation=read(OC/'evaluation.json')
    placements=[p for e in evaluation['partners'] for p in e['placements'].values()]
    role_means={}
    for role in (0,1):
        records=[next(r for r in p['roles'] if r['logical_role']==role) for p in placements]
        role_means[str(role)]=dict(
            events={k:sum(r['event_counts_per_episode'][k] for r in records)/len(records)
                    for k in records[0]['event_counts_per_episode']},
            interact_fraction=sum(r['action_fraction']['interact'] for r in records)/len(records),
            movement_count=sum(r['movement_count_per_episode'] for r in records)/len(records),
            blocked_move_count=sum(r['blocked_move_count_per_episode'] for r in records)/len(records))
    action_groups={}
    for placement in (0,1):
        failures=[e['placements'][f'role0_player{placement}']['first_failed_episode'] for e in evaluation['partners']]
        action_groups[str(placement)]=dict(episode_indices=sorted({f['episode_index'] for f in failures}),
            distinct_ego_action_sequences=len({tuple(a[1] for a in f['trace']['actions']) for f in failures}),
            distinct_joint_position_traces=len({json.dumps(f['trace']['positions_before']) for f in failures}))
    sources=[*paths,*(p/'protocol.json' for p in segments),OC/'evaluation.json',OC/'status.json',
        ROOT/'configs/hsp_ego_counter_circuit_biased18.json',ROOT/'hsp_gpu/ego_runner.py',
        ROOT/'third_party/HSP/hsp/scripts/hsp/s2/random3.sh']
    return dict(format='overcooked-hsp-ego-diagnosis-v1',generated_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds'),
        training_complete=True,environment_steps=100_000_000,successful_episodes=verified['successful_episodes'],
        evaluation_episodes=verified['episodes'],continuous_updates=True,identical_segment_protocols=True,
        nonfinite_metrics=nonfinite,shaping_schedule_max_error=schedule_error,
        partner_placement_episode_count_min=min(counts),partner_placement_episode_count_max=max(counts),
        mean_partners_per_update=sum(coverage)/len(coverage),windows=windows,
        max_approx_kl=dict(value=max_kl['metrics']['approx_kl'],environment_steps=max_kl['environment_steps']),
        final_role_means=role_means,matched_rng_failure_traces=action_groups,
        local_rollout_batch=3200,released_rollout_batch=120000,epochs_per_transition=15,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},root_cause_established=False)


def build():
    data=collect();out=ROOT/'reports/hsp-overcooked-diagnosis';out.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/lbf/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.size':10,'svg.fonttype':'none','svg.hashsalt':'hsp-oc-diagnosis'}):
        fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
        xs=[w['hi']/1e6 for w in data['windows']]
        for ax,key,label in zip(axes,('task_return','shaping_factor','approx_kl_max'),
                ('Mean native task return','Reward shaping coefficient','Maximum saved approx_kl'),strict=True):
            ax.plot(xs,[w[key] for w in data['windows']],color='#70439f',marker='o',markersize=3)
            ax.axvline(9.6,color='#98784c',linestyle='--',label='Resume at 9.6M')
            ax.set_ylabel(label);ax.grid(alpha=.2)
        axes[0].set_title('Overcooked ego: first 12M joint steps (0.5M-step bins)')
        axes[0].legend();axes[-1].set_xlabel('Joint environment steps (millions)')
        p=out/'early-training.svg';fig.savefig(p,format='svg',metadata={'Date':None});plt.close(fig)
        p.write_text('\n'.join(line.rstrip() for line in p.read_text().splitlines())+'\n')
    para=lambda a,b:text(a,b,'p')
    sections=[('finding','发生了什么','What happened'),('behavior','失败体现在哪些行为','Behavioral failure'),
              ('causes','原因证据与优先假设','Evidence and priority hypotheses'),('next','流程不足与下一步验证','Process gaps and next checks')]
    body='<div class="shell"><div class="top">'+text('HSP · Overcooked 训练诊断','HSP · OVERCOOKED TRAINING DIAGNOSIS')+'<button id="language">English</button></div><header>'
    body+=text('Overcooked ego：训练退化的证据与原因边界','Overcooked ego: evidence of deterioration and limits of attribution','h1')
    body+=para('程序完成了 100M steps，但最终模型没有保持合作能力。以下区分已经观察到的问题、尚待验证的原因和流程改进；本次没有修改训练参数或启动重训。',
        'The process completed 100M steps, but the final policy did not retain cooperative performance. This report separates observations, unverified causes and process improvements. No training parameters were changed and no retraining was launched.')+'</header><div class="layout"><nav>'
    for i,(key,zh,en) in enumerate(sections,1):body+=f'<a href="#{key}">'+text(f'{i:02d} · {zh}',f'{i:02d} · {en}')+'</a>'
    body+='</nav><main><section id="finding">'+text(sections[0][1],sections[0][2],'h2')
    body+=para('99.31% 对应 18 个队友与各自共同训练的 adaptive partner；0.52% 对应后来新训练的一个 shared ego 与这些队友配合。它们不是同一个模型在两个时刻的成绩。真正的 ego learning curve 显示：早期曾形成部分合作，随后反复退化，最终 evaluation 仅 6/1152 个 episodes 出餐。',
        'The 99.31% result belongs to 18 candidates paired with their own co-trained adaptive partners. The 0.52% result belongs to a newly trained shared ego with those candidates. They are different models. The ego learning curve itself shows early cooperation followed by repeated deterioration; only 6/1152 final evaluation episodes deliver soup.')
    chosen=[w for w in data['windows'] if w['lo'] in (3_000_000,3_500_000,4_500_000,6_000_000,8_000_000,8_500_000,10_000_000)]
    body+=table([('训练区间','Training interval'),('Mean task return',)*2,('Training rollout 出餐率','Training rollout delivery rate')],
        [((f"{w['lo']/1e6:g}–{w['hi']/1e6:g}M",)*2,(f"{w['task_return']:.2f}",)*2,(f"{100*w['success_rate']:.2f}%",)*2) for w in chosen])
    body+='<figure><img src="early-training.svg" alt="Early task return, shaping schedule and approximate KL">'+text(
        '图｜早期每0.5M步的保存统计。第一次下降发生在4–6.5M，早于9.6M恢复；shaping系数当时仍接近0.96。approx_kl峰值只提示需检查policy更新稳定性，不能证明因果。表和曲线均为training rollout，不是重新评估的冻结模型表现。',
        'Figure | Saved 0.5M-step summaries. The first decline occurs at 4–6.5M, before the 9.6M resume, while shaping remains near 0.96. Approximate-KL peaks motivate stability checks but do not establish causation. These are training rollouts, not new frozen-model evaluations.','figcaption')+'</figure>'
    body+='</section><section id="behavior">'+text(sections[1][1],sections[1][2],'h2')
    ego=data['final_role_means']['1'];partner=data['final_role_means']['0']
    body+=table([('每个400-step episode','Per 400-step episode'),('最终 ego','Final ego'),('与ego配合的冻结队友','Frozen partner paired with ego')],
        [((label,)*2,(f"{ego['events'][event]:.4f}",)*2,(f"{partner['events'][event]:.4f}",)*2)
         for label,event in [('下锅 / PLACEMENT_IN_POT','PLACEMENT_IN_POT'),('装汤 / SOUP_PICKUP','SOUP_PICKUP'),('出餐 / delivery','delivery')]]+
        [(('INTERACT 动作比例','INTERACT action fraction'),(f"{100*ego['interact_fraction']:.2f}%",)*2,(f"{100*partner['interact_fraction']:.2f}%",)*2),
         (('实际移动次数','Position-changing moves'),(f"{ego['movement_count']:.2f}",)*2,(f"{partner['movement_count']:.2f}",)*2)])
    body+=para('ego 仍在移动和交互，但这些动作很少形成下锅、装汤和出餐的完整链条。全部6次出餐来自 frozen partner；这不排除 ego 的取洋葱或交接贡献，但说明 ego 没有可靠补足烹饪出餐行为。blocked movement 包含面向墙或台面移动而未发生位移，不能直接当作与队友碰撞。',
        'The ego still moves and interacts, but rarely completes the pot-filling, soup-pickup and delivery chain. All six deliveries come from frozen partners. This does not rule out ego contributions through onion pickup or handoffs, but reliable cooking and delivery behavior is absent. Blocked movement includes motion toward walls or counters and is not synonymous with teammate collision.')
    body+=para('一个新的诊断线索是：每个 physical placement 下，18个不同 partner 对应的已保存首失败 episode 中，ego 的400步动作序列完全相同，而 joint position traces 不同。评价使用匹配的随机流，因此这提示 actor 可能对 observation 变化不敏感；尚未检查 logits，不能认定它是严格的常量策略。',
        'A new diagnostic clue is that, within each physical placement, the saved first-failure episode has the same 400-step ego action sequence for all 18 partners, despite differing joint position traces. Evaluation uses matched random streams. This suggests possible weak observation sensitivity, but without examining logits it does not establish a constant policy.')
    body+='</section><section id="causes">'+text(sections[2][1],sections[2][2],'h2')
    body+=para('目前最值得优先检验的是 optimization stability，而不是直接把失败归因于队友数量或 HSP 思路。以下是线索与推断的区别。',
        'Optimization stability deserves priority testing; neither teammate count nor the HSP concept has been established as the cause. The following separates evidence from hypotheses.')
    body+=table([('检查项','Check'),('已经确认','Confirmed evidence'),('尚不能据此认定','Not established')],[
        (('PPO batch 与更新频率','PPO batch and update frequency'),('官方为300×400，本地为8×400；均为15 epochs。本地100M预算约有37.5倍optimizer更新，单次平均仅覆盖6.6064个partner。','Released configuration: 300×400; local: 8×400; both use 15 epochs. Local training has about 37.5 times as many optimizer updates at 100M steps and covers 6.6064 partners per update on average.'),
         ('较小batch与不同partner目标可能造成不稳定或行为遗忘，但需固定其余设置做对照。每条样本仍为15 epochs，不是重复利用37.5倍。','Small batches and heterogeneous partner objectives may cause unstable updates or forgetting, but controlled tests are needed. Each sample still receives 15 epochs, not 37.5 times more reuse.')),
        (('Actor 对 observation 的依赖','Actor observation dependence'),('匹配随机流下，跨partner首失败动作序列相同。','Matched-stream first-failure action sequences are identical across partners.'),('需要实际logits及encoder/GRU敏感性检查；尚不能判定dead features或输入接错。','Logit and encoder/GRU sensitivity checks are needed; dead features or incorrect inputs are not established.')),
        (('Reward shaping','Reward shaping'),('系数平滑线性衰减；两次退化时仍约0.96和0.90。','The coefficient decays smoothly; it remains near 0.96 and 0.90 around the two declines.'),('不支持“shaping突然关闭导致失败”；也没有证据证明一直刷shaping。奖励设计影响仍需对照。','No support for an abrupt shaping shutdown or persistent shaping exploitation. Reward-design effects still require controls.')),
        (('Resume 与数值','Resume and numerics'),('三段protocol一致、updates连续、checkpoint校验通过；保存metrics无NaN/Inf。第一次下降早于resume。','Segment protocols match, updates are continuous, checkpoint checks pass, and saved metrics have no NaN/Inf. The first decline predates resume.'),('不能把全程退化简单归因于恢复失败；这些检查也不证明优化一定稳定。','Resume failure alone does not explain the full trajectory; these checks also do not prove optimization stability.')),
        (('队友采样','Partner sampling'),(f"每个partner×placement累计6809–7094个episodes；均得到训练。",'Every partner×placement receives 6809–7094 training episodes.'),('累计均衡不等于每次update充分覆盖不同合作方式。','Balanced cumulative sampling does not imply adequate coverage within each update.'))])
    body+=para('静态检查尚未发现 reward ownership、role mapping、critic ID、GRU reset 或 ValueNorm 公式中的确定性错误；主要公式与开源实现相符。但本轮是GPU port、使用18个biased policies且未加入官方MEP部分，不能据此声称完整官方复现已通过。根因仍需受控验证。',
        'Static inspection has not found a confirmed error in reward ownership, role mapping, critic IDs, GRU resets or ValueNorm formulas; the main formulas match the released implementation. This remains a GPU port with 18 biased policies and no official MEP component, so full-release parity is not established. Root cause still requires controlled validation.')
    body+='</section><section id="next">'+text(sections[3][1],sections[3][2],'h2')
    body+=para('本次流程有一项明确不足：每250次update保存checkpoint，但没有在中途进行frozen evaluation，也没有按独立validation结果选择checkpoint，最终固定导出100M最后模型。它解释了为什么最终交付的是退化后的模型，但不解释退化本身。此前只确认预算完成与数值检查通过，不足以作为实验效果的验收。',
        'One process gap is confirmed: checkpoints are saved every 250 updates, but there is no intermediate frozen evaluation or selection using independent validation results; the 100M final state is always exported. This explains why the deteriorated final policy was delivered, not why deterioration occurred. Budget completion and numerical checks are insufficient acceptance criteria for experimental performance.')
    body+=table([('顺序','Order'),('建议验证','Proposed validation'),('要回答的问题','Question addressed')],[
        (('1',)*2,('在相同evaluation seeds下重评3–4M、5–6M、8–9M、9.6M、10–11M和100M附近checkpoints。','Re-evaluate checkpoints near 3–4M, 5–6M, 8–9M, 9.6M, 10–11M and 100M using identical evaluation seeds.'),('模型能力是否与training rollout显示的退化一致？若选择较好checkpoint，需另用新seeds最终检验。','Does frozen-model performance confirm the rollout decline? Any selected checkpoint needs final evaluation on separate seeds.')),
        (('2',)*2,('对早期和最终actor输入不同真实observations，比较logits、encoder features与GRU响应。','Compare early and final actor logits, encoder features and GRU responses across real observations.'),('是否出现policy对输入不敏感；退化发生在哪个模块？','Has the policy lost observation sensitivity, and where?')),
        (('3',)*2,('从同一个退化前checkpoint做单因素对照，优先测试effective batch与partner coverage；再检查learning rate或epochs。','From one pre-decline checkpoint, vary one factor at a time, prioritizing effective batch and partner coverage, then learning rate or epochs.'),('更新稳定性差异是否真正导致行为丢失？','Do update-stability differences actually cause the behavioral loss?'))])
    body+=para('本报告只分析既有记录，没有启动上述验证或重训。现阶段应将结论写为“当前共享ego发生训练退化、根因尚待定位”，不能将失败作为NEST必要性或HSP方法无效的证据。',
        'This report analyzes saved records only; it does not launch these tests or retraining. The supported conclusion is that this shared ego deteriorates during training and its root cause remains unresolved. The failure is not evidence that NEST is necessary or HSP is invalid.')
    body+='<details><summary>'+text('数据来源','Sources')+'</summary><ul>'
    for path in data['source_sha256']:
        body+=f'<li><a href="{escape(os.path.relpath(ROOT/path,out),quote=True)}">{escape(path)}</a></li>'
    body+='</ul><a href="diagnosis-data.json">Derived diagnosis data and SHA-256 manifest</a></details></section></main></div><footer>'+text(data['generated_at'],data['generated_at'])+'</footer></div>'
    script="document.getElementById('language').onclick=()=>{let r=document.documentElement,e=r.dataset.lang!=='en';r.dataset.lang=e?'en':'zh';r.lang=e?'en':'zh-CN';document.getElementById('language').textContent=e?'中文':'English';};"
    (out/'index.html').write_text('<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Overcooked ego · 训练诊断</title><style>'+STYLE+'</style></head><body>'+body+'<script>'+script+'</script></body></html>\n')
    (out/'diagnosis-data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(out/'index.html'),root_cause_established=False,mean_partner_coverage=data['mean_partners_per_update'])))


if __name__=='__main__':build()
