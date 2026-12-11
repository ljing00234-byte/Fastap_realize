"""Render the Overcooked reconstruction protocol and linked evidence, without ML."""
from __future__ import annotations

from datetime import datetime
from html import escape
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_lbf_hsp_report import STYLE, table, text


def diagnostic_results():
    """Fill completed diagnostics only; never present a smoke/progress value."""
    rows, links = [], []
    for environments, directory in ((300, 'diagnostic_300_seed1_001'), (8, 'diagnostic_8_matched_seed1_001')):
        run = ROOT/'outputs/overcooked_rebuild'/directory
        status_path = run/'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        complete = (status.get('status') == 'complete' and status.get('action') == 'train'
                    and status.get('environment_steps') == 19_920_000)
        for label, filename in (('Final checkpoint', 'evaluation.json'),
                                ('Validation-selected checkpoint', 'evaluation_best.json')):
            cells = [('—', '—')] * 4
            if complete:
                evaluation = json.loads((run/filename).read_text())
                if len(evaluation['partner_seeds']) != 18 or evaluation['evaluated_episodes'] != 3600:
                    raise ValueError('Diagnostic result requires 18 partners × 2 seats × 100 episodes')
                seats = evaluation['by_ego_physical_player']
                values = [f"{evaluation['task_return_mean']:.2f}",
                          f"{100*seats['0']['delivery_success_rate']:.2f}%",
                          f"{100*seats['1']['delivery_success_rate']:.2f}%",
                          f"{evaluation['training_environment_steps']:,}"]
                cells = [(value, value) for value in values]
                links.append((f'{environments} environments · {label}', '../../'+str((run/filename).relative_to(ROOT))))
            rows.append(((f'{environments} environments · {label}',)*2, *cells))
    return rows, links


def build():
    out = ROOT / "reports/overcooked-rebuild"
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((ROOT / "configs/overcooked_rebuild/experiment.json").read_text())
    para = lambda zh, en: text(zh, en, "p")
    sections = [("protocol", "实验目标与受控验证", "Objective and controlled diagnostic"),
                ("population", "队友生成与正式比较", "Population generation and comparison"),
                ("integrity", "训练监控与实现检查", "Monitoring and implementation checks"),
                ("evaluation", "Evaluation 与结果填充", "Evaluation and result slots")]
    body = '<div class="shell"><div class="top">'+text('OVERCOOKED · 实验重建方案', 'OVERCOOKED · RECONSTRUCTION PROTOCOL')+'<button id="language">English</button></div><header>'
    body += text('对齐官方训练设置，验证 ego 退化原因', 'Align training settings and investigate ego deterioration', 'h1')
    body += para('本页定义实验协议、验收条件和结果位置。配置完成、模块测试通过与训练效果验证是不同阶段；尚未取得的结果保持为空。',
                 'This page defines the protocol, acceptance conditions and result slots. Configuration, module validation and experimental performance are distinct stages; unmeasured results remain empty.')
    body += '</header><div class="layout"><nav>'
    for i, (name, zh, en) in enumerate(sections, 1):
        body += f'<a href="#{name}">'+text(f'{i:02d} · {zh}', f'{i:02d} · {en}')+'</a>'
    body += '</nav><main><section id="protocol">'+text(*sections[0][1:], 'h2')
    body += para('主要问题是：原 ego 的退化是否与每次 PPO update 的样本量过小有关。首轮使用原有18个 biased policies、相同初始化 seed、相同 reward shaping schedule；PPO训练参数中仅将 parallel environments 从8改为300。每次update有120,000个 joint environment transitions。',
                 'The primary question is whether small PPO rollout batches contributed to deterioration. The preferred diagnostic retains the original 18 biased policies, initialization seed and shaping schedule. Among PPO learning settings, only parallel environments change from 8 to 300. Each update contains 120,000 joint transitions.')
    body += para('数值执行实现也经过修订，以解决固定状态下convolution gradients不能稳定复现的问题。因此，新300-environment结果与历史8-environment结果的直接比较不能严格称为单变量因果验证。另备有使用相同新实现的8-environment配置，训练预算同为19.92M steps，供后续受控比较。',
                 'Numerical execution is also revised to address non-repeatable convolution gradients at a fixed state. Comparing the new 300-environment result directly with the historical 8-environment result is therefore not a strict single-factor causal test. A matched 8-environment configuration uses the same revised implementation and 19.92M-step budget for a controlled comparison.')
    body += table([('设置', 'Setting'), ('首选配置', 'Preferred configuration'), ('显存不足时的备选', 'Memory fallback')], [
        (('Parallel environments',)*2, ('300',)*2, ('64',)*2),
        (('Episode length',)*2, ('400',)*2, ('400',)*2),
        (('PPO epochs / minibatches',)*2, ('15 / 1',)*2, ('5 / 1',)*2),
        (('Learning rate / entropy coefficient',)*2, ('5e-4 / 0.01',)*2, ('5e-4 / 0.01',)*2),
        (('Reward shaping horizon',)*2, ('100M steps',)*2, ('100M steps',)*2),
        (('约20M诊断的实际预算', 'Actual ~20M diagnostic budget'), ('166 updates / 19.92M steps',)*2, ('781 updates / 19.9936M steps',)*2),
        (('约100M正式训练的实际预算', 'Actual ~100M formal budget'), ('833 updates / 99.96M steps',)*2, ('3906 updates / 99.9936M steps',)*2),
    ])
    body += para('采用完整rollout向下取整，与官方循环的计数方式一致；20M只是停止位置，不改变100M的reward shaping进度。64/5备选同时改变两个训练设置，不能称为单变量实验。每个队友约8个episodes只是36人pool、300个episodes下的期望，不保证每次覆盖全部队友。',
                 'Budgets round down to complete rollouts, matching the released loop. The 20M endpoint does not shorten the 100M shaping schedule. The 64/5 fallback changes two settings and is not a single-factor test. Roughly eight episodes per partner is an expectation for 36 partners, not guaranteed coverage.')
    body += para('70%出餐成功率被记录为暂定操作目标：每个400-step episode至少出餐一次。它不是与另一个专属partner成绩的严格等价比较。还需查看逐partner、逐seat的validation轨迹和后期退化；单个seed的一次改善不能确认根因。',
                 'A 70% delivery-success rate is a provisional operational target: at least one delivery in a 400-step episode. It is not a matched comparison with another specialist partner. Per-partner, per-seat validation and late deterioration must also be examined; improvement in one seed does not establish causation.')
    results, result_links = diagnostic_results()
    body += table([('诊断模型', 'Diagnostic model'), ('Task return',)*2,
                   ('Ego seat 0 success',)*2, ('Ego seat 1 success',)*2,
                   ('选中模型的steps', 'Selected-model steps')], results)
    body += para('仅在19.92M-step诊断及每个partner、每个seat的100-episode evaluation全部完成后填充。Task return为双方共享的出餐奖励，计数一次；成功表示至少出餐一次。Validation-selected模型可以来自更早的checkpoint，不能把其选中步数误写为总训练预算。',
                 'Populate only after the 19.92M-step diagnostic and 100-episode evaluation for every partner and seat complete. Task return is the shared delivery reward counted once; success means at least one delivery. A validation-selected model may come from an earlier checkpoint; its selected step is not the total training budget.')
    for label, href in result_links:
        body += f'<p><a href="{escape(href, quote=True)}">{escape(label)}</a></p>'
    body += '</section><section id="population">'+text(*sections[1][1:], 'h2')
    body += table([('方法', 'Method'), ('S1 构造', 'S1 construction'), ('S2 frozen training pool',)*2], [
        (('HSP',)*2, ('复用原18个biased policies，并共用MEP来源。', 'Reuse 18 biased policies and share the MEP source population.'), ('18 biased＋前6个MEP members各3个checkpoints＝36。', '18 biased + three checkpoints from each of the first six MEP members = 36.')),
        (('MEP',)*2, ('12个members，每个10M steps；100 environments；population entropy coefficient=0.01。', '12 members, 10M steps each; 100 environments; population entropy coefficient 0.01.'), ('12×init/mid/final＝36。', '12 × init/mid/final = 36.')),
        (('FCP',)*2, ('12个独立self-play policies，每个10M steps；100 environments。', '12 independently trained self-play policies, 10M steps each; 100 environments.'), ('12×init/mid/final＝36。', '12 × init/mid/final = 36.')),
    ])
    body += para('MEP的额外奖励来自所有population members对已采样动作的混合概率：−0.01 log(mean_j π_j(a|o))。FCP不使用该奖励。每组12个members的S1总预算为120M joint steps；同一member的三个checkpoints不是三个独立训练seed。mid按接近最终self-play return一半的表现选取。',
                 'MEP adds −0.01 log(mean_j π_j(a|o)) using population probabilities of sampled actions. FCP omits this term. Each 12-member S1 budget totals 120M joint steps. Three checkpoints of one member are not independent training seeds. The mid checkpoint is selected near half the final self-play return.')
    body += para('MEP的init遵循官方首次保存整个population的时机：member 1已完成一次update，其余members尚未更新。未训练的checkpoint不虚构training return，也不参与mid的表现匹配。FCP的init则取各自训练开始后的首次保存。',
                 'MEP init follows the first released population-wide save: member 1 has completed one update and other members are untrained. Untrained snapshots have no fabricated training return and are excluded from performance-based mid selection. FCP init uses each member’s first post-update save.')
    body += para('候选checkpoint的保存频率与官方分别对齐；额外用于resume的checkpoint不加入候选。mid先在完整training return history中定位半final return对应的位置，再选择距离最近的候选checkpoint，而不是取训练时间的中点。',
                 'Candidate checkpoint schedules follow the released method-specific cadence. Extra recovery checkpoints are excluded from selection. Mid selection locates half the final return in the full training-return history, then chooses the nearest eligible checkpoint; it is not a time midpoint.')
    body += para('HSP、MEP、FCP各训练3个ego seeds（1、2、3），同一环境内统一S2设置、模型选择和test协议；这不是3个独立生成的队友池。若使用64/5备选，三种方法都使用同一备选设置。现有18个biased policies的训练来源保持原样，不据此声称S1已完成严格官方复现。',
                 'HSP, MEP and FCP each use three ego seeds (1, 2, 3), with the same S2 configuration, selection rule and test protocol; these are not three independently generated populations. Any 64/5 fallback applies consistently across methods. Reused biased policies retain their provenance; reuse does not establish strict S1 reproduction.')
    body += '</section><section id="integrity">'+text(*sections[2][1:], 'h2')
    body += para('每次update分别记录task return、加权shaping return、逐partner×ego seat的滚动统计、policy entropy、approximate KL、clip fraction和value loss。累计采样均衡与单次update覆盖分别报告。',
                 'Each update records task return, weighted shaping returns, rolling partner×ego-seat statistics, policy entropy, approximate KL, clip fraction and value loss. Cumulative sampling balance and within-update coverage are reported separately.')
    body += para('优先一次运行到约20M诊断终点。checkpoint包含actor/critic、optimizer、ValueNorm、PRNG、environment state和计数。必要恢复必须核对来源与完整状态，并验证后续update的一致性。定期frozen validation使用独立随机流，不消耗训练PRNG；validation与最终test seeds分离，同时保存最后模型与validation-selected模型。',
                 'Prefer one continuous run to the diagnostic endpoint. Checkpoints contain actor/critic, optimizers, ValueNorm, PRNG, environment state and counters. Recovery verifies provenance and complete-state replay. Periodic frozen validation uses its own RNG; validation and final-test seeds are separate, and both final and validation-selected policies are preserved.')
    body += para('为控制显存，使用无损uint8 rollout存储，以及在同一PPO minibatch内部平均分块gradients后再执行一次clipping和Adam；不增加optimizer更新次数。执行优化必须通过GPU数值检查。每次启动重新检查物理GPU 2及共享预算，先编译核算内存，再决定采用300配置或明确的备选。',
                 'Memory controls use lossless uint8 rollout storage and average chunk gradients within one PPO minibatch before a single clipping/Adam step. They do not add optimizer updates and require GPU numerical validation. Every launch rechecks physical GPU 2 and the shared budget; compilation-based memory analysis precedes configuration selection.')
    body += para('Convolution forward、参数形状和PPO目标保持原定义；weight gradient使用显式固定顺序的矩阵乘法实现，并启用deterministic XLA设置。必须分别检查forward、gradient与checkpoint后续update的一致性。该修订用于保证本轮实现可检查，不据此认定它解释了历史训练退化。',
                 'Convolution forward, parameter shapes and the PPO objective retain their definitions. Weight gradients use explicitly ordered matrix products with deterministic XLA execution. Forward, gradient and next-update checkpoint replay are checked separately. This revision makes the present implementation auditable; it does not establish the cause of historical deterioration.')
    body += para('另一个检查涉及categorical log-probability：当前GPU backend在单个recurrent chunk的gather backward上出现了与解析梯度不符的结果。实现改用数学等价的one-hot selection，保留原log-softmax与PPO公式，并独立检验forward和gradient。该特定形状下的发现不能直接解释历史8-environment实验的结果。',
                 'A separate check identified an incorrect categorical gather backward for a singleton recurrent chunk on the installed GPU backend. Mathematically equivalent one-hot selection retains log-softmax and the PPO formula, with separate forward and gradient checks. This shape-specific finding does not establish the cause of the historical 8-environment result.')
    body += para('已知实现差异：GPU版本为26-channel、HWC observation；官方old版本为20-channel、WHC observation。为保留现有模型，本轮不静默改变输入。相同动作序列的state/reward parity检查与observation差异单独报告，即使state一致也不等于完整输入等价。',
                 'Known difference: GPU observations have 26 channels in HWC order; the released old environment has 20 channels in WHC order. Existing model inputs remain intact. Same-action state/reward parity and observation differences are reported separately; state agreement does not imply full input equivalence.')
    evidence_path = out/'verification.json'
    if evidence_path.exists():
        evidence = json.loads(evidence_path.read_text())
        body += table([('实现检查', 'Implementation check'), ('实测证据', 'Measured evidence')], [
            (('300-environment compiler memory',)*2,
             (f"{evidence['compiler_device_bytes']:,} bytes；短程执行的实测峰值为{evidence.get('runtime_peak_mib', '—')} MiB，每次启动仍需重新检查。", f"{evidence['compiler_device_bytes']:,} bytes; measured short-run peak {evidence.get('runtime_peak_mib', '—')} MiB. Recheck admission on every launch.")),
            (('Checkpoint replay',)*2,
             (('300 environments：保存并恢复后，下一次update的全部状态与指标逐位一致。' if evidence.get('checkpoint_replay_bitwise_exact') else '尚未取得通过的完整检查。'),
              ('300 environments: next-update state and metrics match bitwise after save/restore.' if evidence.get('checkpoint_replay_bitwise_exact') else 'A passing complete check is not yet available.'))),
            (('原版/GPU同动作回放', 'CPU-reference/GPU same-action replay'),
             (f"{evidence['parity_steps']} steps：state、task/shaping reward、events和terminal一致；非穷尽验证。", f"{evidence['parity_steps']} steps: state, task/shaping rewards, events and termination agree; not exhaustive.")),
            (('Observation差异', 'Observation differences'),
             (f"{evidence['observation_mismatch_steps']}个回放steps存在审计映射后的observation差异；原生输入不等价。", f"Audit-projected observations differ in {evidence['observation_mismatch_steps']} replay steps; native inputs are not equivalent.")),
            (('官方script adapters', 'Official script adapters'),
             ('4类×2个seat×400 steps动作对照通过；未穷尽所有状态。', 'Action replay passes for four scripts × two seats × 400 steps; not exhaustive.')),
        ])
        body += para('其中一种observation差异已定位至官方old编码的物体集合合并：玩家持有soup时，同类场景物体可能从编码遍历集合中被覆盖，而真实state中的锅和soup仍然存在。该发现只用于披露输入差异，未修改训练环境。',
                     'One observation difference comes from object-list merging in the released old encoder: when a player holds soup, unowned soup objects can be overwritten in the encoded object collection while remaining in the true state. This documents an input difference; it does not modify the training environment.')
        body += '<a href="verification.json">'+text('检查记录与来源 SHA-256', 'Verification records and source SHA-256')+'</a>'
    if (out/'fcp-execution.html').exists():
        body += '<p><a href="fcp-execution.html">'+text('FCP 执行提速、数值检查与 checkpoint 恢复记录',
            'FCP execution speed, numerical checks and checkpoint restoration')+'</a></p>'
    body += '</section><section id="evaluation">'+text(*sections[3][1:], 'h2')
    body += para('保留training-partner evaluation检查是否学会训练任务。held-out evaluation使用6个独立seeds（11001–11006）训练的self-play final policies，以及经过验证的官方script adapters。脚本尚未移植或验证时不得填入已完成结果。所有伙伴的两个ego seats分别至少100个episodes。',
                 'Retain training-partner evaluation to test learning. Held-out evaluation uses final self-play policies trained with six independent seeds (11001–11006), plus validated official script adapters. Unimplemented or unverified scripts cannot be reported as evaluated. Evaluate each partner for at least 100 episodes per ego seat.')
    body += para('每个held-out partner训练约10M-step response reference，并按同一seat计算归一化return。10M预算不保证optimal best response；分母为零或参考模型未通过有效性检查时，归一化指标留空并报告原始return。评价伙伴、训练伙伴和模型选择数据须分离。',
                 'Train an approximately 10M-step response reference for each held-out partner and normalize returns within the same seat. This budget does not guarantee an optimal best response. Zero or invalid denominators leave normalized scores undefined; raw returns remain visible. Separate training partners, held-out partners and selection data.')
    body += table([('方法 / 3 ego seeds', 'Method / 3 ego seeds'), ('Training partners',)*2, ('Held-out AI',)*2, ('Official scripts',)*2, ('Response-normalized return',)*2],
                  [((method,)*2, ('待评测', 'Not evaluated'), ('待评测', 'Not evaluated'), ('待正式评测', 'Formal evaluation pending'), ('待reference训练', 'Reference training required')) for method in ('HSP', 'MEP', 'FCP')])
    body += para('这些实验首先验证训练有效性和对未见伙伴的合作表现。方法排名本身不能证明决策差异与执行差异必须分层；NEST motivation仍需相应的受控诊断。',
                 'These experiments first establish learning validity and cooperation with unseen partners. Method rankings alone do not prove that decision and execution differences require separate layers; NEST motivations still require targeted diagnostics.')
    body += '<details><summary>'+text('可复验配置与来源', 'Reproducible configurations and sources')+'</summary><ul>'
    links = [('Experiment protocol', '../../configs/overcooked_rebuild/experiment.json'),
             ('300-environment diagnostic', '../../configs/overcooked_rebuild/ego_biased18_300_seed1.json'),
             ('64-environment fallback', '../../configs/overcooked_rebuild/ego_biased18_64_fallback_seed1.json'),
             ('Matched 8-environment control', '../../configs/overcooked_rebuild/ego_biased18_8_matched_seed1.json'),
             ('Previous failure diagnosis', '../hsp-overcooked-diagnosis/index.html'),
             ('Pinned upstream HSP', 'https://github.com/samjia2000/HSP/tree/'+plan['upstream_commit'])]
    for label, href in links:
        body += f'<li><a href="{escape(href, quote=True)}">{escape(label)}</a></li>'
    body += '</ul>'+text('执行入口（每次启动均经过GPU预算检查）', 'Execution entry points (each launch checks the shared GPU budget)', 'h3')
    commands = '''source scripts/hsp-env.sh
# Preferred diagnostic: 166 full updates = 19.92M steps; shaping horizon remains 100M.
envs/hsp-gpu/bin/python -B scripts/run_hsp_ego.py outputs/overcooked_rebuild/diagnostic_300_seed1 \\
  --config configs/overcooked_rebuild/ego_biased18_300_seed1.json --updates 166 --expected-peak-mib 1600
# After diagnostic acceptance: generate the populations separately.
envs/hsp-gpu/bin/python -B scripts/run_overcooked_population.py outputs/overcooked_rebuild/mep \\
  --config configs/overcooked_mep_population.json
envs/hsp-gpu/bin/python -B scripts/run_overcooked_population.py outputs/overcooked_rebuild/fcp \\
  --config configs/overcooked_fcp_population.json
# Publish checksummed 36-partner pools; only completed populations are accepted.
envs/hsp-gpu/bin/python -B scripts/prepare_overcooked_stage2.py \\
  --mep-run outputs/overcooked_rebuild/mep --fcp-run outputs/overcooked_rebuild/fcp
# Each formal method has separate seed1, seed2 and seed3 configuration files.
envs/hsp-gpu/bin/python -B scripts/run_hsp_ego.py outputs/overcooked_rebuild/hsp_seed1 \\
  --config configs/overcooked_rebuild/ego_hsp_300_seed1.json --expected-peak-mib 1600'''
    body += '<pre><code>'+escape(commands)+'</code></pre></details></section></main></div><footer>'+escape(datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds'))+'</footer></div>'
    script = "document.getElementById('language').onclick=()=>{let r=document.documentElement,e=r.dataset.lang!=='en';r.dataset.lang=e?'en':'zh';r.lang=e?'en':'zh-CN';document.getElementById('language').textContent=e?'中文':'English';};"
    (out/'index.html').write_text('<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Overcooked · 实验重建</title><style>'+STYLE+'</style></head><body>'+body+'<script>'+script+'</script></body></html>\n')
    print(out/'index.html')


if __name__ == '__main__':
    build()
