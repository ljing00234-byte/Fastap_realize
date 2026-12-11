"""Render completed FCP execution evidence; never import an ML framework."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
from html import escape
import json
import math
import os
from pathlib import Path
import statistics
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_lbf_hsp_report import STYLE, table, text


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(value):
    return str(value), str(value)


def number(value, digits=3):
    return f'{value:,.{digits}f}' if isinstance(value, (int, float)) and math.isfinite(value) else '—'


def scientific(value):
    return f'{value:.3e}' if isinstance(value, (int, float)) and math.isfinite(value) else '—'


def outcome(value):
    return ('通过', 'Passed') if value is True else ('未通过', 'Not passed') if value is False else ('未测量', 'Not measured')


def build(args):
    benchmark = read(args.benchmark)
    allowed_formats = ('overcooked-population-execution-benchmark-v1', 'overcooked-population-unroll-benchmark-v1')
    if benchmark.get('format') not in allowed_formats or benchmark.get('status') != 'complete':
        raise ValueError('A completed FCP execution benchmark is required')
    unroll = benchmark['format'] == 'overcooked-population-unroll-benchmark-v1'
    axis = 'gradient_scan_unroll' if unroll else 'gradient_microbatch_size'
    axis_label = 'Gradient scan unroll' if unroll else 'Gradient microbatch'
    protocol_path = Path(benchmark['protocol'])
    if sha256(protocol_path) != benchmark['protocol_sha256']:
        raise ValueError('Benchmark protocol checksum mismatch')
    protocol = read(protocol_path)
    config = protocol['configuration']
    cases = benchmark['cases']
    if not cases or cases[0]['gradient_microbatch_size'] != config['gradient_microbatch_size']:
        raise ValueError('Benchmark baseline disagrees with the frozen training protocol')
    migration = read(args.migration) if args.migration.exists() else None
    math_validation = read(args.math_evidence) if args.math_evidence.exists() else None
    if math_validation is not None and math_validation.get('status') == 'complete':
        if (math_validation.get('format') != 'overcooked-fcp-microbatch-math-validation-v1'
                or math_validation.get('protocol_sha256') != sha256(protocol_path)
                or math_validation.get('checkpoint_sha256') != benchmark['checkpoint_sha256']):
            raise ValueError('Independent mathematical evidence does not match the benchmark inputs')
    else:
        math_validation = None
    decision = None
    if migration is not None:
        recorded_benchmark = Path(migration.get('benchmark', {}).get('path', '')).resolve()
        if (migration.get('format') != 'overcooked-population-execution-migration-v1'
                or recorded_benchmark not in (args.benchmark, args.microbatch_benchmark)
                or migration.get('benchmark', {}).get('sha256') != sha256(recorded_benchmark)):
            raise ValueError('Migration does not reference one of the displayed benchmark records')
        target_metadata = read(Path(migration['target_checkpoint'] + '.json'))
        if target_metadata.get('execution_migration', {}).get('sha256') != sha256(args.migration):
            raise ValueError('Migrated checkpoint does not bind this migration record')
        if migration.get('acceptance_mode') in ('mathematical_and_policy_distance', 'optimizer_update_and_execution_audit'):
            accepted = migration.get('mathematical_acceptance', {})
            if (math_validation is None
                    or Path(accepted.get('path', '')).resolve() != args.math_evidence
                    or accepted.get('sha256') != sha256(args.math_evidence)):
                raise ValueError('Migration mathematical acceptance does not bind this completed validation')
            if migration['acceptance_mode'] == 'mathematical_and_policy_distance' and math_validation.get('overall_passed') is not True:
                raise ValueError('Mathematical-threshold acceptance requires its original gates to pass')
            if migration['acceptance_mode'] == 'optimizer_update_and_execution_audit':
                decision_record = migration.get('decision', {})
                decision_path = Path(decision_record.get('path', '')).resolve()
                decision_path.relative_to(ROOT)
                if sha256(decision_path) != decision_record.get('sha256'):
                    raise ValueError('Independent execution-decision checksum mismatch')
                decision = read(decision_path)
                core = {key: value for key, value in migration.items() if key != 'decision'}
                core_hash = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                if (decision.get('format') != 'overcooked-fcp-optimizer-execution-decision-v1'
                        or decision.get('adopted') is not True
                        or decision.get('acceptance_mode') != migration['acceptance_mode']
                        or Path(decision.get('migration_path', '')).resolve() != args.migration
                        or decision.get('migration_core_sha256') != core_hash
                        or decision_record.get('migration_core_sha256') != core_hash
                        or decision.get('original_math_threshold_results') != math_validation
                        or decision.get('original_strict_selected_case') != migration['benchmark']['selected_case']
                        or decision.get('original_math_overall_passed') != math_validation['overall_passed']
                        or decision.get('original_strict_comparison_passed') is not False
                        or accepted.get('optimizer_update_audit_passed') is not True):
                    raise ValueError('Independent execution decision does not preserve the recorded evidence')
    monitors = [read(path) for path in (args.benchmark.parent / 'launches').glob('*/monitor.json')]
    peak = max((value.get('sampled_process_peak_mib', 0) for value in monitors), default=None)
    budget = min((value['budget_mib'] for value in monitors), default=None)
    para = lambda zh, en: text(zh, en, 'p')
    sections = [('protocol', '优化范围与固定设置', 'Scope and fixed settings'),
                ('performance', '实测执行速度', 'Measured execution speed'),
                ('numerical', '数值一致性检查', 'Numerical consistency checks'),
                ('resume', '状态恢复与证据', 'State restoration and evidence')]
    body = '<div class="shell"><div class="top">' + text('OVERCOOKED · FCP EXECUTION', 'OVERCOOKED · FCP EXECUTION')
    body += '<button id="language">English</button></div><header>'
    body += text('FCP 训练执行优化', 'FCP training execution optimization', 'h1')
    body += para('本报告检验 gradient 执行方式的调整能否降低运行时间，并分别检查单次 optimizer update 的数值误差和完整 PPO update 后的 policy 距离。它不评估队友的合作能力，也不据此判断 convergence。',
                 'This report tests whether changes to gradient execution reduce runtime, separately examining numerical error in one optimizer update and policy distance after a complete PPO update. It does not evaluate cooperative ability or establish convergence.')
    body += '</header><div class="layout"><nav>'
    for index, (name, zh, en) in enumerate(sections, 1):
        body += f'<a href="#{name}">' + text(f'{index:02d} · {zh}', f'{index:02d} · {en}') + '</a>'
    body += '</nav><main><section id="protocol">' + text(*sections[0][1:], 'h2')
    ppo = config['ppo']
    body += table([('设置', 'Setting'), ('固定值', 'Fixed value')], [
        (pair('Independent self-play policies'), pair(config['population_size'])),
        (pair('Joint environment steps / policy'), pair(f"{config['steps_per_member']:,}")),
        (pair('Parallel environments / episode steps'), pair(f"{ppo['num_envs']} / {ppo['rollout_length']}")),
        (pair('PPO epochs / minibatches'), pair(f"{ppo['update_epochs']} / {ppo['num_minibatches']}")),
        (pair('Learning rate / entropy coefficient'), pair(f"{ppo['learning_rate']} / {ppo['entropy_coefficient']}")),
        (pair('Reward shaping horizon'), pair(f"{config['shaping_horizon']:,} joint steps")),
    ])
    body += para('每次 update 的完整 PPO minibatch 包含两个 seats 的 80,000 个 policy samples。各部分 gradients 合并后，仍只执行一次 gradient clipping 和 optimizer step。原有训练预算、采样、网络和 checkpoint selection 规则保持不变。',
                 'Each full PPO minibatch contains 80,000 policy samples from both seats. Gradients are combined before one clipping operation and optimizer step. Training budgets, sampling, networks and checkpoint selection remain unchanged.')
    if unroll:
        body += para('本次完成的比较固定 gradient microbatch=400，仅调整 gradient accumulation 中的 scan unroll。它改变编译器一次展开多少次循环，并不将相邻 chunks 合并为更大的 microbatch。',
                     'The completed comparison fixes gradient microbatch=400 and varies only scan unrolling during gradient accumulation. This changes how many loop iterations the compiler expands, without merging neighboring chunks into a larger microbatch.')
    body += '</section><section id="performance">' + text(*sections[1][1:], 'h2')
    rows = []
    for case in cases:
        rows.append((pair(case[axis]), pair(case['gradient_chunks_per_epoch']),
                     pair(number(case.get('median_update_seconds'))), pair(number(case.get('speedup_vs_baseline'), 2)),
                     outcome(case.get('eligible'))))
    body += table([pair(axis_label), ('每个 epoch 的 chunks', 'Chunks per epoch'),
                   ('Update 耗时中位数（秒）', 'Median update time (s)'), ('相对 baseline 的速度倍数', 'Speed relative to baseline'),
                   ('Strict replay 检查', 'Strict replay check')], rows)
    body += para(f"每种配置计时 {benchmark['timed_updates_per_candidate']} 次连续 updates；compilation 和首次 execution 分开记录，不计入表中的中位数。不同配置从同一个 checkpoint 出发。benchmark updates 全部丢弃，不进入正式训练预算或候选队友池。",
                 f"Each configuration times {benchmark['timed_updates_per_candidate']} consecutive updates. Compilation and first execution are recorded separately and excluded from the median. Configurations start from the same checkpoint. All benchmark updates are discarded and do not enter the production training budget or candidate pool.")
    body += para(f"本次 benchmark 的监测峰值为 {number(peak, 0)} MiB；共享显存预算为 {number(budget, 0)} MiB。峰值来自整次 benchmark 的运行监测，不能解释为每种配置各自的峰值。速度倍数只描述本次硬件与配置下的短时测量。",
                 f"The monitored peak for the benchmark was {number(peak, 0)} MiB, within a shared budget of {number(budget, 0)} MiB. This is an overall observed peak, not a separate peak for each configuration. Speed ratios describe this short measurement on the current hardware and configuration.")
    if unroll and args.microbatch_benchmark.exists():
        earlier = read(args.microbatch_benchmark)
        if earlier.get('format') != 'overcooked-population-execution-benchmark-v1':
            raise ValueError('Unexpected earlier microbatch benchmark format')
        earlier_rows = []
        for case in earlier['cases']:
            earlier_rows.append((pair(case['gradient_microbatch_size']), pair(number(case.get('median_update_seconds'))),
                                 pair(number(case.get('speedup_vs_baseline'), 2)), outcome(case.get('eligible'))))
        body += text('此前的 larger-microbatch 尝试', 'Earlier larger-microbatch attempt', 'h3')
        body += table([pair('Gradient microbatch'), ('Update 耗时（秒）', 'Update time (s)'),
                       ('速度倍数', 'Relative speed'), ('Strict replay 检查', 'Strict replay check')], earlier_rows)
        failure = args.microbatch_benchmark.parent / 'failure.json'
        if failure.exists():
            failure_record = read(failure)
            if 'Out of memory' not in failure_record.get('error', ''):
                raise ValueError('Earlier failure is not the recorded allocator OOM; revise its interpretation')
            earlier_monitors = [read(path) for path in (args.microbatch_benchmark.parent / 'launches').glob('*/monitor.json')]
            earlier_peak = max((value.get('sampled_process_peak_mib', 0) for value in earlier_monitors), default=None)
            earlier_limit = min((value['estimated_peak_mib'] for value in earlier_monitors), default=None)
            body += para(f'该尝试未完整完成。2000、4000 microbatch 的执行时间减少，但原 Strict replay 检查未通过；8000 microbatch 发生 GPU allocator OOM。该 benchmark 的采样峰值为 {number(earlier_peak, 0)} MiB，进程上限为 {number(earlier_limit, 0)} MiB。OOM 表示该次分配无法满足，不表示正式训练发生 OOM，也不表示超过共享显存预算。原始失败记录与部分结果均保留，不能将该尝试改写为成功完成。',
                         f'This attempt did not complete. Microbatches 2000 and 4000 reduced execution time but failed the original strict-replay checks; microbatch 8000 encountered a GPU allocator OOM. The sampled benchmark peak was {number(earlier_peak, 0)} MiB against a process limit of {number(earlier_limit, 0)} MiB. This means that allocation could not be satisfied; it does not mean that production training encountered OOM or that the shared GPU budget was exceeded. The original failure record and partial results remain unchanged.')
    body += '</section><section id="numerical">' + text(*sections[2][1:], 'h2')
    rows = []
    for case in cases:
        comparison = case.get('comparison', {})
        groups = comparison.get('groups', {})
        active = case.get('active_update_comparison', {})
        probe = case.get('policy_probe', {})
        exact = (groups.get('counters_rng_value_norm', {}).get('exact') is True
                 and groups.get('rollout_metrics', {}).get('exact') is True) if groups else None
        rows.append((pair(case[axis]), outcome(exact),
                     pair(scientific(active.get('actor_params', {}).get('update_relative_l2'))),
                     pair(scientific(active.get('critic_params', {}).get('update_relative_l2'))),
                     pair(scientific(probe.get('mean_categorical_kl'))), outcome(comparison.get('passed'))))
    body += table([pair(axis_label), ('RNG、ValueNorm、计数与 rollout metrics 完全一致', 'Exact RNG, ValueNorm, counters and rollout metrics'),
                   pair('Actor update-relative L2'), pair('Critic update-relative L2'), pair('Mean categorical KL'),
                   ('综合检查', 'Combined check')], rows)
    body += para('baseline 在相同输入状态下重复一次完整 update，并要求 bitwise exact。candidate 与 baseline 的比较使用同一输入和 RNG；参数及 optimizer 的容差为 atol=2e-5、rtol=2e-5。Actor 和 critic 的 update-relative L2 均须不超过 1e-3，即误差范数除以 baseline 参数更新范数。未更新的 members 必须保持不变。',
                 'The baseline repeats a complete update from the same input and must be bitwise exact. Candidate comparisons use the same input and RNG; parameter and optimizer tolerances are atol=2e-5 and rtol=2e-5. Actor and critic update-relative L2 must each be at most 1e-3: the error norm divided by the baseline parameter-update norm. Inactive members must remain unchanged.')
    body += para('固定 reset observations 上还检查 policy logits 和 mean categorical KL，其中 KL 上限为 1e-7。Float32 的累加顺序改变可能产生非零误差；通过容差检查不等于逐位相同，也不证明完整训练 trajectory 或最终表现相同。数值检查结果与训练效果必须分别讨论。',
                 'Policy logits and mean categorical KL are also checked on fixed reset observations, with a KL limit of 1e-7. Changing float32 accumulation order can produce nonzero differences. Passing tolerances does not mean bitwise equality and does not establish identical full-training trajectories or final performance. Numerical validity and training performance must be considered separately.')
    if unroll:
        body += table([('额外恢复检查', 'Additional restoration check'), ('结果', 'Result')], [
            (('Baseline 从 checkpoint 连续恢复 12 次 updates，与原训练保存状态逐位一致',
              'Baseline continues for 12 updates from a checkpoint and exactly matches the original saved training state'),
             outcome(benchmark.get('baseline_continuation_bitwise_exact')))])
        body += para('上述 12-update 比较验证的是恢复后的 baseline 与原训练保存状态的一致性。每个 unroll candidate 的严格数值比较仅覆盖同一输入下的一次完整 15-epoch update；随后三次 updates 用于计时与 finite 检查，不要求 trajectory 相同。不能将 baseline 的恢复检查推广为 candidate 的长期等价性。',
                     'The 12-update comparison validates the restored baseline against the original saved training state. Each unroll candidate receives a strict numerical comparison for one complete 15-epoch update from the same input. Three subsequent updates measure runtime and finiteness without requiring matching trajectories. Baseline restoration evidence does not establish long-run equivalence of a candidate.')
    body += para('Strict replay 的问题是：不同 execution 设置产生的完整 update 是否接近相同。该门槛不是 PPO 科学有效性的通用界限；未通过也不能单独说明优化目标已改变。以下补充检查回答更具体的问题：一次 optimizer update 的 gradients 与 Adam 更新是否接近，以及完整 update 后 policy 在实际 rollout observations 上相差多大。它使用独立证据，不修改此前未通过的结果。',
                 'Strict replay asks whether complete updates under different execution settings are nearly identical. Its threshold is not a universal criterion for PPO validity; failing it alone does not establish a changed objective. The additional checks ask narrower questions: whether gradients and Adam updates agree for one optimizer step, and how far policies differ on actual rollout observations after a complete update. They provide separate evidence without rewriting earlier failed checks.')
    if math_validation is not None:
        body += text('独立 mathematical update 检查：400 与 2000 microbatch', 'Independent mathematical-update check: microbatches 400 and 2000', 'h3')
        math_rows = []
        for state_name, label in (('initialized', ('初始化状态', 'Initialized state')), ('trained', ('训练 checkpoint', 'Trained checkpoint'))):
            result = math_validation['mathematical_update_validation']['states'][state_name]
            for role in ('actor', 'critic'):
                row = result[role]
                clipping = ('未触发', 'Inactive') if row['clipping_inactive'] else ('已触发；两条路径均执行 clipping', 'Active; clipping applies in both paths')
                math_rows.append(((label[0] + ' · ' + role, label[1] + ' · ' + role),
                                  pair(scientific(row['gradient_relative_l2'])), pair(scientific(row['gradient_max_abs'])),
                                  pair(scientific(row['adam_delta_relative_l2'])), clipping, outcome(row['passed'])))
        body += table([('输入与模型', 'Input and model'), pair('Applied-gradient relative L2'), pair('Applied-gradient max absolute error'),
                       pair('Adam delta relative L2'), pair('Gradient clipping'), ('原始组合判据', 'Original combined criterion')], math_rows)
        body += para('仅在此诊断中，将一次 PPO update 限制为一个 epoch，以隔离一次 optimizer step；正式训练仍使用 15 epochs。预设门槛为 gradient relative L2≤1e-4、Adam delta relative L2≤1e-3、float absolute error≤2e-5，并单独要求 RNG、ValueNorm、计数和 rollout metrics 完全一致。Gradients 从 Adam 一阶矩反推；只有 clipping 未触发时才将其解释为未裁剪 gradients。',
                     'Only this diagnostic uses one epoch per PPO update to isolate one optimizer step; production retains 15 epochs. Prespecified limits are gradient relative L2≤1e-4, Adam delta relative L2≤1e-3 and float absolute error≤2e-5, with separate exact checks for RNG, ValueNorm, counters and rollout metrics. Gradients are reconstructed from Adam first moments and interpreted as unclipped gradients only when clipping is inactive.')
        body += para('Gradient clipping 是正式 PPO 的正常步骤。初始化 critic 的 pre-clip norm 大于阈值时，两条路径均按同一规则裁剪；此时 Adam 一阶矩反推出的是实际使用的 clipped gradient。原判据要求 clipping 不触发，是为了判断能否把它解释为 raw gradient，不能把正常 clipping 本身写成训练错误。',
                     'Gradient clipping is a normal step in production PPO. When the initialized critic exceeds the clipping threshold, both paths clip under the same rule; Adam first moments then recover the applied clipped gradient. The original requirement that clipping remain inactive supports interpretation as a raw gradient. Normal clipping itself is not a training error.')
        loss_rows = []
        for state_name, label in (('initialized', ('初始化状态', 'Initialized state')), ('trained', ('训练 checkpoint', 'Trained checkpoint'))):
            row = math_validation['mathematical_update_validation']['states'][state_name]
            loss_rows.append((label, outcome(row['exact_state']['exact']), outcome(row['exact_rollout']['exact']),
                              outcome(row['raw_loss_entropy']['within_tolerance']), pair(scientific(row['raw_loss_entropy']['max_abs']))))
        body += table([('输入', 'Input'), ('RNG、ValueNorm 与计数完全一致', 'Exact RNG, ValueNorm and counters'),
                       ('Rollout metrics 完全一致', 'Exact rollout metrics'), ('Loss / entropy 容差检查', 'Loss / entropy tolerance check'),
                       pair('Loss / entropy max absolute error')], loss_rows)
        distance = math_validation['policy_distance_validation']
        body += text('完整 15-epoch update 后的 rollout-policy 距离', 'Rollout-policy distance after a complete 15-epoch update', 'h3')
        body += table([('指标', 'Metric'), ('实测', 'Measured'), ('预设上限', 'Prespecified limit')], [
            (pair('Mean categorical KL'), pair(scientific(distance['mean_kl'])), pair('1e-4')),
            (pair('P99 categorical KL'), pair(scientific(distance['p99_kl'])), pair('1e-3')),
            (pair('Greedy action disagreement'), pair(number(distance['greedy_disagreement'] * 100, 3) + '%'), pair('1%')),
            (('独立补充检查总结果', 'Combined additional-check result'), outcome(math_validation['overall_passed']), pair('—')),
        ])
        body += para(f"从同一训练 checkpoint 的实际 rollout 均匀抽取 {distance['observation_count']:,} 个 observations，覆盖 {distance['rollout_time_steps_covered']} 个 time steps 和两个 seats；两条路径的 inference batch 均固定为 {distance['inference_batch']}。这些结果只覆盖已测量的状态和 observations，不证明误差的具体成因、所有状态上的等价性、长期 trajectory 一致性或最终学习效果。",
                     f"The probe uniformly samples {distance['observation_count']:,} observations from the actual rollout of the same training checkpoint, covering {distance['rollout_time_steps_covered']} time steps and both seats. Both inference paths use batch size {distance['inference_batch']}. These results cover only the tested states and observations; they do not establish the specific error mechanism, equivalence across all states, matching long-run trajectories or final learning performance.")
        if math_validation['overall_passed'] is False:
            body += para('独立诊断的原始 overall_passed 仍为 false。除 raw-gradient 解释受到 clipping 限制外，训练 checkpoint 的 actor gradient relative L2 以及完整 update 后的 mean / P99 KL 也超过了原定上限。Loss / entropy 已通过各自容差检查。采用执行优化的决定若另行作出，必须与这些原始结果分别记录。',
                         'The independent diagnostic retains overall_passed=false. In addition to the clipping limitation on raw-gradient interpretation, trained-checkpoint actor gradient relative L2 and post-update mean / P99 KL exceed their original limits. Loss and entropy pass their own tolerance checks. Any separate decision to adopt the execution change must be recorded independently from these original results.')
    body += '</section><section id="resume">' + text(*sections[3][1:], 'h2')
    if migration is None:
        body += para('尚未读取到 execution migration 记录。因此，本报告只展示已完成的 benchmark，不据此声称优化配置已用于正式训练。',
                     'No execution-migration record is available. This report therefore presents the completed benchmark without claiming that optimized execution has been adopted for production training.')
    else:
        body += para('已保存 execution migration 记录。恢复时须保留原 actor、critic、optimizer、ValueNorm、RNG、每个 member 的步数和 candidate history；仅修改经过验证的 execution 配置及其 provenance。checkpoint payload 与 migration 证据的具体校验结果见下方原始记录。',
                     'An execution-migration record is available. Restoration must preserve actors, critics, optimizers, ValueNorm, RNG, per-member counters and candidate history. Only validated execution settings and their provenance may change. The raw migration record below contains the specific payload and evidence checks.')
        change = migration['execution_change']
        migration_setting = ('Gradient scan unroll', f"{change['gradient_scan_unroll_before']} → {change['gradient_scan_unroll_after']}") if change.get('mode') == 'scan_unroll' else ('Gradient microbatch', f"{change['gradient_microbatch_size_before']} → {change['gradient_microbatch_size_after']}")
        body += table([('记录', 'Record'), ('值', 'Value')], [
            (pair('Migration status'), pair(migration.get('status', 'prepared'))),
            (pair('Acceptance evidence'), pair(migration.get('acceptance_mode', 'strict_replay'))),
            (pair(migration_setting[0]), pair(migration_setting[1])),
            (pair('Checkpoint update / joint steps'), pair(f"{migration['original_update']:,} / {migration['original_environment_steps']:,}")),
            (pair('Payload byte-identical'), outcome(migration.get('payload_byte_identical'))),
            (pair('Candidate history byte-identical'), outcome(migration.get('candidate_snapshot_byte_identical'))),
            (pair('Migration evidence SHA-256'), pair(sha256(args.migration))),
        ])
        if migration.get('acceptance_mode') == 'mathematical_and_policy_distance':
            body += para('此次采用独立 mathematical update 与 rollout-policy distance 检查作为 execution 迁移依据。原 microbatch 2000 的 Strict replay 结果仍为未通过，不重新标为通过。迁移使用已有实测速度证据，并保留恢复前的完整训练状态。',
                         'This migration uses independent mathematical-update and rollout-policy-distance evidence. The original microbatch-2000 strict-replay result remains failed and is not relabeled. Migration uses the existing timing evidence and preserves the full training state before restoration.')
        elif migration.get('acceptance_mode') == 'optimizer_update_and_execution_audit':
            max_delta = max(row[role]['adam_delta_relative_l2'] for row in math_validation['mathematical_update_validation']['states'].values() for role in ('actor', 'critic'))
            body += para(f'本次采用 microbatch 2000 的依据是独立保存的 execution decision：保持 PPO objective、完整 minibatch、15 epochs 和 optimizer step 数，检查实际 applied gradients、参数、Adam moments 和 clipping branches，并接受 float32 update 及后续采样 trajectory 可能不同。四个 state–model 组合中，Adam delta relative L2 最大为 {number(max_delta * 100, 5)}%。该决定不把原 Strict replay 或 mathematical overall 结果改为通过，也不保证最终回报相同。',
                         f'The adoption of microbatch 2000 follows a separately saved execution decision: retain the PPO objective, full minibatch, 15 epochs and optimizer-step count; inspect applied gradients, parameters, Adam moments and clipping branches; and accept potentially different float32 updates and subsequent sampling trajectories. The largest Adam delta relative L2 across the four state–model combinations is {number(max_delta * 100, 5)}%. This decision does not relabel the original strict-replay or mathematical-overall results as passed and does not guarantee identical final returns.')
    progress_path = args.resumed_run / 'progress.json'
    if progress_path.exists():
        progress = read(progress_path)
        body += para(f"报告生成时，恢复后的正式训练记录包含累计 {progress['environment_steps']:,} joint environment steps。该计数包含恢复前已保存的训练；它不是重新开始的一次独立训练，也不表示已经达到 convergence。",
                     f"At report generation, resumed production training records {progress['environment_steps']:,} cumulative joint environment steps. This includes saved training before restoration; it is not a new independent run and does not establish convergence.")
        metrics_path = args.resumed_run / 'metrics.jsonl'
        if metrics_path.exists():
            data = metrics_path.read_text()
            lines = data.splitlines()
            if data and not data.endswith('\n'):
                lines = lines[:-1]
            records = [json.loads(line) for line in lines if line.strip()]
            warm = [row['update_seconds'] for row in records if row.get('first_update_includes_compile') is False][-10:]
            original = read(args.microbatch_benchmark) if args.microbatch_benchmark.exists() else benchmark
            baseline_case = next(case for case in original['cases'] if case['gradient_microbatch_size'] == 400)
            if warm:
                current_median = statistics.median(warm)
                original_median = baseline_case['median_update_seconds']
                body += table([('Execution 测量', 'Execution measurement'), ('结果', 'Result')], [
                    (('原 baseline benchmark median', 'Original baseline benchmark median'), pair(number(original_median) + ' s/update')),
                    (('恢复后最近 warm updates median', 'Median of recent warm updates after restoration'), pair(number(current_median) + ' s/update')),
                    (('纳入恢复后统计的 updates', 'Resumed updates included'), pair(len(warm))),
                    (('相对原 baseline 的实测速度倍数', 'Measured speed relative to original baseline'), pair(number(original_median / current_median, 2) + '×')),
                ])
                body += para('以上是报告生成时的 execution 测量快照，排除恢复后包含 compilation 的首个 update。正式训练与 baseline benchmark 并非同一时刻的受控硬件对比；该速度比较不能解释为训练回报、样本效率或最终合作能力的提升。',
                             'This execution snapshot excludes the first resumed update containing compilation. Production training and the baseline benchmark are not a controlled simultaneous hardware comparison. The speed ratio does not imply improved return, sample efficiency or final cooperative ability.')
    evidence = [('Benchmark', args.benchmark), ('Frozen training protocol', protocol_path),
                ('Migration', args.migration), ('Production progress snapshot', progress_path)]
    if unroll:
        evidence += [('Earlier microbatch benchmark (partial)', args.microbatch_benchmark),
                     ('Earlier OOM evidence', args.microbatch_benchmark.parent / 'failure.json')]
    if math_validation is not None:
        evidence.append(('Independent mathematical and rollout-policy evidence', args.math_evidence))
    if decision is not None:
        evidence.append(('Independent execution-adoption decision', decision_path))
    body += '<ul>'
    for label, path in evidence:
        if path.exists():
            href = os.path.relpath(path, args.output.parent)
            body += f'<li><a href="{escape(href, quote=True)}">{escape(label)}</a></li>'
    body += '</ul></section></main></div><footer>'
    body += escape(datetime.now(ZoneInfo('Asia/Singapore')).isoformat(timespec='seconds')) + '</footer></div>'
    script = "document.getElementById('language').onclick=()=>{let r=document.documentElement,e=r.dataset.lang!=='en';r.dataset.lang=e?'en':'zh';r.lang=e?'en':'zh-CN';document.getElementById('language').textContent=e?'中文':'English';};"
    result = '<!doctype html><html lang="zh-CN" data-lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FCP · Execution optimization</title><style>' + STYLE + '</style></head><body>' + body + '<script>' + script + '</script></body></html>\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(result)
    print(args.output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_unroll_001/benchmark.json')
    p.add_argument('--microbatch-benchmark', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_speed_001/benchmark.json')
    p.add_argument('--math-evidence', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_math_002/validation.json')
    p.add_argument('--migration', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_execution_migration_001/migration.json')
    p.add_argument('--resumed-run', type=Path, default=ROOT / 'outputs/overcooked_rebuild/fcp_002')
    p.add_argument('--output', type=Path, default=ROOT / 'reports/overcooked-rebuild/fcp-execution.html')
    args = p.parse_args()
    for key in ('benchmark', 'microbatch_benchmark', 'math_evidence', 'migration', 'resumed_run', 'output'):
        path = getattr(args, key).resolve()
        path.relative_to(ROOT)
        setattr(args, key, path)
    build(args)


if __name__ == '__main__':
    main()
