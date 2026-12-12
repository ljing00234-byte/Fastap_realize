# LBF FCP：环境适配与执行协议

本模块将现有 FCP GPU implementation 接入已使用的 Jumanji LBF 环境。HSP 官方仓库没有 LBF pipeline，因此这里是明确记录的 adaptation，不能称为作者提供的 LBF 原实验复现。

## 实验设置

保留 7×7 棋盘、2 个 agents、3 个 food、`force_coop=true`、100-step episode horizon、原生 vector observation 和 `team_reward=mean(agent_rewards)`。完整合作采集的 task return 为 0.5；成功以全部 food 已采集为判据。训练不使用 hidden utility、dense shaping 或 action mask。

FCP 训练 12 个独立 shared self-play policies，seeds 为 1–12。每个 policy 在两个 seats 共用参数，每个训练 10M joint environment steps。100 environments × 400-step rollout 每次提供 40,000 joint steps、80,000 policy samples；每个 policy 250 updates，总计 3,000 updates、120M joint steps。PPO 保留 15 epochs、1 minibatch、learning rate 5e-4、entropy coefficient 0.01、ValueNorm、GAE、Huber/value clipping、gradient clipping 和 Adam。

`LBFFCPTrainer` 直接继承现有 `SharedPolicyPopulationTrainer._optimize`，没有另写 PPO loss。适配只涉及 native vector observation、transition/episode bookkeeping、task reward 和 collection metrics。LBF observation 中可出现 -1，因此保留 float32，不使用 Overcooked 的 uint8 编码。100-step episode 与 400-step PPO rollout 分开处理；已结束的 episode 显式 reset，尚未结束的 episode state、累计回报及 RNG 在 update 之间持续保留。沿用已有 learner 的 terminal GAE convention，timeout 也停止 bootstrap。

## Checkpoint 与队友池

沿用 FCP 已核对的 candidate 保存 cadence，以及 earliest / half-final-training-return / final 选择规则。`init` 是首次训练更新后的 checkpoint；`mid` 由 training return 决定，不是训练时间中点。每个 policy 保留三项，形成 36 个 checkpoints；这不意味着 36 个独立 policies 或 36 种不同策略。

完整 checkpoint 保存12个 policies 的参数、Adam、ValueNorm、RNG、member/global counters，以及全部 LBF rollout state 和累计 episode return。candidate history 与完整 training-return history 单独存储并校验 hash。每个 final checkpoint 使用共享 policy 配对及 NOOP/random replacement controls 检查合作采集；每个 physical placement 至少100局。全部12个 policies 完成预定步数且评测记录齐全后才发布 run 内的 `selected_pool.json`，并发布供 ego 使用的 `outputs/lbf_fcp/pools/fcp36.json`。canonical pool 额外绑定原始 pool 的 hash，不覆盖已有不同内容的队友池。

## 启动次序与验证

本轮固定顺序是：Overcooked 三个 ego seeds 完成并通过结果完整性核查 → 生成此前约定的图 → LBF `profile` → `check` → population training → LBF ego profile 与三个 ego seeds。准备代码不会提前运行 LBF GPU 任务。

```bash
source scripts/lbf-env.sh
"$LBF_PYTHON" -B scripts/run_lbf_fcp_population.py outputs/lbf_fcp/profile_001 --action profile
"$LBF_PYTHON" -B scripts/run_lbf_fcp_population.py outputs/lbf_fcp/check_001 --action check
"$LBF_PYTHON" -B scripts/run_lbf_fcp_population.py outputs/lbf_fcp/population_001 --action train
```

`--check-inputs` 只校验 host 配置与 provenance，不初始化 GPU。GPU `check` 先执行14项既有 native LBF interface tests，覆盖 cooperative LOAD、采集不足、food completion、reward、timeout、absorbing state、autoreset 与 JIT/vmap；随后使用真实 production shape，运行丢弃的 repeated update、finite/action 检查及完整 checkpoint roundtrip。它不消耗正式训练预算。`profile` 只提供 compiler memory estimate。正式 train 在同一 worker 内再次通过实际 update 检查，再使用原完整状态连续训练；不能把编译成功写成运行或学习成功。

所有 GPU 阶段通过现有 GPU2 monitor，沿用共享 cap 10,824 MiB。暂申报单 worker peak 3,000 MiB，最终需由 queued profile 与 runtime 监控核实。新增 launcher 的 pending-allocation 登记仅能在 Overcooked suite 完成后修改，以免破坏正在运行的冻结 source。不会自动扩张预算，也不会停止其他任务。

## 结果边界

训练预算完成不等于 convergence。self-play 合作成绩属于配对结果，不单独认证某个 policy 的普遍合作能力。后续 ego 与这些训练 partners 的评测仍属于 training-pool performance；held-out partner generalization、方法排名和 NEST motivation 需要另行验证。
