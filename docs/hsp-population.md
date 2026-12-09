# HSP 正式偏好队友集：生成、评估与筛选

更新：2026-12-09。本轮将 Counter Circuit 的 HSP S1 从单个候选功能验证扩展为完整候选集合。使用此前验证的 GPU 移植和独立 agent/训练接口，游戏推进与策略训练均在物理 GPU 2。本文描述的是运行协议，不表示 36 个候选已经全部完成。

## 规模与完成口径

- 生成种子 1–36 的 **36 组候选配对**。每组包含偏好角色 0 和与其共同训练的合作角色 1，每组累计 **1,000 万次联合环境推进**。
- 先将种子 7 从已有的 1,001,600 步检查点续训至 1,000 万步，其余 35 组从独立初始化开始。新采样目标合计 358,998,400 步，最终候选集合的累计训练量为 3.6 亿步。
- 每组训练完后，独立加载两个角色的导出模型，完成评估和质量记录，再启动下一组。GPU 作业串行，不为不同候选重复分配共享预算。
- 36 组全部完成并验证后，按作者的事件多样性规则选择 **18 个偏好角色 0**，保留全部 36 组原始结果供检查。

这 18 个策略是 HSP 的偏好伙伴部分。作者第二阶段使用的 36 人混合库还包含 **18 个 MEP 检查点**；本轮没有训练 MEP，也没有训练 HSP 第二阶段 ego，因此不能把本轮产物称为完整的作者混合库。

总配置为 [hsp_population_counter_circuit.json](../configs/hsp_population_counter_circuit.json)，单组配置为 [hsp_counter_circuit_first_teammate_fullbatch.json](../configs/hsp_counter_circuit_first_teammate_fullbatch.json)。作者源码固定在提交 `79be728dafaa6217cc15d285525bb4dc149bdeda`，参考 `hsp/scripts/hsp/s1/random3.sh`、`hsp/scripts/eval_events.sh` 和 `hsp/scripts/hsp/greedy_select.py`。

按已测单组吞吐估计，36 组训练约需一天，另加各组评估；这是共享 GPU 条件下的初步估计，当前进度和剩余时间以 `progress.json` 为准。保留每 50 次更新的检查点，预计检查点合计约 14.3 GiB，另有导出模型、日志与评估记录。

## 与作者设置的关系

训练保留每组 1,000 万步、400 步回合及 rollout、15 个 PPO epoch、1 个 minibatch、网络结构、学习率和隐藏奖励取值。为适应现有预算，并行环境数为 **8，作者为 100**；本轮每次更新 3,200 步，共 3,125 次更新。缓冲区大小和单位样本对应的优化次数因此不同，观测仍是 JaxMARL 的 26 通道表示。本轮属于正式运行 GPU 移植，不能称为训练统计量、观测及状态转换均与原论文严格等价。

奖励协议沿用固定作者代码和已有种子 7 检查点：两个角色均在隐藏奖励之外叠加稠密塑形，`reward_shaping_horizon=0` 保持系数 1。论文附录 E.3 关于偏好策略不使用塑形的文字与该版本公开训练入口和环境组合不同。本轮没有在队列中途切换奖励定义；所有实际隐藏权重和生效配置均进入检查点及导出元数据。

共享显存预算沿用 10,824 MiB；每个作业申报 1,536 MiB，其中训练 JAX 池为 768 MiB。暂停的 TrajeDi 的实际占用和峰值预留继续计入预算。每次作业启动都重新核对 GPU UUID、显存与已有任务；资源不足时停止队列并报告，不终止其他任务、不切换 GPU、不扩张预算。

## 完整回合评估

正式事件评估对齐作者的随机动作采样设置：评估种子为 **1**，偏好角色分别处于物理玩家 0 和 1，**每种站位 100 个完整回合**。环境回合长度为 400，分批执行，不因为回合数增加而同时分配 100 个环境。

额外保留贪心动作、角色 0 替换成随机动作、角色 0 替换成原地停留三种诊断条件，同样每站位 100 回合。每组总计 800 个评估回合，但不同条件不混在一起计算成功率。固定初态下贪心回合是重复行为诊断，不是独立的随机试验。

记录共享任务回报、出餐成功率、每份汤计分、两个逻辑角色的事件、动作和停滞统计，以及首个失败回合的轨迹。角色 0 不亲自出餐或配对回报为零都不会自动导致候选被删除；偏好策略可能有意追求不同目标。质量问题会留在候选清单，事件筛选不替代合作有效性检查。

## 事件筛选规则

`hsp_gpu/population_select.py` 读取已经完成的 GPU 评估文件，只进行统计处理，不模拟游戏或执行策略。

1. 只使用 `learned_stochastic` 中偏好角色 0 的事件。使用作者的 12 项事件：台面放置/拾取洋葱、盘子和汤，供给处拾取洋葱和盘子，有用取盘、从锅取汤、入锅和出餐。**不使用 stay、角色 1 的事件或任务回报作选择特征。**
2. 同一候选两个站位的每回合平均事件计数相加。每列除以所有候选该事件的最大值加 `0.001`，与作者代码一致；全零列得到零，不产生除零。
3. 随机选择首个候选，然后每次选取到**全部已选候选的 L1 距离之和最大**的候选。它不是最大化最近距离的算法。同分时按种子升序取第一个，已选候选不重复选取。
4. 作者脚本未固定首个选择点的随机种子；本轮明确使用 `selection_seed=0`，记录实际选择顺序，以便重现。完全相同的事件向量仍可能被选中，输出会列出重复组，不声称此算法保证所有队友行为唯一。

筛选前必须验证全部候选完成目标步数、训练配置一致、模型和元数据存在、真实模型 SHA-256 与评估来源一致、完整回合及有限值检查通过、逻辑角色归属正确。缺失或损坏候选会使筛选失败，不会悄悄缩小集合或以早期检查点替代。

## 队列、恢复与产物

工作目录为 `outputs/hsp_population_20261209/`，序列先运行种子 7，再运行 1–6、8–36。持久队列为 `scripts/run_hsp_population.py`，只负责调度；每个训练和评估仍通过 GPU 预算监控器。

| 文件 | 内容 |
| --- | --- |
| `frozen_config.json`、`base_config.json` | 队列协议及单组生效配置快照，防止恢复时混用设置 |
| `source_snapshot.json` | 启动队列时的代码文件哈希；后续作业启动前核对源码 |
| `status.json`、`progress.json`、`ledger.json` | 当前种子、阶段、步数、完成数量、估计剩余时间及尝试记录，以实际生成文件为准 |
| `seed_NNN/train_XXX/` | 单组日志、检查点、两个角色模型和完整训练结果 |
| `seed_NNN/eval_XXX/evaluation.json` | 冻结模型评估、行为统计、失败轨迹和模型来源 |
| `manifest.json` | 已完成训练和评估的候选清单；未完成者不冒充完成 |
| `selected/validated_candidates.json` | 全部候选的哈希、事件向量及质量标记 |
| `selected/selection.json` | 归一化、随机种子、选择顺序、选中种子与重复事件组 |
| `selected/selected_pool.json` | 18 个偏好角色的可加载模型路径、元数据路径、哈希和质量记录 |

同一目录有队列锁，禁止同时启动两条队列。失败时记录原因并停止；核对原因后可使用 `--retry-failed`，从最后一个通过来源、配置和校验值验证的检查点恢复到新的尝试目录。不能仅凭文件名或 `status=complete` 跳过验证。配置或代码改变时，需要审查后使用独立的新队列目录。

```bash
source scripts/hsp-env.sh

# 只验证协议，不启动 GPU
envs/hsp-gpu/bin/python -B scripts/run_hsp_population.py \
  outputs/hsp_population_20261209 \
  --config configs/hsp_population_counter_circuit.json --dry-run

# 仅在确认已有队列退出并核查失败原因后恢复；活动队列会拒绝重复运行
envs/hsp-gpu/bin/python -B scripts/run_hsp_population.py \
  outputs/hsp_population_20261209 \
  --config configs/hsp_population_counter_circuit.json --retry-failed
```

正式任务通过脱离交互终端的后台队列持续运行。训练 worker 绑定监控父进程的生命周期，监控消失则终止该 worker；监控约每 5 秒保存心跳和显存峰值。进程退出并不代表训练完成，只有完整结果和对应模型评估通过后才记入库。

所有代码、环境、缓存、模型和输出均在项目目录内。Git 仅同步代码、配置、依赖清单和说明；模型、数据、缓存和训练输出不提交。

## 2026-12-09 的执行优化修订

本队列在完成 7 组后采用了经过固定检查点验证的两步采样循环展开。网络、奖励、并行环境数、PPO、训练步数和共享预算均未改变。实测收益约 1–3%；验证范围和未采用的其他方案见 [训练速度核查](hsp-speed.md)。

原源码快照保留；实际启用的修订是 `outputs/hsp_population_20261209/source_revisions/rollout_unroll2_20261209.json`。后续恢复须使用带修订校验的入口，不能覆盖原快照来绕过检查：

```bash
source scripts/hsp-env.sh
# 仅在已有队列已退出、并核对停止原因后恢复；队列锁仍拒绝重复启动。
envs/hsp-gpu/bin/python -B scripts/run_hsp_population_revision.py \
  outputs/hsp_population_20261209 \
  --config configs/hsp_population_counter_circuit.json \
  --revision outputs/hsp_population_20261209/source_revisions/rollout_unroll2_20261209.json \
  --retry-failed
```

修订入口核对原协议和快照、新旧源码哈希及已通过的实测证据。已完成候选只复验，不重训；新的训练/评估尝试记录具体修订来源。
