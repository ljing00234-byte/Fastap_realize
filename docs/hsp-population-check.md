# HSP 队友集的功能、贡献与 cross-play 评估报告

日期：2026-12-10。检查对象是 `outputs/hsp_population_20261209/selected/selected_pool.json` 中的 18 个 HSP S1 偏好队友（role 0）。它们从 36 个各训练 1,000 万次联合环境推进的候选中，按作者开源代码中的事件多样性规则选出。本轮保持模型参数不变，仅开展 evaluation。

**主要发现：**共同训练配对具备基本任务完成能力，但这一能力未能普遍迁移至其他协作伙伴。在相同 evaluation 预算下，共同训练配对的平均 task return 为 107.05，cross-play 为 8.15。此外，部分队友的个体贡献证据不足，部分训练过程在末期出现表现下降。以下分别报告这些现象及其证据范围。

**角色与术语。** role 0 是本轮选入队友集的 policy；role 1 是与它共同训练的协作 policy。policy 指根据 observation 决定动作的模型。ego 指后续需要单独训练的适应性 agent，本轮尚未训练。共同训练配对指同一次训练产生的 role 0 与 role 1；cross-play 指将不同训练配对中的 role 0 与 role 1 重新组合。文中的数字编号对应 training seed，不代表预先定义的策略类别。

stochastic action selection 指根据 policy 输出的动作概率进行采样；greedy action selection 指每步选择概率最大的动作；uniform random policy 指对六种动作等概率采样。checkpoint 指训练过程中保存的模型状态，convergence 指训练达到稳定状态，不能仅由预定步数完成来认定。

## 研究范围与评价指标

当前实现是依据作者开源代码完成的 **GPU port**，即将环境推进与模型计算适配到 GPU；它与作者原版的 CPU 环境及 PyTorch 实现存在差异。8 个并行环境与作者的 100 个不同，observation 采用 JaxMARL 原生的 26 通道表示；奖励采用已记录的开源代码设置。详细差异见 [模块说明](hsp-agent-training.md)。目前只有 S1 偏好队友集，没有 MEP 队友和 S2 ego，不能称为完整 HSP 流程。

本次 evaluation 分别考察模型运行是否正常、队友对共同任务的贡献，以及不同训练配对之间的合作兼容性。每个 episode 包含 400 个 step；至少送出一份汤记为该 episode 成功。task return 是 episode 内累计的共享任务得分，每送出一份汤增加 20 分，双方共享的得分只计一次。评价个体贡献需要考虑分工：供应食材、盘子或交接成品均可能帮助完成任务，不能仅依据个人送餐次数判定队友是否有效。

## 共同训练配对的表现与队友贡献

18 个模型及其 metadata 的 SHA-256 校验均通过。已有评估对每个模型在两个物理站位各运行 100 个 episode，分别比较 stochastic action selection、greedy action selection、以 uniform random policy 替代 role 0，以及以始终停留的 policy 替代 role 0。评估日志的 episode 完整性、有限输出、送餐事件与 task return 对应关系均通过检查。

采用 stochastic action selection 时，18 个共同训练配对组合合计 **3,574 / 3,600 个 episode 成功（99.28%）**。各共同训练配对的成功率为 95.5%–100%。这些结果表明共同训练的两个 policy 能够完成基本合作任务。配对成功率反映双方的共同表现，不能直接证明 role 0 的个体贡献或跨伙伴合作能力。

| 重点队友 | 检查结果 | 目前可以得出的结论 |
| --- | --- | --- |
| 12 | 共同训练配对平均 task return 63.8；以 uniform random policy 替代 role 0 后为 64.4；差值 −0.6，95% confidence interval [−3.2, 2.0] | 尚无明确证据表明该队友优于 uniform random policy 对照；该结果也不足以证明其对任务表现有负面影响。 |
| 10 | 站位 0：共同训练配对 56.8，原地停留对照 82.4；差值 −25.6，95% confidence interval [−29.2, −22.0]。站位 1：共同训练配对 62.2，停留对照 0 | 相对于停留对照的表现差异随站位变化，合并均值不能完整描述这种差异。 |
| 29、17 | 采用 stochastic action selection 时分别有 9/200、8/200 个零出餐的 episode | 共同训练配对仍有未完成送餐的 episode，需进一步分析失败后的恢复行为。 |
| 4、10、12、19、22、29、35 | 采用 greedy action selection 时，两个站位均未出餐 | 表现对动作选择方式敏感；stochastic action selection 下的功能结论不能直接推广到 greedy action selection。 |
| 7、21、36 | 采用 greedy action selection 时，一个站位未出餐 | 在所评估条件下，表现随物理站位变化。 |

confidence interval 用于表示估计的不确定范围；本报告通过按站位分层的 paired bootstrap 估计该范围，共进行 10,000 次重采样，并保留不同条件下同一 episode 的随机流对应关系。它只刻画固定模型的动作采样不确定性，没有涵盖 training seed 变化，也没有进行多重比较校正。在固定布局和初始状态下，greedy action selection 产生确定性的重复轨迹，因此不能将 100 次重复视为 100 个独立样本。

greedy action selection 下的失败不能单独用来判定 stochastic policy 是否达到 convergence。后续 ego 实验应固定并记录动作选择方式，以保证不同实验之间的比较具有一致含义。

## learning curve 与 reward 组成分析

18 个选中候选在最后 100 万 step 的日志都是连续的 313 次更新，每次包含 8 个完整 episode，共 2,504 个 episode；这里没有对缺失更新做插值。seed 7、8 的早期训练段不在 manifest（运行记录清单）指向的续训日志中，因此早期曲线仅代表已记录部分。

| 队友 | 700–800 万 step | 800–900 万 step | 900–1,000 万 step |
| --- | ---: | ---: | ---: |
| 10 | 85.53 | 86.15 | 71.09 |
| 12 | 74.86 | 74.62 | 72.56 |
| 29 | 115.18 | 101.18 | 73.35 |
| 35 | 137.92 | 121.48 | 109.03 |

表中为训练期间完整 episode 的平均 task return。seed 29、35 在最后三个统计窗口中的 task return 连续下降；seed 10 在最后五个 20 万 step 窗口中，从 82.3 降至 53.0。完成预定训练预算并不构成达到 convergence 的证据。这些数值来自训练过程中持续更新的 policy，不能替代固定参数下的 evaluation，也不是 confidence interval。

seed 12 的 reward 配置提供了进一步的解释线索：其 role 0 **下锅 −10、取汤 −10，共享任务 reward 系数 0**，同时保留原配置中的 dense reward shaping，即针对过程行为提供额外反馈。最后 100 万 step 中，它每个 step 的平均 hidden event reward 约为 −0.0002，dense shaping reward 约为 0.0071，共享任务 reward 分量为 0；policy entropy 约为 1.617（六动作均匀分布的 entropy 约为 1.792）。policy entropy 用于描述动作概率分布的不确定性。共享任务 reward 不直接进入 role 0 的训练目标，但 dense reward shaping 仍可能提供任务相关反馈。较高的 policy entropy 表明动作选择保留了较强的随机性。这些观察与贡献对照和 greedy action selection 的结果相符；要判断 reward 配置是否造成上述现象，仍需进行控制变量实验。

seed 29 呈现不同的变化模式：末期 task return、hidden event reward 和 dense shaping reward 都下降，不支持“hidden event reward 上升而 task return 下降”的解释。需要对中间 checkpoint 进行固定参数的 evaluation，以区分持续的性能下降、训练波动和配合方式变化。本轮统一使用训练结束时的 checkpoint，未根据评估结果重新选择模型。

## 失败 episode 的行为分析

以下内容依据保存的 trajectory，描述未完成任务的环节及可观察行为，不将这些描述直接视为根本原因。step 和 episode 索引均从 0 开始；站位指 role 0 的物理玩家编号。

| 案例 | 轨迹中实际发生的行为 | 未完成的任务环节及观察到的行为 |
| --- | --- | --- |
| seed 10，站位 0，stochastic action selection，episode 29 | role 0 放盘到台面 23 次、取回盘子 20 次；同一玩家位置出现 36 次相邻的取放交替。role 1 只完成两次入锅 | 盘子取放事件频繁，但未完成烹饪所需的入锅流程。 |
| seed 8，站位 1，stochastic action selection，episode 63 | role 1 在 step 145–399 期间持续拿着洋葱执行交互，255 个 step 没有产生有效事件；role 0 仍在取盘、放盘 | 入锅之后的取汤和送餐环节未完成，在该 episode 内未观察到恢复。 |
| seed 12，站位 1，stochastic action selection，episode 48 | role 1 已取出一份汤，但没有送餐；在位置 `[3,3]` 连续 219 个执行动作前的状态保持不动 | 失败发生在取汤之后的运输/交付环节。具体阻塞原因仍需进一步检查。 |
| seed 29，站位 1，stochastic action selection，episode 9 | role 0 已把汤放到台面，role 1 取走后又放回台面，最终没有 delivery | 已完成交接却没有完成最终送餐。 |
| seed 35，站位 0，greedy action selection，episode 0 | role 0 在 `[3,3]` 空手连续交互 400 个 step；两人均没有有效事件 | 在所评估的 400 个 step 内持续执行无效交互，未观察到恢复。 |

重复的过程事件不能直接代表任务完成。现有轨迹也不足以确定是否存在实现错误或 reward hacking（利用奖励机制获取得分而偏离任务目标）。台面事件未记录物体唯一标识，因此无法仅凭玩家位置确认每次取回的是否为同一物体。

## cross-play 结果

cross-play 矩阵的行是 18 个偏好队友，列是这 18 个队友各自共同训练的 role 1 policy。这些列对应既有的协作 policy，未单独训练新的 ego，也未验证其是否为 best response，即能够最大化与指定队友合作回报的响应 policy。每格评估两个站位、每站位 16 个 episode、每个 episode 包含 400 个 step；该评估规模用于初步定位问题。

评估首先重新运行全部 18 个对角组合，核对其逐 episode 的 task return 与旧评估同 evaluation seed、同站位的前 16 个 episode 一致，再运行其余 306 个组合。所有组合使用相同的逐站位、逐 episode 随机流，游戏推进和策略推理都在 GPU 2 上完成。统计与画图只处理已保存的数据。

**全部 324 个组合已完成，共 10,368 个 episode、4,147,200 次联合环境推进。18 个共同训练配对组合中每个 episode 的 task return 均与旧评估完全一致。**

| 同预算比较 | 共同训练配对（18 个组合） | cross-play（306 个组合） |
| --- | ---: | ---: |
| 平均 task return | 107.05 | 8.15 |
| 至少出一份汤的 episode 比例 | 99.31% | 16.54% |
| 32 个 episode 全部零出餐的组合数 | 0 | 221 |

cross-play 与共同训练配对的平均 task return 之比为 7.61%。221/306 个 cross-play 组合在本轮均未出餐，但有限样本中的零成功不代表理论上不可能合作。另有 7 个 cross-play 组合达到 32/32 成功，表明部分组合仍具有较好的兼容性。本报告采用“相对该列共同训练配对的 task return 保留率低于 80%，且下降至少 20 分”作为描述性筛查条件，共有 293 个 cross-play 组合满足该条件。该条件用于选择后续复测对象，不属于 statistical significance 或策略有效性的判定标准。

矩阵保留原始 task return、成功率和两个站位的分别结果。令矩阵为 C，按列的保留率 C[i,j]/C[j,j] 表示“协作 policy j 换队友后保留多少共同训练配对表现”；按行的保留率 C[i,j]/C[i,i] 表示“队友 i 换协作伙伴后保留多少自己的共同训练配对表现”。比值超过 1 时保留真实值。各格共享模型和随机流，不能把 306 格当作 306 个独立训练重复；本轮对角线复跑也不是新增独立样本。

以下案例均采用每组合 32 个 episode 的相同预算；结果用于描述性分析。

| 偏好队友 / 协作 policy | 两者各自共同训练配对的平均 task return | cross-play 结果 | 实际观察 |
| --- | --- | --- | --- |
| 7 / 4 | 96.25 / 72.5 | task return 0；0/32 成功 | 首个失败 episode 只有取盘、放盘，没有洋葱供应和下锅，分工缺少供料/烹饪环节。 |
| 13 / 7 | 178.75 / 96.25 | task return 0；0/32 成功 | 首个 episode 有洋葱和盘子供应，也有三次下锅，但 32 个 episode 中双方的取汤事件始终为 0。 |
| 13 / 14 | 178.75 / 145 | task return 10；16/32 成功 | 首个失败 episode 有洋葱和盘子供应，但另一方未取洋葱下锅。两个共同训练配对中的偏好队友都供应洋葱和盘子，仍需检查交接位置、时序等差异，暂不能直接认定为纯执行差异。 |
| 19 / 21 | 141.875 / 138.125 | task return 153.75；31/32 成功 | cross-play 后的均值更高，洋葱交接、下锅、出餐链完整；仍有一个零出餐的 episode。该案例说明 cross-play 的效果具有差异，需要同时保留表现改善的组合。 |

## 与研究 motivation 的关系

- **Motivation 1：区分决策差异和执行差异。** 共同训练配对与 cross-play 提供了响应不兼容的实例，但还需要排除低任务表现的 policy 的影响，并通过同一分工下的做法变化、共享伙伴训练等实验，才能区分这两类差异。
- **Motivation 2：trajectory distance 能否区分需要不同响应的队友。** 尚未完成。trajectory distance 指对交互轨迹差异的量化。必须使用同一个固定伙伴收集各队友的 trajectory，再比较 trajectory distance 与响应迁移损失；各自共同训练配对下的事件向量混入了伙伴差异，不能直接承担这个论证。
- **Motivation 3：两层必须嵌套。** 尚未完成。还需要相同训练预算的队友库/ego 对照和留出测试；本轮没有验证 NEST 自动生成效果。

本轮结果主要用于评价实验材料的可靠性。失败现象本身不能直接视为 NEST 设计合理性的证据。当前筛选规则追求事件多样性，没有保证每名队友都能提高任务成绩。后续若加入质量门槛，应将其设为独立实验条件，并分别报告筛选前后的结果，以保证结论对应明确的队友集。

本轮结论是：**共同训练配对具有基本任务完成能力，但部分队友的贡献证据不足，且表现受动作选择方式和协作伙伴变化影响。** cross-play 矩阵为 Motivation 1 提供了响应不兼容的实例，尚不足以证明决策差异与执行差异已经被可靠分开。建议下一步先对 7/4、13/7、13/14 及成功对照 19/21 增加 evaluation 的 episode 数量，复核交接细节；再比较 10、29、35 的中间 checkpoint，排除末期退化后设计共享伙伴训练。关于嵌套结构有效性的判断仍需独立的对照实验。

## 验证与资源

评估工具通过 6 项在 CPU 上运行的数据校验与统计逻辑测试，覆盖损坏数据拒绝、随机流核对、共享奖励不重复计数、完整 episode 和行列归一化方向。实际 GPU 评估所有 episode 均完整结束、输出有限，送餐事件与 task return 一致，模型/输入/源码 SHA-256 已记录。全矩阵评估约 295 秒；2026-12-10 11:06:53（UTC+8）完成。受监控的评估进程显存峰值 **726 MiB**，项目进程合计实测峰值 **2,558 MiB**，沿用共享预算 **10,824 MiB**；暂停的 TrajeDi 任务及其预留仍保留。本轮没有新增训练，也没有修改训练模型。

## 数据与复验

- 原始模型及评估：`outputs/hsp_population_20261209/`。
- 贡献、行为与 confidence interval：`outputs/hsp_teammate_check_20261210/behavior_audit.json`。
- 每名队友的汇总：`outputs/hsp_teammate_check_20261210/behavior_summary.csv`。
- 训练末期及奖励分量：`outputs/hsp_teammate_check_20261210/training_audit.json`。
- cross-play 逐格数据、协议与监控：`outputs/hsp_teammate_check_20261210/crossplay/`。
- cross-play 汇总：`outputs/hsp_teammate_check_20261210/crossplay_summary.json`。
- 图片：同目录的 `contribution.png`、`crossplay.png`、`crossplay_placements.png`、`training_windows.png`。

```bash
source scripts/hsp-env.sh
envs/hsp-gpu/bin/python -B scripts/audit_hsp_teammates.py \
  --pool outputs/hsp_population_20261209/selected/selected_pool.json \
  --output outputs/hsp_teammate_check_20261210
envs/hsp-gpu/bin/python -B scripts/audit_hsp_training.py

# 新 GPU 评估必须用新目录；启动器会重新核对 GPU 2 的共享预算。
envs/hsp-gpu/bin/python -B scripts/evaluate_hsp_crossplay.py \
  outputs/hsp_crossplay_recheck --episodes-per-placement 16 --seed 1

# 从本轮已完成的数据复验统计并画图，不运行游戏、不启动 GPU。
envs/hsp-gpu/bin/python -B scripts/report_hsp_checks.py \
  outputs/hsp_teammate_check_20261210
```

模型、评估数据和图片保存在项目输出目录，不提交 Git；复验代码和本说明同步至同名项目仓库。
