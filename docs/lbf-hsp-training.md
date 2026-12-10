# LBF 的 HSP Stage 1 接口与训练说明

本模块用于训练第一个 LBF biased teammate，并与共同训练的 adaptive partner 检查合作采集功能。两个 role 使用独立的 actor 与 critic，每个 episode 可以交换物理位置。biased teammate 指逻辑 role 0，adaptive partner 指逻辑 role 1；role 不等于固定的物理 agent 编号。

官方 HSP 仓库没有 LBF environment 或对应的训练配置。因此，本模块是 **HSP Stage 1 的 LBF adaptation**，不是原作者 LBF 实验的复现。训练核心复用项目已有的 HSP GPU port；LBF 的 observation、collection event 和 hidden preference 通过独立接口接入。一个 candidate 的功能检查不能证明队友库的 diversity，也不能证明 NEST 的研究动机。

## 1. 模块边界与调用接口

| 模块 | 职责与主要接口 | 明确排除的依赖 |
| --- | --- | --- |
| `lbf_gpu/environment.py` | `LBFEnvironment.reset`、`observe`、`step`、`step_and_reset`；提供原生 Jumanji game dynamics、observation、reward 与 episode flags。 | 不包含 policy、reward shaping、optimizer 或文件操作。 |
| `lbf_gpu/agents.py` | `LBFAgent.init`、`policy`、`value`、`act`、`evaluate_actions`；参数由调用方持有。 | 不导入 environment、trainer、optimizer 或 checkpoint。 |
| `lbf_gpu/inputs.py` | `role_order` 转换物理位置与逻辑 role；`policy_inputs` 生成 actor 与 own-first centralized critic 输入。 | 不导入具体 environment 或 learner。 |
| `lbf_gpu/rewards.py` | `collection_features` 提取一次性 collection event；`compute_rewards` 将 event、task reward 和 hidden weights 组合。 | 不修改 game state，不选择 action，不更新 policy。 |
| `lbf_gpu/training.py` | `HSPEnvironmentAdapter` 将干净的 LBF 接口转换为既有 rollout 接口；`LBFS1Trainer` 继承 `hsp_gpu.training.S1Trainer`。 | 不复制或另写 PPO 数学实现。 |
| `lbf_gpu/checkpoints.py` | `save_checkpoint`、`load_checkpoint` 保存或恢复完整训练状态；`export_agent`、`load_agent` 提供独立模型导出与加载。 | 不导入 environment 或 trainer。 |
| `lbf_gpu/evaluation.py` | `build_evaluator(env, agent)` 返回接受 `(parameters, seed)` 的 callable；`evaluate_pair` 提供一次性调用。 | 不进行 gradient update，不使用 hidden reward。 |

完整 checkpoint 包含两个 role 的参数、optimizer state、ValueNorm、RNG、rollout state 和计数器。独立 agent export 只保存 actor/critic 参数、结构信息、role、provenance 及 value normalization 信息，不包含 optimizer。读取时检查 payload checksum、配置和数组结构；两个 role 均保留，避免只保存 candidate 后无法复验训练配对。

## 2. 保留的 HSP 训练流程

依据用户要求，本次不另行设计重要训练流程。`LBFS1Trainer` 直接复用 `hsp_gpu.training.S1Trainer` 的 rollout、role randomization、GAE、PPO clipping、entropy regularization、ValueNorm、Huber value loss、value clipping、Adam 和 gradient clipping。

`S1Trainer` 仅增加可注入的 `reward_fn` 和 `reward_event_count`。默认仍使用原 Overcooked reward function 和 13 个 event；LBF 调用显式提供自己的函数和 1 个 event。这使原 Overcooked 调用的默认语义保持不变。数值验证仍应以对应单元测试和实际运行记录为准，不能仅凭接口设计宣称训练正确。

LBF actor 使用长度 15 的原生 vector observation；critic 使用 own view 与 partner view 拼接后的长度 30 输入。模型采用官方 `third_party/HSP/hsp/algorithms/utils/mlp.py` 中 `MLPBase/MLPLayer` 的 vector-input 路径结构：输入 Feature LayerNorm，然后两层 64 单元的 Dense、ReLU、LayerNorm。两层对应官方默认 `layer_N=1` 的初始层与一个附加层。模型为 JAX/Flax port，保留 orthogonal initialization；不是 PyTorch 权重加载器，也不声称跨框架 bitwise equivalence。

训练和正式 evaluation 都从全部 6 个 action 中进行 stochastic categorical sampling，不启用 action mask。边界移动、碰撞和不足以采集的 LOAD 由原生 game dynamics 处理。agent API 仍支持显式 action mask，便于独立使用，但本轮不通过 action mask 改变训练探索空间。

原生 environment 分别提供 `terminated` 与 `truncated`，也保留真实的 final transition。HSP adapter 将两者合并为 episode end，并沿用现有 HSP 的 terminal GAE convention：达到 100-step horizon 时也停止 bootstrap。它不会从 auto-reset 后的新棋盘计算上一回合的 bootstrap。这个选择属于保留既有 learner 的语义；如以后改变 timeout convention，应作为新的明确实验设置记录。

## 3. LBF 设置与 hidden utility

| 项目 | 本轮设置 |
| --- | --- |
| Game engine | Jumanji 1.1.0；game simulation、policy inference 和训练均在 GPU 上执行。 |
| 棋盘与实体 | 7×7；2 个 agent；3 个 food；full observation，`fov=7`。 |
| Level 与合作条件 | agent level 由原生 generator 采样，最大值为 2；`force_coop=true`，本设置需要双方合作 LOAD。 |
| Episode horizon | 100 个 joint environment steps。 |
| Native reward | 保留原生 per-agent reward；`team_reward` 为双方 reward 的 mean。全部 3 个 food 采集完成后的累计 team return 为 0.5。 |
| Dense shaping | 无额外 distance、LOAD、potential-based 或 heuristic shaping；adapter 的 dense reward 为零。 |

本轮只设置一个温和的 hidden preference：episode 初始位置最靠左的 food 被成功采集时，biased role 额外获得 0.05。位置按 column、row 排序，仍相同时使用原生顺序。该 event 只在 food 从未采集变为已采集时触发一次，重复 LOAD 不产生额外 hidden reward。

两个 role 的 training reward 为：

```text
biased reward  = 1.0 × team task reward + 0.05 × initial-leftmost collection event
adaptive reward = 1.0 × team task reward
```

这是项目定义的 LBF utility，不是官方 HSP 的 LBF 参数。该 preference 可能改变 collection order，但其行为效果需要由轨迹验证。不能仅根据权重非零就声称学到了新的 strategy，或据此推断 population diversity。

## 4. 功能 pilot 的预算与启动

有效配置保存在 `configs/lbf_hsp_first_teammate.json`。本轮是一个训练 seed 下的单个 biased/adaptive pair，配置预算为 2M joint environment steps；joint step 表示两个 agent 共同推进一次 game，不将其重复计为两步。实际步数受完整 PPO update 边界影响，以输出计数器为准。

| 参数 | 本轮 pilot | 官方 Overcooked Stage 1 参考 |
| --- | --- | --- |
| Parallel environments | 32 | 100 |
| Rollout length | 400 | 400 |
| PPO epochs | 15 | 15 |
| Minibatches | 1 | 1 |
| Actor / critic learning rate | 0.0005 / 0.0005 | 保留既有 HSP port 默认值 |
| Adam epsilon | 0.00001 | 保留既有 HSP port 默认值 |
| Gamma / GAE lambda | 0.99 / 0.95 | 保留既有 HSP port 默认值 |
| PPO clip / entropy coefficient | 0.2 / 0.01 | 保留既有 HSP port 默认值 |
| Value coefficient / gradient norm limit | 1.0 / 10.0 | 保留既有 HSP port 默认值 |
| ValueNorm / Huber loss / value clipping | 均启用；Huber delta 为 10 | 保留既有 HSP port 默认值 |
| Total steps per pair | 配置 2M | `random3.sh` 为 10M |

32 个 parallel environments 用于适应项目共享 GPU memory budget；因此每次 update 的样本数为 12,800，与官方 40,000 不同。2M 是本次功能 pilot 的预算，不是官方 LBF 步数或 convergence 判据。以上规模差异必须在比较结果时保留。

在项目根目录启动，并选择未使用过的输出目录：

```bash
source scripts/lbf-env.sh
"$LBF_PYTHON" scripts/run_lbf_hsp.py outputs/lbf_hsp_first_teammate_001
```

环境脚本将 cache、temporary files 和运行输出指向项目 SSD 路径。launcher 在启动前检查磁盘、物理 GPU 2 的 UUID 和剩余显存，并通过 monitor 执行任务。本轮 worker 的预计 peak 为 1,536 MiB，必须同时满足已记录的项目共享 cap 10,824 MiB，以及已有任务的实际占用与保留预算。共享 cap 不因新增 worker 自动增加，也不得停止其他任务腾出资源。运行结束后应报告实测 peak，而不是仅报告 allocator limit。

## 5. Evaluation 与输出解释

`metrics.jsonl` 记录 training steps、learning metrics 与运行时间；checkpoint 和独立 export 保存两个 role；final evaluation 使用冻结参数，从未用于训练的 reset seed 生成棋盘，覆盖 candidate 的两个物理位置。默认每个位置 64 个 episode，每个条件共 128 个 episode，五种条件如下。

| 条件名称 | 实际配对 | 检验对象 |
| --- | --- | --- |
| `trained_pair` | biased candidate + adaptive partner | 共同训练配对能否完成合作采集。 |
| `candidate_with_noop` | candidate + NOOP | candidate 在缺少对方行动时的 task performance。 |
| `candidate_with_random` | candidate + random policy | candidate 对未协同训练动作的配合表现。 |
| `adaptive_with_noop` | NOOP + adaptive partner | 移除 candidate 的行动后，采集结果如何变化。 |
| `adaptive_with_random` | random policy + adaptive partner | 将 candidate 替换为 random policy 后，采集结果如何变化。 |

不同条件使用相同 initial boards；两个物理位置也使用匹配的 board IDs。它们是 matched evaluation trials，不是多个独立 training seeds。random policy 同样从全部 6 个 action 中采样。

主要指标是实际采集 food 数、至少采集一个 food 的 episode 比例、全部 3 个 food 采集完成的 success rate，以及未经 hidden reward 修改的 team return。另记录 collection event 是否同时伴随双方 LOAD、各物理位置的结果和逐回合数据。完整采集的判据是 food 状态，而不是要求 team return 达到 1。

配对成绩属于两个 policy 的共同表现。NOOP 和 random replacement controls 可以提供合作贡献的证据，但有限评价不能证明普遍的 unseen-partner generalization。训练完成不等于 convergence；一个 pair 成功也不等于生成了有效的 HSP population。本文件只说明实现与评价协议，具体观察应填入后续中英双语 HTML 报告，并与原始运行数据对应。

## 6. 单个 candidate 的正式续训

根据本轮确认的范围，正式训练仅将已有 seed 7 candidate 继续训练到累计 10M steps，不启动 population generation。起点是功能 pilot 的完整 checkpoint，累计 2,009,600 steps；恢复时保留两个 role 的参数、optimizer state、ValueNorm、RNG 和环境 state。reward、模型结构和 PPO 配置保持不变。

```bash
source scripts/lbf-env.sh
"$LBF_PYTHON" scripts/run_lbf_hsp.py outputs/lbf_hsp_single_formal_20261210 \
  --resume outputs/lbf_hsp_first_20261210_v2/checkpoint_final.msgpack \
  --target-steps 10000000
```

每个 PPO update 推进 32 × 400 = 12,800 joint steps，因而 10M 目标向上取整至 **10,009,600 steps**。从 pilot checkpoint 继续时，新增 **8,000,000 steps，即 625 个 updates**。这些是执行预算，不表示尚未运行的结果已经完成。

checkpoint 的原配置保留原值，以便执行严格兼容性校验。实际 requested/effective target、resume checkpoint 路径及 payload/metadata SHA-256 单独写入 `protocol.execution`；`runtime` 记录本次恢复时的 steps 和 update count。不要把原配置中的 2M pilot 预算误读为这次执行的目标。

正式续训的 HTML 使用独立目录，保留已有 pilot 报告：

```bash
source scripts/lbf-env.sh
"$LBF_PYTHON" -B scripts/export_lbf_hsp_report.py \
  --run-dir outputs/lbf_hsp_single_formal_20261210 \
  --output reports/lbf-hsp-formal/index.html
```

该报告的 learning curves 只覆盖本次续训阶段，横轴仍为累计 joint environment steps。`evaluation_initial.json` 应表述为累计 2,009,600 steps 时的续训前 reference，不能称为未训练 policy；`parameter_changed` 相对于恢复时的参数计算。`training_elapsed_seconds` 包含本次续训中的 checkpoint 和 evaluation，但不包含此前 pilot 的耗时及本次前置检查，因此不是累计 10M steps 的总训练耗时。继续同一个 seed 也不构成新的独立 training repeat。
