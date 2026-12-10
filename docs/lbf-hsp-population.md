# LBF HSP 队友集：正式训练与执行提速

本轮在单个 candidate 功能检查之后生成正式队友集。任务仍为 Jumanji GPU LBF：7×7 棋盘、2 个 agents、3 份 food、`force_coop=true`、100-step horizon。官方 HSP 仓库没有 LBF training pipeline；以下是 HSP Stage 1 的 LBF adaptation，不是作者原有 LBF 实验的复现。

## 1. 队友集协议

生成 **36 个 candidate–adaptive partner pairs**，构成为 4 种成功采集站位偏好 × 3 档 hidden weights × 3 个 training seeds，即 12 种 utility 各重复三次。各 candidate 使用独立初始化；具体 seed 与 candidate ID 的映射在 `configs/lbf_hsp_population.json` 和冻结的 `protocol.json` 中保存。

| 设置 | 本轮协议 |
| --- | --- |
| Collection-side preference | biased role 成功采集时位于 food 的 North、South、West 或 East。 |
| Hidden weight | 0.05、0.10、0.20。 |
| Task reward weight | biased role 与 adaptive role 均为 1；adaptive role 的 hidden weights 全为零。 |
| 每个 pair 的预算 | 请求 10,000,000 joint environment steps；完整 update 边界为 10,009,600 steps。 |
| PPO | 32 environments × 400 rollout；15 epochs；1 minibatch；其余沿用已验证的 HSP 设置。 |
| 最终 selection | 完整评估 36 个 candidates 后，按实际 event diversity 选择 18 个 biased policies。 |

一个 joint step 表示双方共同推进一次环境，不按 agent 数重复计算。每个 update 为 12,800 joint steps，因此每个 candidate 需要 782 个完整 updates。已有 leftmost candidate 只保留为独立 reference，不将其重新标记为 collection-side utility，也不将其算入新生成的 36 个 candidates。

Hidden event 只在 food 的 `newly_eaten` 状态成立、对应 agent 执行 LOAD 且位于相应相邻侧时触发。不能通过重复空 LOAD、移动、等待或重新接近已采集 food 获得 event reward。biased policy 的 training reward 是 shared task reward 加某一侧 event 的加权 reward；adaptive partner 只使用 shared task reward。不增加额外 dense shaping。

这里的偏好主要涉及执行习惯。12 种 utility 不等于 12 种已被证明不同的 decision strategies；36 个 policies 也不保证 36 种实际行为。任务目标、训练过程和行为结果应分别记录。

## 2. 保留 HSP 流程的提速方式

训练继续使用既有 `hsp_gpu.training.S1Trainer`，保留独立 actor/critic、role randomization、GAE、PPO clipping、Huber value loss、ValueNorm、Adam、gradient clipping 与 15 个 PPO epochs。LBF 仅提供固定维度的 observation、transition 和 collection-side event interface。

主要执行优化是 **单个持续运行的 GPU worker，串行训练所有 candidates**。environment、agent、trainer 和 JIT executable 复用，公共检查只运行一次；不同 candidates 之间不清空 compilation cache。每个 candidate 仍重新初始化参数、Adam state、ValueNorm、RNG 和 environment state，因此复用编译结果不表示复用前一个模型的训练状态。

所有 candidates 使用同一组四维 event features，hidden weights 放在动态 `RunnerState.weights` 中。不能在 trainer 已编译后只修改 Python 属性并假设编译函数会读到新值；新的 candidate 应在独立初始化后显式设置其 state weights。

既有单个 candidate 的日志表明，重复前置检查和首次 compilation 是值得优先消除的开销。新的正式队友集需保存实测 `speed.json`，区分 compilation、稳态 updates、检查与 evaluation。未经测量的节省不能写为已实现的 speedup，也不能为提速减少训练预算、PPO epochs 或更换 reward 定义。

`speed.json` 分别记录 `checks_seconds`、`cold_update_seconds`、`warm_update_seconds_median`，并以 `tests_once` 和 `same_input_state_and_metrics_exact` 记录执行方式及同输入验证结果。`estimated_training_only_total_seconds` 是依据已测 update timing 外推的训练部分估计，不包含 evaluation 和文件操作，不能作为整批任务的实测总耗时或加速倍数。

## 3. Evaluation 与 selection

每个 candidate 完成目标步数后，分别导出 biased policy 和共同训练的 adaptive partner，重新加载导出模型进行 frozen evaluation。默认保留五个 conditions：trained pair、candidate + NOOP、candidate + random、NOOP + adaptive partner、random + adaptive partner。两个 physical placements 分开记录，使用 matched initial boards；相同棋盘的重复评价不能当作独立 training seeds。

评价记录完整采集比例、mean food collected、native task return、双方 LOAD 与实际 collection events。`team_reward=mean(agent_rewards)`，完整采集三份 food 的 episode return 为 0.5。配对成绩属于两个 policies 的共同表现，不能将其直接归于 candidate 个体。NOOP 对照的零采集部分由 `force_coop` 的任务定义决定，需结合 random control、实际 events 和完整采集率解释。

用于 selection 的四维特征是 **biased role 实际成功采集时的 North / South / West / East event counts**。分别求两个 placements 的 per-episode means，再将两个均值相加。这些事件在全采集成功时仍可能有不同分布；仅使用各 food 的最终 collection counts 则会在全成功时趋于相同。

Selection 采用作者规则的 LBF 适配：每列除以该列最大值加 0.001，再从可复验的随机首个 candidate 开始，每次选择到全部已选 candidates 的 L1 距离之和最大的 candidate。task return 与 success rate 不加入 diversity metric。必须先完成全部候选的训练、导出与 evaluation；缺失或损坏结果不得静默跳过。

保留全部 36 个原始 candidates、低分结果和重复 event vectors。18 个被选中的 candidates 不是合作质量认证；即使 vectors 不同，也不能据此判断它们需要不同的应对策略。本轮不包括 HSP Stage 2 ego 或原作者与 MEP 结合的完整混合库。

## 4. 资源与产物

使用物理 GPU 2，沿用已登记的项目共享 cap 10,824 MiB；本 worker 申报预计 peak 1,536 MiB。已有暂停任务的实际占用与峰值预留继续计入共享预算。启动前检查 GPU UUID、剩余显存和 SSD 空间，运行中监测实际占用；不停止其他任务、不改用其他 GPU、不自动扩张预算。simulation、inference 和 training 在 GPU 上进行，统计和 HTML rendering 只读取保存的文件。

一个 candidate 的运行失败应记录原因并停止后续训练，不能将失败或未完成条目写入完成清单。恢复时需核验源码、配置、checkpoint 和已经完成模型的来源。所有代码、cache、temporary files、模型与训练输出位于项目目录；Git 仅提交代码、配置、依赖和报告，不提交模型、cache 或原始训练输出。

| 产物 | 内容 |
| --- | --- |
| `protocol.json` | 冻结的 population config、base config 与 source hashes。 |
| `tests.json`、`speed.json` | 公共验证与执行提速的实际记录。 |
| `manifest.json` | 已完成且有 evaluation 的 candidates、独立模型路径、哈希与质量记录。 |
| 每个 candidate 的目录 | metrics、checkpoint、两个 role 的 exports 与 frozen evaluation。 |
| `selection.json` | selected IDs、选择顺序、归一化 events、duplicate groups 与 selected pool。 |
| `reports/lbf-hsp-population/index.html` | 紫色中英双语报告；按实验逻辑组织，结果出现后填充。 |

启动入口为 `scripts/run_lbf_hsp_population.py`，有效参数以该脚本 `--help` 和配置为准。报告可以独立从保存的数据重建：

```bash
source scripts/lbf-env.sh
"$LBF_PYTHON" -B scripts/export_lbf_population_report.py \
  --run-dir outputs/lbf_hsp_population_20261210_v2 \
  --output reports/lbf-hsp-population/index.html
```

报告只展示完成清单中可读取的 frozen evaluation，不将尚未训练的 candidates 填成零分。四个章节分别说明目的、协议、实验观察和结论边界；不添加项目进度 dashboard。科学图使用 Matplotlib 生成独立 SVG，数值能够追溯到 manifest 和原始 evaluation。
