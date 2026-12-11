# LBF：HSP cross-play 与 ego 训练

本轮使用已经完成的 LBF HSP Stage 1 population。36 个 candidate–adaptive partner pairs 各完成 10,009,600 joint environment steps，随后按 collection-side event vectors 选出 18 个 biased candidates。本轮先检查这 18 个 candidates 与对应 adaptive partners 交换配对后的合作表现，再训练一个共享的 recurrent ego。

这是既有 HSP GPU port 的 LBF adaptation。官方 HSP 仓库没有 LBF training pipeline；本轮也未加入官方完整 Stage 2 pool 中的 18 个 MEP policies，因此应称为 **biased18-only ego 实验**，不能表述为完整官方 HSP reproduction。

## 1. Cross-play：检查已生成 policies 的配对兼容性

矩阵的行是 18 个 selected biased candidates，列是这 18 个 candidates 各自共同训练的 adaptive partners。对全部 18×18 个有向配对进行 frozen evaluation：每个 physical placement 使用 64 个 episodes，两种 placements 合计每格 128 个 episodes，共 41,472 个 episodes。

各格使用相同的 evaluation seed 与 episode-key 规则，便于比较相同初始棋盘下的配合表现。两种 placements 分别报告，并保留逐 episode 记录。这里共享的初始棋盘、policy 和随机流不构成独立 training-seed 重复。

对角线 18 格是 co-trained pairs，非对角线 306 格是交换配对。记录 native task return、完整采集率和 mean food collected。对角线与非对角线的差异描述当前 policies 的兼容性；它不能单独说明某个 candidate 缺乏能力，更不能单独证明两种 decision strategies 的存在。Cross-play 中使用的是 Stage 1 adaptive partners，不是本轮新训练的 ego。

非对角线另按 frozen protocol 中的 `preferred_side` 分为两组：行 candidate 与列 adaptive partner 原共同训练的 candidate 具有相同站位偏好，或具有不同站位偏好。该分组只反映候选的设定 utility，不表示 adaptive partner 自身具有该 hidden utility，也不把 side 标签当作 decision strategy。分组统计从保存的逐格指标直接汇总；每格 episode 数相同，因此逐格均值的平均与相应 pooled episode mean 一致。

LBF 为 7×7 棋盘、2 个 agents、3 份 food、`force_coop=true`、100-step horizon。Shared task reward 使用双方 native rewards 的均值，完整采集时 episode task return 为 0.5；joint step 仅按一次环境推进计数，不再乘以 agent 数量。

## 2. Ego：保持既有 HSP 核心训练流程

| 设置 | 本轮协议 |
| --- | --- |
| Training partners | Selection 固定的 18 个 biased policies；参数始终冻结，不按 cross-play 成绩再次筛选。 |
| Ego training budget | 100,000,000 joint environment steps；这是官方 Counter Circuit Stage 2 发布脚本及既有 ego 配置的预算。 |
| PPO batch | 8 environments × 400 rollout steps；15 PPO epochs；1 minibatch。 |
| Recurrent policy | Vector MLP encoder、单层 GRU、独立 actor/critic；recurrent chunk length 为 10。 |
| Partner assignment | 每个 episode 开始时 uniform sampling；partner 与 physical placement 在 episode 内保持不变。 |
| Reward | Ego 只优化 native shared task reward；不加入 candidate hidden utility 或额外 dense shaping。 |
| Actor input | LBF 的本地 vector observation；不接收 partner policy ID。 |
| Critic input | Ego observation、ego ID、partner observation、partner ID。 |
| Optimization | 沿用现有 GAE、PPO clipping、Huber value loss、ValueNorm、Adam、gradient clipping 与学习率。 |

官方 `third_party/HSP/hsp/scripts/hsp/s2/random3.sh` 使用 300 environments、400-step rollout、15 epochs 和 100M steps；其 prioritized-sampling flags 默认未开启。本轮沿用既有 GPU ego 配置的 8 environments。较小 batch 改变了每个 environment step 对应的更新频率，这一差异必须随结果报告。不得在本轮额外加入 self-play 或 prioritized sampling，并将其称为仅修改环境接口。

本轮优先复用 JIT 与已加载的 frozen partner parameters，减少重复检查和文件操作。执行提速不以减少 PPO epochs、训练步数或改写 reward 为代价。首次 compilation、warm updates、evaluation 和完整 wall time 分别记录，未经实测的估计不写成 speedup。

## 3. Evaluation、完整性与解释边界

Ego 完成目标训练后，重新加载导出模型并与全部 36 个 biased candidates 配对。结果分为 selected18 和未入选18 两组：前者检验与训练 partner pool 的合作表现；后者检验与未用于 ego 训练的 policies 的合作表现。未入选 policies 仍来自相同 collection-side utilities，不能据此声称已验证全新策略的 generalization。

每个 candidate 使用两个 physical placements 各 64 个 episodes。记录 per-placement 与逐 episode 结果，保留失败案例；不把缺少的 evaluation 填成零分。Episode 早结束后使用 absorbing/active-mask 处理，禁止累计自动重置后的下一局回报。训练中 RNN state 通过 done mask 重置，partner assignment 仅在 episode 边界更新。

关键验证包括：frozen partner parameters 不变；actor 输入不包含 policy ID；物理位置交换与 logical roles 一致；checkpoint roundtrip、导出模型 roundtrip 及恢复后的下一次 update replay 保持一致；数值计算在受监测 GPU 上执行。LBF 的完整采集判据需适配，不能沿用 Overcooked 的 return≥20 成功阈值。

Cross-play 可以显示当前队友集是否存在合作兼容性差异；一个共享 ego 的 evaluation 可以显示该 policy 对此队友集的适应程度。两项结果均不等价于 NEST motivation 的完整验证，也不能将训练结束等同于 convergence。后续仍需多 training seeds、行为诊断和针对 decision/execution 差异的受控比较。

## 4. 资源与结果报告

只使用物理 GPU 2，并沿用项目记录的共享显存预算；已有任务占用与预留均计入预算。Cross-play 与 ego 通过受监测的 launcher 执行，启动前重新核查设备 UUID、剩余显存与项目 SSD 空间。所有代码、环境、cache、临时文件、模型及输出均保存在本项目目录内。

| 产物 | 内容 |
| --- | --- |
| `outputs/lbf_hsp_crossplay_20261211/` | Frozen population/protocol、逐格结果、cross-play matrices 和运行记录。 |
| `outputs/lbf_hsp_ego_20261211/protocol.json` | Ego configuration、training partners、evaluation partners 与来源。 |
| `metrics.jsonl` | 保存的 training metrics；learning curve 只使用这些实测值。 |
| `validation.json` | Checkpoint/export roundtrip、frozen parameters 与 replay 验证。 |
| `evaluation.json` | 完成后保存的 frozen ego evaluation；不存在时报告保留待填位置。 |
| `reports/lbf-hsp-ego/index.html` | 紫色中英双语报告，按目的、协议、cross-play 和 ego 结果四部分组织。 |

报告只读取保存的文件，不导入 ML framework、执行 policy、启动训练或重新选择模型。可独立重建：

```bash
source scripts/lbf-env.sh
"$LBF_PYTHON" -B scripts/export_lbf_ego_report.py \
  --run-dir outputs/lbf_hsp_ego_20261211 \
  --crossplay-dir outputs/lbf_hsp_crossplay_20261211 \
  --output reports/lbf-hsp-ego/index.html
```

代码、配置、报告和依赖清单同步至 Git；模型、cache、原始训练输出及凭据不提交。
