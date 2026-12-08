# NEST 动机实验一

在 JaxMARL 原版 Overcooked Counter Circuit 上构建 16 个脚本队友，训练 16 个专门伙伴和 4 个共享伙伴，再生成 16×20 交叉配对矩阵。当前实现是诊断预实验，不包含实验三的循环 ego。

- [实验方案](../docs/nest-motivation-plan.md)
- [紫色中英双语 HTML 骨架](../reports/nest-motivation/index.html)
- [结果格式与导出](../reports/nest-motivation/README.md)

## 环境

全部文件、依赖和缓存位于项目 SSD。以下命令在仓库根目录执行，Python 3.12 环境与原来的 EPyMARL 环境隔离。

```bash
source scripts/nest-env.sh
pwd -P
df -h .
.cache/epymarl/bootstrap/bin/uv venv --python /usr/bin/python3 envs/nest
.cache/epymarl/bootstrap/bin/uv pip install --python envs/nest/bin/python -r requirements-nest-lock.txt
```

`requirements-nest.txt` 列出直接依赖与固定的 JaxMARL 提交，`requirements-nest-lock.txt` 记录本次安装的完整版本。新安装前核对 `/usr/bin/python3` 的版本；若不是 3.12，应使用项目内的 Python 3.12，不能覆盖现有环境。

## 运行次序

所有 GPU 命令都通过同一个监控入口。监控器重新检查物理 GPU 2、UUID、现有项目任务和共享预算，记录实际峰值。JAX 分配器另外保留 CUDA 上下文余量，但分配器设置不能替代外部监测。

```bash
source scripts/nest-env.sh

# 1. 验证 JAX 实际使用 GPU，并推进真实环境。
python3 -B scripts/run_nest_experiment1.py outputs/nest_probe --action probe --expected-peak-mib 3072

# 2. 每格 8 个配对开局，要求全部得到正的原始任务回报。
python3 -B scripts/run_nest_experiment1.py outputs/nest_grid --action validate --expected-peak-mib 4096 --episodes 8

# 3. 运行 PPO 数值与脚本死锁回归检查。
python3 -B scripts/run_nest_experiment1.py outputs/nest_checks --action test --expected-peak-mib 4096

# 4. 首轮独立种子。先另选目录做短跑测速，再确定下面的正式预算。
python3 -B scripts/run_nest_experiment1.py outputs/nest_cc_seed7 --action train \
  --script-validation outputs/nest_grid/grid_validation.json \
  --seed 7 --num-envs 128 --steps-per-partner 10000000 \
  --eval-episodes 100 --expected-peak-mib 8192
```

首轮为单种子预实验。1,000 万步只是每个伙伴的初始预算，完成预算不等于已收敛；需要结合原始任务回报、有效性和学习曲线判断。`--smoke` 仅用于短流程验证，不能替代脚本可解性验证或正式训练。`--partners 0,16` 可先检查一个专门伙伴和一个共享伙伴，未训练的矩阵列保持缺失。

共享伙伴 16–19 分别对应 S1–S4，只在本策略的 V1–V3 上训练，V4 用于评测。专门伙伴 0–15 分别对应全部 16 个脚本，包括诊断所需的 S4/V4。这不改变后续 ego 的留出边界。

## 恢复与结果

中断后使用同一配置加 `--resume`。代码、依赖版本、脚本和算法配置必须与保存记录相符；不能在恢复时悄悄扩大训练预算或更换脚本。`--evaluate-only` 可重新评测已有检查点。状态包括参数、优化器、环境、随机数和回合累计回报。

每个运行目录保存：

- `launches/*/monitor.json`：每次启动的设备快照、预算、进程及采样峰值。
- `config.json`、`status.json`：代码指纹、依赖、配置和进度。
- `partners/*/metrics.jsonl`、`runner.msgpack`、`policy.msgpack`：训练指标与检查点。
- `partners/*/evaluation.json`：逐回合稀疏回报与标准误。
- `crossplay.json`：原始／归一化矩阵和单种子、未验证收敛等元数据。
- `report/index.html`：训练或评测完成后自动导出的中英双语汇报页。

也可以在训练过程中按已完成的伙伴列手动更新页面：

```bash
python3 -B reports/nest-motivation/export_results.py outputs/nest_cc_seed7/crossplay.json \
  --output-dir outputs/nest_cc_seed7/report
```

缺失数据和无效归一化值为 `null`，真实零回报为 `0`；页面保留二者区别。所有权重、数据、日志和填入真实结果的页面都在 Git 忽略的 `outputs/` 内，仓库仅保存代码、方案、依赖清单和空白模板。

## 失败诊断与多种子复核

新训练同时记录双方的塑形奖励、学习率，并在 `partners/<name>/validation.jsonl` 追加每个检查点的训练内评测结果。`--retain-policy-checkpoints` 另外保留各检查点策略，避免覆盖历史证据。`--entropy-coefficient` 可显式控制探索正则。原有日志中 `episode_mean_return` 汇总一个日志窗口，而熵与塑形奖励和等字段仅描述窗口最后一次更新，不能混作同一时间尺度。

行为诊断读取冻结策略，仅对该伙伴的训练格子做评测；默认还运行全部 16 格的 STAY 和均匀随机基线。使用原始稀疏任务回报，分别记录双方入锅、取盘、取汤、送餐、动作、位置和持物。移动没有位移可能是转向或接触墙面；交互未改变持物也不必然无效。

```bash
source scripts/nest-env.sh
python3 -B scripts/run_nest_experiment1.py outputs/nest_behavior_diagnosis \
  --action diagnose --source-run outputs/<existing-run> \
  --partners 1,2,3,13,15,16 --episodes 32 --expected-peak-mib 3072
```

诊断阶段在种子 7 上校准，独立种子 17、27 使用冻结后的相同配置。候选配置把每伙伴预算增至 3,000 万步，保持 128 个并行环境、128 步 rollout、熵系数 0.01；塑形在预算前半段线性归零，学习率按完整预算退火。预算改变同时放慢两种退火，不能把改善单独归因于更多步数或某一个退火项。共享伙伴的 V4 不参与配置选择。

预先固定的**经验稳定性检查**要求每个训练格子满足：最后三个零塑形检查点均达到手写可行伙伴回报的 80%，三点极差不大于 `max(20, 0.1 × 三点均值)`，并通过独立评测种子的同一回报门槛。零回报平台判失败。专门伙伴还要达到本行已评估候选伙伴最佳回报的 80%，才可作为归一化分母。该门槛只用于筛除明显失效的经验响应，不证明最优响应或 NEST 的策略划分；学习率下降也可能产生平台，需保留学习率与后续改进空间的记录。

下面的离线汇总拒绝混合不同训练配置，按训练种子计算标准误，并先在每个种子内验证分母与归一化。任一种子缺失或无效时保留缺失，不用另一个种子补齐。另输出仅含独立复核种子的报告。

```bash
source scripts/nest-env.sh
python3 -B -m nest_motivation.analyze_training \
  --runs outputs/<seed7-run> outputs/<seed17-run> outputs/<seed27-run> \
  --script-validation outputs/<grid-validation>/grid_validation.json \
  --output-dir outputs/nest_multiseed_summary
python3 -B reports/nest-motivation/export_results.py \
  outputs/nest_multiseed_summary/report-results.json \
  --output-dir outputs/nest_multiseed_summary/report
envs/nest/bin/python -B -m nest_motivation.plot_training \
  --runs outputs/<original-run> outputs/<seed7-run> outputs/<seed17-run> outputs/<seed27-run> \
  --output-dir outputs/nest_multiseed_summary/curves
```

曲线图同时导出 PNG／PDF：训练回报与冻结检查点评测点一张，动作熵与塑形系数一张。图中标明种子、预算和记录完整度，原运行缺少的历史检查点不补造。
