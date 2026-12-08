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
