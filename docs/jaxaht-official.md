# JaxAHT 官方实现：Counter Circuit 实验环境

更新：2026-12-09。此文档替换新实验的环境准备步骤；旧自实现的模型和结果保留用于后续比较。

## 实现来源与环境

- 使用 [LARG/jax-aht](https://github.com/LARG/jax-aht/tree/87a9e44b9b4c24167905b462f7bf0e3fc554346b)，固定提交 `87a9e44b9b4c24167905b462f7bf0e3fc554346b`。这是 JaxAHT 基准框架中的 BRDiv、TrajeDi 官方实现，不表述为两篇原论文作者仓库的逐字复现。
- 独立环境 `envs/jaxaht`：Python 3.11.13、JAX/JAXlib 0.5.3、Flax 0.10.2、JaxMARL 0.0.7。版本记录于 `requirements-jaxaht-lock.txt`，源码在 `third_party/JaxAHT`，启动时校验提交与未修改状态。
- 所有依赖、缓存、临时文件、模型和输出都留在项目目录。安装前执行 `source scripts/jaxaht-env.sh`；安装脚本为 `bash scripts/setup-jaxaht.sh`，使用项目已有的 `.cache/epymarl/bootstrap/bin/uv`。
- 仅使用物理 GPU 2，UUID `GPU-f18c4a59-a337-be2f-1db0-ee7d39dd2efd`。设置 `XLA_PYTHON_CLIENT_PREALLOCATE=false`，由现有监控器检查显存并绑定 UUID。项目累计预算沿用 `outputs/gpu2_budget.json`，本次为 **10,824 MiB**；不会按每次启动的空闲显存重新扩大。
- 跳过官方需要约 20 GB 的全算法冒烟测试。替代检查为官方设备/线性代数验证、8 个并行 Counter Circuit 回合，以及本实验实际使用的五条训练路径的短程检查。环境模拟、策略计算与梯度更新均在 GPU。
- 官方 PPO 的 `jax.debug.callback` 需要 CPU 后端打印进度，因此 JaxAHT 启动器使用 `JAX_PLATFORMS=cuda,cpu`，并强制默认训练设备为唯一可见的 GPU 2。CPU 仅承担 Python 调度、文件读写和日志回调，不作为环境模拟或训练的替代设备；CUDA 不可用时直接失败。

## 实验配置

从上游 Counter Circuit 的任务专用调参配置读取，不沿用旧实现的 PPO 或奖励设置。用户要求把队友数从上游默认 5 改成 8，并先使用一个种子（7）；三个独立 ego 也从默认 3 个训练种子改成 1 个。禁用 W&B、内置 held-out 基准和 BRDiv 自带 ego 训练，后续按统一 PPO 单独训练。

| 阶段 | 队友数 | 官方预算 | 执行完整更新后的计数步数 | 并行环境 | 每次 rollout |
| --- | ---: | ---: | ---: | --- | ---: |
| BRDiv 队友生成 | 8 | 330M | 329,984,000 | 64 | 400 |
| TrajeDi 队友生成 | 8 | 390M | 389,945,600 | conf 80、BR 16 | 400 |
| BRDiv 独立 ego | 8 | 60M | 59,955,200 | 128 | 400 |
| TrajeDi 独立 ego | 8 | 60M | 59,955,200 | 128 | 400 |
| 合并库独立 ego | 16 | 60M | 59,955,200 | 128 | 400 |

合计约 9 亿个**上游计数口径下的训练步**。TrajeDi 每次更新按 `400 × (2 × 80 + 16)` 计数；不要把该数字当成各算法完全相等的计算工作量，也不能用旧实现吞吐直接推算耗时。

三个 ego 的算法配置完全相同：上游 S5 actor，模型/状态宽度 128，actor/critic 隐层 1024、3 层；PPO 学习率 0.001、10 epochs、8 minibatches、clip 0.1、entropy 0.001，不做学习率退火。合并库成员翻倍而总训练步不变，平均每个队友的训练曝光相应减少，解释结果时需要考虑。

环境使用 JaxAHT 自带 `counter_circuit`：随机初始位置/朝向，随机物品/锅状态，400 步一回合，持续使用上游的逐玩家奖励塑形。主评估指标取 **`base_return` 原始出餐回报**；`returned_episode_returns` 含塑形，不能替代主指标。

## 队友导出与冻结

两种算法均保存上游完整 Orbax 输出。只提取 `final_params_conf` 的 8 个最终队友；不把历史检查点展开成更多成员，也不把 TrajeDi 共同训练的 protagonist 当成独立 ego。

BRDiv 与 TrajeDi 的 critic 结构不同，无法直接把原生参数树拼接。桥接层把二者相同的三层 actor 参数逐位复制进上游 `MLPActorCriticPolicy`，无用的 critic 置零。逐成员验证复制前后 logits、同随机键采样动作及贪心动作一致，再导出可合并的冻结队友库。原生参数同时保存。该转换不更新队友权重；三个 ego 均调用上游 `train_ppo_ego_agent`。

## 执行入口

```bash
source scripts/jaxaht-env.sh

# 只生成完整实验配置及全部覆盖项，不分配 GPU。
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/jaxaht_official_plan_20261209 --stage plan

# 正式队友生成。每条命令独立监控，只在上一条结束后启动下一条。
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/jaxaht_full_seed7/brdiv --stage brdiv
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/jaxaht_full_seed7/trajedi --stage trajedi

# 相同 PPO、相同 seed、相同总步数的三个独立 ego。
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/jaxaht_full_seed7/ego-brdiv --stage ego-brdiv \
  --brdiv-source outputs/jaxaht_full_seed7/brdiv
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/jaxaht_full_seed7/ego-trajedi --stage ego-trajedi \
  --trajedi-source outputs/jaxaht_full_seed7/trajedi
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/jaxaht_full_seed7/ego-union --stage ego-union \
  --brdiv-source outputs/jaxaht_full_seed7/brdiv --trajedi-source outputs/jaxaht_full_seed7/trajedi
```

重跑完整短程检查可使用 `bash scripts/check-jaxaht.sh outputs/jaxaht_check_new`（要求新目录）。本次最终复验使用独立的 `outputs/jaxaht_pipeline_verified_20261209/`，各训练阶段均加 `--updates 2`。它保留 rollout、并行环境、epoch、模型和损失设置，只缩短总更新数、检查点数及评估回合。输出明确标为 `bounded_integration_check`，**不能据此报告生成了可用队友、训练收敛或支持任何 motivation**。正式 ego 训练会拒绝接收短程检查生成的队友库。

每次训练保存 `config.json`（官方默认、有效配置、覆盖原因和计数预算）、`status.json`、`saved_train_run/`。队友阶段另有 `pool/` 的权重和来源清单；ego 阶段另有冻结来源、初始 ego 参数、逐队友原始回报。显存与退出状态在各目录的 `launches/*/monitor.json`。

## 本次小规模验证结果

五阶段均已通过，均为 seed 7、2 次更新；没有启动正式预算训练。汇总在 `outputs/jaxaht_pipeline_verified_20261209/summary.json`。

| 路径 | 上游计数步数 | 实测显存峰值 | 检查结果 |
| --- | ---: | ---: | --- |
| BRDiv | 51,200 | 1,028 MiB | 8 个最终队友导出、原生参数回读、actor 等价均通过 |
| TrajeDi | 140,800 | 1,868 MiB | 8 个最终队友导出、原生参数回读、actor 等价均通过 |
| BRDiv ego | 102,400 | 1,856 MiB | 更新、回读、8 个队友逐一评估通过 |
| TrajeDi ego | 102,400 | 1,856 MiB | 更新、回读、8 个队友逐一评估通过 |
| 合并库 ego | 102,400 | 1,858 MiB | 更新、回读、16 个队友逐一评估通过 |

三组 ego 的有效 PPO 配置逐项相同，初始权重文件 SHA-256 相同，训练后源队友权重文件哈希保持不变。20 个配置/资源测试及 34 个子测试通过，新增入口静态检查通过。验证结束后，本项目进程已释放 GPU 显存。

此后正式 BRDiv K8、seed 7 训练已完成，实际执行 329,984,000 步，记录总耗时约 82 分钟，使用原 64 环境配置。吞吐诊断和未用于此轮训练的 128 环境候选配置见 [BRDiv 性能检查](brdiv-performance.md)。

2026-12-09 的[功能检查](brdiv-functionality.md)确认原生与导出模型接口正常，但 8 个原生配对在空物品、随机位置条件下各 32 局均未出餐。当前需先排查学习质量，再推进正式 ego；这不支持对 BRDiv 方法或 NEST 动机下结论。新的[总计划](nest-official-motivation-plan.md)与[双语 HTML](../reports/nest-motivation/index.html)记录后续流程和结果。

调试中已修复短程检查点槽位不足、检查点回读请求不可用的 CPU 后端、官方 PPO 日志回调与仅 CUDA 初始化冲突三处集成问题；早期失败记录保留，最终统计仅采用成功复验。这里的“通过”表示接口和数值流程正常，不表示队友会做饭、ego 已收敛或任何 motivation 成立。

## 对原方案的意义与边界

本次环境迁移落实截图第 1 步，并准备第 2、3 步的官方训练接口。正式训练后仍需要检查每个队友是否正常出餐、学习曲线是否稳定，再补多个训练种子。短程检查不构成这两项验证。

与旧实现比较时，先统一评估的角色顺序、初始状态分布和原始奖励口径。旧实现为固定空局、不同网络和训练算法、退火塑形；直接比较数值无法隔离实现差异。交叉配对矩阵与分工形态相似只能说明现象一致，不能单独证明旧实现正确。

对三个 motivation：正式队友库可为“两类差异是否存在”提供真实方法的诊断对象；仍须补固定 probe 下的轨迹距离与应对损失比较，才能讨论 motivation 2。BRDiv、TrajeDi、合并库三个 ego 也不等于 motivation 3 已验证，还需嵌套条件、公平预算及留出队友/做法测试。不能预先给真实队友贴上原脚本 4×4 网格标签，也不能预设某种方法一定失败。
