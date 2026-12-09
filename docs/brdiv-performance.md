# 官方 BRDiv 吞吐检查

检查日期：2026-12-09（Asia/Singapore）。正式训练仍为 `outputs/jaxaht_full_seed7/brdiv`，保持 K8、seed 7、官方 Counter Circuit 配置，未中止或替换。

## 耗时来源

该任务同时优化 8 个 confederate 和 8 个 BR。330M 预算按完整更新执行为 329,984,000 个计数步，64 个并行环境、rollout 400，共 12,890 次更新；每次有 15 epochs × 8 minibatches，即共 1,546,800 次小批优化轮。向量环境还有 5,156,000 个按时间先后执行的步骤。GPU 2 同时有其他用户任务，显存空闲不代表 GPU 计算能力空闲。

之前的“约 5 小时”来自两次更新的短程记录：剔除编译后仍包含初始和检查点评估，将这些开销都线性外推会高估更新成本。它不是已完成步数计算出的 ETA。本次改为先编译并预热，再对 32 次更新的独立副本计时。

## 测量口径与资源

- 直接调用固定官方 JaxAHT 提交 `87a9e44b9b4c24167905b462f7bf0e3fc554346b` 的 `train_brdiv_partners`，不重写损失或优化器。
- 每个配置编译一次、预热一次，再测两次 fresh-training replicas。相同配置的副本使用相同 `fold_in(PRNGKey(7), replica)` 随机键。
- 每个副本 32 次更新；保留训练算法设置，短程评估为每配对 1 回合，检查点为首末更新。计时包含初始与检查点评估，排除编译、预热、哈希和磁盘写入，因此只是近似稳定吞吐。
- 使用 `block_until_ready` 等待 GPU 完成；在计时之外检查参数有限、位于 GPU，并计算参数哈希。执行选项之间比较同副本的 conf/BR 哈希；增加 `NUM_ENVS` 属于批量配置变化，不声称数值等价。
- 正式任务原预约 8,192 MiB，测试预约 1,536 MiB，再留 1,024 MiB 余量，合计 10,752 MiB，低于既有共享预算 10,824 MiB。测试顺序运行、每次重新检查 GPU 2，采用实际显存监控；不使用其他 GPU、不停止其他任务。
- 测速与正式任务共享 GPU，外部任务负载也可能变化。因此结果只能用于当前条件下的比较，不能当作独占 GPU 的吞吐保证。

## 本次结果与处理

| 配置 | 计数步/秒，中位数 | 相对原配置 | 测试进程显存峰值 |
| --- | ---: | ---: | ---: |
| 原配置：64 环境 | 44,298 | 1.00× | 1,026 MiB |
| 增加 while 图捕获 | 43,794 | 0.99× | 1,026 MiB |
| 仅捕获 FUSION、CUSTOM_CALL | 34,693 | 0.78× | 1,024 MiB |
| **128 环境，默认执行选项** | **66,977** | **1.51×** | **1,282 MiB** |
| 最后复测原配置 | 44,252 | 1.00× | 1,026 MiB |

前后基线相差约 0.1%，128 环境的吞吐提升约 51%，同样交互步数的耗时按比例减少约 34%。两个纯执行选项与基线的同种子模型参数逐位一致，但没有提速，不采用。128 环境改变了批量与更新次数，其完整训练的收敛和泛化效果尚未验证。

测试期间，正式任务与测试进程的显存合计峰值为 **2,334 MiB**，共享上限始终为 **10,824 MiB**。128 环境首次尝试在 512 MiB 的 BFC 内存池中失败；正式任务未被中止或重启。随后只在原来的 1,536 MiB 测试预约内部，将 BFC 池与 CUDA 开销预留各设为 768 MiB，复验通过。该划分只用于 bounded benchmark，正式启动器默认仍预留 1,024 MiB 开销；没有扩张进程预约或共享预算。实际监控仍负责核对资源限制。

按这组短测线性外推，完整原配置约 2.07 小时，128 环境约 1.37 小时。截至 13:25，当前正式任务已运行约 62 分钟，继续原任务的参考剩余时间约 62 分钟；立即从头重跑 128 环境反而约需 82 分钟。因此**保留当前正式任务，不重启、不修改其配置**。以上都是同一资源环境下的排期参考，不是实时更新计数给出的 ETA。

后续训练可评估采用 128 环境，实际交互步数仍为 329,984,000，但 PPO 更新数由 12,890 降为 6,445。候选完整配置已写入 `outputs/jaxaht_speed_20261209/plan128/plan.json`，尚未启动新的正式任务。使用时需把 `NUM_ENVS=128` 明确记录为资源配置调整，不能声称仍是全部默认超参数。

完整记录为 `outputs/jaxaht_speed_20261209/summary.json`。22 个资源/配置测试及 34 个子测试通过；每个成功的测量副本都验证了 GPU 上的参数有限性。

## 可复现命令

每次使用新输出目录；当前正式训练继续运行时，保持 `--expected-peak-mib 1536`，不能为测试另行分配“空闲显存的一半”。

```bash
source scripts/jaxaht-env.sh
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/speed_new/default \
  --stage benchmark --updates 32 --repetitions 2 --num-envs 64 \
  --label default --expected-peak-mib 1536

XLA_FLAGS='--xla_gpu_enable_command_buffer=+WHILE' \
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/speed_new/while \
  --stage benchmark --updates 32 --repetitions 2 --num-envs 64 \
  --label while --expected-peak-mib 1536

# 独立测试 128 环境；不替换正在运行的正式任务。
envs/jaxaht/bin/python -B scripts/run_jaxaht.py outputs/speed_new/env128 \
  --stage benchmark --updates 32 --repetitions 2 --num-envs 128 \
  --label env128 --expected-peak-mib 1536
```

每个目录的 `benchmark.json` 记录原始计时、随机键、有效配置、覆盖项、参数哈希和执行选项；`launches/*/monitor.json` 记录实际显存峰值与退出状态。性能测试不生成可用于正式 ego 实验的队友库。

## 执行配置的边界

本地 JAXlib 0.5.3 默认已经启用 `FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL` 的 command buffer，不能声称此前未使用 CUDA graph。循环捕获和图类别调整只能通过实际测量判断收益。[OpenXLA 的配置说明](https://openxla.org/xla/command_buffer_tutorial)与[NVIDIA 的 Blackwell 建议](https://docs.nvidia.com/jax-toolbox/dev/performance-profiling/gpu-performance)提供候选方向，但不保证本工作负载会提速。

增加并行环境会扩大 PPO batch，并减少同一交互预算下的优化更新次数；减少 epoch、成员数或总步数也会改变实验。它们不能与保持训练设置不变的执行优化混为一谈。

当前正式入口没有中途落盘的可恢复状态，已经编译的进程也不能热切换执行选项。任何重跑决策都必须先比较“从头重跑耗时”和“保留当前任务的剩余耗时”，而不只比较吞吐倍率。[JAX 关于配置生效时机的说明](https://docs.jax.dev/en/latest/xla_flags.html)
