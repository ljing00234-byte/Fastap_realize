# HSP GPU 训练速度核查

更新：2026-12-09。仅优化执行开销，保留队友集的网络、隐藏奖励、8 个并行环境、400 步 rollout、15 个 PPO epoch、单 minibatch 和每组 1,000 万步目标。

## 已查明的耗时

正式种子 1–4 每组训练耗时约 2,357–2,378 秒，其中 `trainer.update` 和等待 GPU 完成占 2,322–2,334 秒。日志、参数有限性检查、检查点和初始化等其他开销合计约 35–46 秒，仅占 1.5–1.9%。现有代码已经将环境采样、GAE 和 PPO 更新放在 JAX 编译循环中，持久编译缓存也已生效。

因此本轮优先比较 GPU 循环调度，而不是减少训练步数、改变 PPO 更新次数、移除全批次 shuffle 或降低数值精度。

## 固定检查点对照

`scripts/benchmark_hsp_speed.py` 通过已有 GPU 2 监控器运行。每次使用独立进程、同一完整检查点，预热一次后重新从原检查点状态执行 20 次更新；测试状态不写入正式训练。

每一步记录完整训练状态、参数及指标的 SHA-256，同时验证所有数组位于 GPU、没有 NaN/Inf、原检查点和源码未改变。耗时为 `trainer.update` 加 `block_until_ready`，不包含校验摘要、日志和首次编译。两组结果必须逐步核对，不能只比较平均回报。

本机 JAX/JAXLIB 0.5.3 的默认 command-buffer 类别为 `FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL`。第一项比较设置仅增加 `WHILE`：

```bash
source scripts/hsp-env.sh
# 串行运行；先确认正式任务已在完整检查点处停止，不能额外抢占预算。
envs/hsp-gpu/bin/python -B scripts/benchmark_hsp_speed.py \
  outputs/speed_check/baseline --checkpoint outputs/<run>/checkpoints/<checkpoint>.msgpack

XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,CONDITIONAL,WHILE \
  envs/hsp-gpu/bin/python -B scripts/benchmark_hsp_speed.py \
  outputs/speed_check/while --checkpoint outputs/<run>/checkpoints/<checkpoint>.msgpack
```

循环捕获可以减少主机调度，但不会自动保证提速或逐位一致，且可能增加 JAX 内存池之外的驱动显存。机制参考 [OpenXLA 官方说明](https://openxla.org/xla/command_buffer_tutorial)；支持的类别和默认值以本机版本为准。

## 本轮结果与恢复

对同一完整检查点分别测量 20 次连续更新，结果如下。表中的平均耗时和中位数均排除预热及首次编译。

| 执行设置 | 平均更新耗时 | 中位数 | 预热耗时 | 实测显存峰值 |
| --- | --- | --- | --- | --- |
| 原设置 | 0.7429 秒 | 0.7716 秒 | 4.80 秒 | 1,246 MiB |
| 原类别加 WHILE | 0.7480 秒 | 0.7717 秒 | 19.16 秒 | 1,246 MiB |
| 加 WHILE，最小图大小设为 1 | 0.7530 秒 | 0.7705 秒 | 14.67 秒 | 1,250 MiB |

两项候选设置均与原设置的 **20 次更新逐步完整状态、参数和指标 SHA-256 完全一致**，但未观察到耗时下降。因此均未采用，没有为未采用的设置额外运行评估等价性测试。共享 GPU 的短时测量存在负载波动；这组数据只能说明本轮测试没有检测到收益，不能证明这些选项对所有任务都没有作用。

本轮记录目录为 `outputs/hsp_speed_20261209/`。`before.json` 保留原队列进度、运行环境、原源码快照和配置哈希；`pause.json` 记录当前种子 5 的 640 万步恢复检查点。原源码快照、既有模型和评估结果保持不变。

`decision.json` 保存测量摘要、结果文件校验值和未采用的决定。正式队列于新加坡时间 2026-12-09 22:14 恢复，保留原 `XLA_FLAGS`，通过 `--retry-failed` 从种子 5 的 640 万步检查点恢复到新的训练尝试目录。停止前最后记录约 654.4 万步，未落盘的约 14.4 万步需要重放；之前完成的 5 组及其评估均保留。短时对照和重启没有计入正式训练步数。

后续仅在逐步状态与指标一致、速度提高、实际峰值符合原共享显存预算，并且固定模型评估一致时采用新设置。源码和冻结配置的原始哈希保持不变。
