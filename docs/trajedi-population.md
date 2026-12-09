# 官方 TrajeDi：Counter Circuit 队友生成

2026-12-09（Asia/Singapore）启动。用户决定暂停 BRDiv 诊断，先运行 JaxAHT 官方 TrajeDi，并明确选择默认 **5 人**队友库。

## 本次运行

- 来源：`LARG/jax-aht`，固定提交 `87a9e44b9b4c24167905b462f7bf0e3fc554346b`，官方跟踪源码未修改。
- 场景：Overcooked-v1 Counter Circuit；官方随机物品、随机位置和奖励塑形。
- 队友数 5；训练 seed 7；单个种子。除种子、关闭 W&B 和独立 held-out 阶段外，沿用该布局官方 TrajeDi 配置。
- 名义预算 390M；5,539 次更新；上游计数口径实际预算 389,945,600。该口径为每次 `400 × (2 × 80 + 16)`，不直接等同于 BRDiv 的计算工作量。
- `TRAJEDI_COEF=0.01`、学习率 `1e-5`、20 epochs、8 minibatches、熵系数 `0.05`、PPO clip `0.1`。
- 输出目录：`outputs/jaxaht_full_seed7/trajedi_k5/`。`config.json` 是有效配置；`console.log`、`status.json`、`launch.json` 和 `launches/*/monitor.json` 记录运行状态。
- 启动时物理 GPU 2 剩余 52,228 MiB；沿用项目共享上限 **10,824 MiB**，不扩大预算；关闭预分配，使用现有 GPU 监控器。

刚启动的 `outputs/jaxaht_full_seed7/trajedi/` 是 K8 任务，收到人数更正后已停止，状态为 `cancelled`。它的记录保留，不能当作完成的队友库。

本文件只记录启动设置，不声明训练完成或队友已学会任务。训练结束后才检查输出参数、逐成员功能和学习质量。TrajeDi 内部共同训练的 protagonist 不是后续公平比较所用的独立 PPO ego；没有自动启动独立 ego。

## 已完成、暂存的 BRDiv 诊断

暂停前已保存只读分析脚本 `scripts/audit_brdiv_learning.py`，输出在 `outputs/jaxaht_brdiv_diagnosis_seed7_20261209/`。分析只读取现有 NumPy 数组和画图，不做环境模拟或策略更新。

保存日志只有 6 次真实交叉评估，中间复制上次结果；熵和损失含缺席成员 minibatch 的零值，不能直接判断探索程度。SP/XP 策略梯度未分别记录，因果诊断没有完成。尚未实施奖励修正、损失修正或 BRDiv 重训。

前次口头统计更正：空局保存轨迹前 399 步，从盘子堆取盘 **399 次**，每次获得 0.1 塑形奖励，不是 499 次。这个评估行为事实不等于已证明训练失败原因。
