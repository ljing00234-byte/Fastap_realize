# BRDiv 在当前 Overcooked 中的最小运行验证

本实验直接使用已搭建的 JaxMARL `Overcooked/counter_circuit`，训练真实神经网络队友。训练时没有脚本队友，没有预先指定四种分工或四种做法。目标是检查 BRDiv 生成流程能否接入现有环境，以及学到的配对策略能否完成出餐；不是 NEST 自动生成实验，也不是三个 motivation 已经得到验证。

## 方法来源与迁移范围

来源为作者仓库 <https://github.com/uoe-agents/BRDiv>，固定提交 `8c53550e3dc83970f134a2b8a52f46dacc20369b` 的 `MAACBasedOptim/Agents.py`，采用默认的 `diversity_loss=values` 和单次 on-policy MAA2C 更新，没有换成 PPO。

设交叉配对回报矩阵为 C，对角与非对角均值分别为 d、o。作者代码的最大化目标精确等价于：

`F(C) = w_sp * d + w_xp * (d - o)`。

对角格子的单格系数为 `(w_sp+w_xp)/K`，非对角为 `-w_xp/(K*(K-1))`。因此不需要为每个采样状态重复构建整个反事实 critic 矩阵，就能得到与其单格替换公式相同的 actor advantage。专门测试使用原始行列差求和作为独立数值参照。

保留双方独立 actor、集中 critic、SP/XP 分别平均、在线 critic 的 actor bootstrap、目标 critic 的价值回归 bootstrap、终止截断、逐 actor 梯度裁剪及目标网络软更新。actor 只看自己的环境观测，对手种群身份不作为输入。XP 的 critic 仍回归正的任务回报，负号只进入多样性 actor 梯度。

与原实验的差异必须随结果报告：

- 原作者烹饪配置是 Circular Overcooked；这里使用现有 Counter Circuit，回合 400 步。
- 环境、采样、推理和梯度更新均迁移到 JAX GPU，使用 float32；原实现使用 PyTorch float64 和 CPU Gym 环境。
- 首轮使用 K=2，而非原配置 K=8。每个成员包含两个角色策略，共四个独立 actor。K=1 不具有 BRDiv 的非对角项，因此不支持。
- 默认 128 个环境中 SP/XP 各半，rollout 为 64；原配置对应 32/128 环境和 8 步 rollout。两组损失仍分别求均值，不以采样比例隐式改变权重。
- 默认加入原环境提供的团队奖励塑形并在前半训练中线性退火至零。主评估只报告稀疏出餐回报。所有实际配置写入 `config.json`。

## 启动与资源

先检查 GPU 2 当前显存与进程。统一使用 `scripts/run_brdiv_pilot.py`，该入口复用项目预算锁、UUID 绑定、启动前检查和实际显存监控。新增启动入口已纳入并发峰值预留，不能绕过监控直接启动模块。现有共享预算不随显卡空闲扩大。

```bash
source scripts/nest-env.sh
envs/nest/bin/python -B scripts/run_brdiv_pilot.py outputs/brdiv_gpu_tests_20261208 --action test --expected-peak-mib 4096
envs/nest/bin/python -B scripts/run_brdiv_pilot.py outputs/brdiv_counter_circuit_seed7_20261208 --total-steps 20000000 --population-size 2 --expected-peak-mib 8192
envs/nest/bin/python -B reports/brdiv-pilot/export_report.py outputs/brdiv_counter_circuit_seed7_20261208
```

前两条命令分别检查 GPU 数值正确性和训练一个种群。运行目录不能混用不同代码或配置；同配置中断可用 `--resume`，保存模型后的独立重评估可用 `--action evaluate`。训练或导出前必须先 source 缓存配置，所有输出与临时文件均留在项目内。

## 产物与解释

- `config.json`：来源版本、迁移差异、实现哈希、包版本和资源预算。
- `training.jsonl`：实际 SP/XP 环境步数、分组回报、损失、熵和塑形系数；没有完成回合的日志区间显示缺失。
- `runner.msgpack`：模型、优化器、目标 critic、环境状态、配对身份与随机数的完整状态；`actors.msgpack` 单独保存策略参数。
- `validation.json`：固定验证种子下的检查点交叉配对。
- `evaluation.json`：重新加载保存模型后的全部有序配对、逐回合原始回报、行为事件与 STAY/随机基线；最终评估种子与验证不同。
- `episode_trace.json`：预先固定为成员 `(0,0)` 与独立种子的真实单局轨迹，不根据最高回报挑选。
- `report/standalone.html`：离线紫色中英报告，可查看曲线、交叉配对与轨迹回放。

“基本出餐功能通过”的工作标准是某个同编号配对平均稀疏回报至少 20 且至少 80% 回合有出餐，只是功能检查，不是收敛、最佳响应或泛化证明。若只通过代码检查但仍不会出餐，两者必须分开报告。低交叉配对回报本身也不能证明现有方法存在覆盖缺口。
