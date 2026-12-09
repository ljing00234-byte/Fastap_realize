# HSP：解耦的 GPU agent 与 S1 训练模块

更新：2026-12-09。当前实现的是 **HSP 第一阶段（S1）的一组双策略训练接口**：一个带隐藏奖励的偏好伙伴，以及一个与其共同训练的合作伙伴。游戏推进、动作采样、优势估计和梯度更新均使用 GPU；CPU 负责配置、调度和文件读写。

这是依据作者源码编写的 JAX 移植，**不是原作者代码原样运行，也不是完整 HSP 复现**。当前没有实现 S2 自适应 ego、MEP 或候选伙伴筛选；短测通过也不能说明伙伴已经学会合作或训练已经收敛。之前只检查游戏环境的记录见 [历史环境检查](hsp-gpu-environment.md)。

后续已增加冻结模型的完整回合评估、随机/停留队友替换对照和学习曲线工具；首次实际训练的配置与结论见 [首个候选队友记录](hsp-first-teammate.md)。

## 1. 来源与配置

作者仓库为 [samjia2000/HSP](https://github.com/samjia2000/HSP)，本地位于 `third_party/HSP`，固定提交 `79be728dafaa6217cc15d285525bb4dc149bdeda`。静态布局读取时检查提交及跟踪文件是否被修改；没有执行作者的 CPU 游戏引擎，也没有修改安装包中的 JaxMARL 环境源码。

本轮主要参考作者的 `hsp/scripts/hsp/s1/random3.sh`、分离策略 MAPPO、CNN actor/critic，以及旧版 Overcooked 的事件和奖励代码。项目配置为 [hsp_counter_circuit_s1.json](../configs/hsp_counter_circuit_s1.json)，实现版本为 `hsp-gpu-s1-v1`。

| 设置 | 作者 S1 脚本与本项目正式配置 |
| --- | --- |
| 场景 | `random3` / `old`，Counter Circuit，回合长度 400 |
| 并行环境、采样长度 | 100 个环境，每次采样 400 步 |
| 训练量 | 每组双策略 1,000 万次联合环境推进，即 250 次更新；不把两个玩家重复计为两步 |
| PPO | 15 个 epoch，1 个 minibatch；actor/critic 学习率均为 0.0005 |
| 网络 | 三层卷积，通道 32/64/32，隐藏层宽度 64；两个角色独立参数，前馈网络 |
| 角色 | 每回合随机交换两个策略对应的物理玩家位置 |
| 奖励塑形 | 系数恒为 1；官方 `reward_shaping_horizon=0` 表示不退火，**不是关闭塑形** |

作者脚本遍历 36 个种子；当前入口每次只处理一个种子、一组双策略，默认种子为 7，并没有自动生成完整候选库。官方脚本中的 `--use_recurrent_policy` 和 `--share_policy` 是关闭对应功能的参数，因此本轮采用前馈、独立双策略。

隐藏奖励由 13 项事件特征与一个共享任务奖励系数组成。角色 0 按作者 `random3` 的取值范围采样权重，角色 1 仅将共享任务奖励系数设为 1；两者另加相同的稠密塑形规则：有用取盘 3 分、取汤 5 分、入锅 3 分。随机数实现不同，不承诺相同种子得到与作者 NumPy 完全相同的隐藏权重；实际权重写入运行配置。

## 2. 模块与解耦接口

| 模块 | 负责内容 | 主要接口 |
| --- | --- | --- |
| `hsp_gpu/agents.py` | actor、集中式 critic、动作分布；不依赖环境、优化器或训练循环 | `HSPAgent.init`、`policy`、`value`、`act`、`evaluate_actions` |
| `hsp_gpu/environment.py` | JaxMARL 游戏适配、初态、事件和回合重置 | `HSPEnvironment.reset`、`step` |
| `hsp_gpu/layouts.py` | 读取固定版本的静态地图 | `read_layout` |
| `hsp_gpu/rewards.py` | 隐藏权重、事件奖励与稠密塑形 | `sample_hidden_weights`、`compute_rewards` |
| `hsp_gpu/contracts.py` | agent 与环境的接口约定 | `Agent`、`Environment` |
| `hsp_gpu/training.py` | 采样、角色映射、GAE、PPO、ValueNorm | `S1Trainer(agent, env, config, weights)`；`initialize(key)`；`update(state)` |
| `hsp_gpu/checkpoints.py` | 全状态保存恢复、独立模型导出加载 | `save_checkpoint`、`load_checkpoint`、`export_agent`、`load_agent` |
| `hsp_gpu/evaluation.py` | 冻结模型的完整回合与队友替换对照，不导入训练器 | `evaluate_pair`、`evaluate_policies` |
| `hsp_gpu/runner.py` | 更新循环、检查、日志、文件输出 | 由 CLI 调用，不在导入时启动训练 |
| `scripts/run_hsp_gpu.py` | GPU 预算准入、监控和启动 | `--action check/smoke/train/evaluate` |

环境的 `reset(key)` 返回 `(obs, state)`；`step(key, state, actions)` 返回 `(obs, state, base_reward, done, info)`。其中观测形状为 `[2, 5, 8, 26]`，动作是两个玩家各一个整数，共 6 种动作；`base_reward` 是共享任务奖励标量，`info["features"]` 为 `[2, 13]`，`info["dense_reward"]` 为 `[2]`。

`compute_rewards` 返回两个角色的训练奖励，以及 `hidden_events`、`task`、`dense` 三项加权分量。训练器先将物理玩家转换为策略角色，再计算奖励；回合结束后才为下一回合重新抽取角色位置。`update(state)` 返回新状态和指标，不负责写日志或保存模型；因此可以独立替换 agent、环境或外部运行循环。

初态已经固定为 HSP 的玩家位置、朝北、空手空锅。环境先保存终止步的事件，再自动重置，避免漏掉最后一步出餐。交互事件按玩家顺序重放，处理同一台面的放下与拾取；有用取盘判断只统计真实物品，避免把地图颜色值当作盘子。

**仍需对齐的范围：** 当前网络输入是 JaxMARL 原生观测，critic 拼接双方观测通道。完整观测表示及所有状态转换与作者环境的一致性尚未验证；事件专项测试不能代替完整等价性验证，也不能直接加载作者 PyTorch 权重后声称效果等价。

## 3. 检查、短测与正式训练

所有命令均从项目根目录执行，使用项目内环境、缓存和输出目录。每次运行，包括恢复训练，都必须使用新的输出目录。

```bash
source scripts/hsp-env.sh

# GPU 模块测试，加一次小规模端到端训练检查
envs/hsp-gpu/bin/python -B scripts/run_hsp_gpu.py \
  outputs/hsp_s1_check --action check

# 仅运行小规模端到端检查
envs/hsp-gpu/bin/python -B scripts/run_hsp_gpu.py \
  outputs/hsp_s1_smoke --action smoke
```

`check` 和 `smoke` 均将采样配置缩小为 4 个环境 × 16 步、2 个 PPO epoch、2 个 minibatch，默认训练 2 次更新，计入训练的环境推进为 128 步；**游戏回合长度仍为 400**。`--updates` 可设 1–8。结束后额外从同一检查点分别推进一次，核对保存恢复前后的下一次更新是否一致；这两次验证更新不写入最终训练模型的步数。短测通常还没有完整回合，不能根据其回报判断是否学会合作。

恢复示例：

```bash
envs/hsp-gpu/bin/python -B scripts/run_hsp_gpu.py \
  outputs/hsp_s1_smoke_resume --action smoke \
  --resume outputs/hsp_s1_smoke/checkpoints/update_000002.msgpack \
  --updates 4
```

这里 `--updates 4` 指**恢复后累计达到第 4 次更新**，即再执行 2 次，而不是额外执行 4 次。恢复时检查实现版本、作者提交、完整有效配置和文件校验值；必须保持相同的采样配置、种子与隐藏权重。不能把短测检查点直接作为正式配置的续训检查点。

正式训练命令如下，当前资源条件下会被准入检查拒绝，尚不能据此声称正式训练已启动：

```bash
envs/hsp-gpu/bin/python -B scripts/run_hsp_gpu.py \
  outputs/hsp_s1_train_seed7 --action train --seed 7
```

正式配置每次更新推进 40,000 步，默认累计 250 次更新。`--config` 可指定项目内的配置文件；任何修改都应保留独立配置和输出记录，以便区分官方规模配置与资源受限实验。

## 4. 保存内容与训练日志

| 输出 | 用途 |
| --- | --- |
| `config.json` | 生效参数、实际隐藏权重、作者版本、目标步数、恢复来源及移植标记 |
| `metrics.jsonl` | 每次更新一行：任务回报、训练奖励及三项分解、事件计数、策略熵、PPO 损失、KL、裁剪比例、ValueNorm 与耗时 |
| `progress.json`、`status.json` | 最近一次更新和运行状态；首轮含编译时间，剩余时间只用后续更新估算 |
| `checkpoints/update_XXXXXX.msgpack` 及其 `.json` | 可续训全状态：两个角色的参数、优化器、ValueNorm、游戏状态、随机数状态、计数器与元数据 |
| `agents/role_0.msgpack`、`agents/role_1.msgpack` 及其 `.json` | 独立模型导出：actor/critic 参数、网络配置、角色、隐藏权重及价值归一化元数据；没有优化器和采样状态，不能作为续训检查点 |
| `tests.json` | `check` 模式的模块测试结果 |
| `result.json` | 完成报告、参数是否更新、GPU 状态检查及保存加载验证结果；不代表收敛 |
| `launches/*/monitor.json` | 启动时的资源检查、显存监控记录和退出结果；控制台日志可另外重定向到项目内文件 |

模型导出可通过 `load_agent(path)` 得到 `(agent, params, metadata)`，独立调用策略，不需要创建训练器。启用 ValueNorm 时 critic 输出为归一化值，可用 `agent_training_value(values, metadata)` 还原到训练奖励尺度；它不是实际任务得分。全状态检查点默认每 25 次更新保存，最终更新必保存；恢复时校验内容，避免误用损坏或不匹配的文件。

## 5. GPU 资源和验证边界

使用物理 GPU 2，沿用项目共享显存预算 **10,824 MiB**。暂停的 TrajeDi 仍保留显存和此前的峰值预留；暂停不等于释放预算。每次启动前重新核对 GPU UUID、剩余显存、项目已有任务和预留，运行中继续监测实际峰值。

`check/smoke` 默认申报峰值 1,536 MiB；`train` 默认申报 8,192 MiB。按当前 TrajeDi 的预留，正式训练的默认申请会被拒绝，不能自动停止 TrajeDi、释放其预留或换用其他 GPU。`--expected-peak-mib` 是准入用的峰值估计，不是压低实际显存的开关，不能为了绕过检查随意降低。调整训练规模需要重新测量峰值，并继续遵守总预算。

本轮检查记录为 `outputs/hsp_s1_modules_check3_20261209/`：

- 24 个 GPU 模块测试通过，另有 13 个资源监控测试通过。
- 真实环境运行 4 个并行环境 × 16 步 × 2 次更新，模型累计 128 次联合环境推进；额外 2 次更新只用于保存恢复校验。
- 两个角色参数均发生变化；全状态保存恢复后的下一次更新一致，独立模型导出再加载后的策略 logits 一致；268 个训练状态数组均在 GPU 上。
- 完整检查耗时约 95.89 秒；监控采样得到进程显存峰值 968 MiB，项目累计峰值 2,800 MiB。
- 短测完成的完整回合数为 0，没有验证合作能力、学习收敛或正式训练吞吐。不能把这些接口测试结果解释为已生成有效伙伴。

新进程恢复记录为 `outputs/hsp_s1_modules_resume_20261209/`：从第 2 次更新继续到第 3 次，累计 192 步，耗时约 14.75 秒；268 个状态数组仍在 GPU，两个角色的导出价值缩放还原检查均通过。

首次检查发现默认 GPU 计算精度导致不同批量大小的网络输出出现约 1.5e-5 的差异。卷积和全连接层已显式使用 `Precision.HIGHEST`，保留原有 1e-6 一致性测试阈值后复验通过。

这些检查验证了模块可连接、参数可更新、模型可保存和恢复。仍需完成观测/状态转换核对、正式训练学习曲线和完整回合评估，才能讨论伙伴的有效性与收敛。
