# LBF GPU 环境接口

本模块为 Level-Based Foraging（LBF）提供独立的游戏接口。环境 transition 直接调用已安装的 **Jumanji 1.1.0**；agent、teammate pool、role 分配、optimizer 和训练循环均由调用方管理。环境和数值计算使用 GPU，不提供自动 CPU fallback。

## 环境配置与来源

默认配置保存在 [`configs/lbf_gpu_7x7.json`](../configs/lbf_gpu_7x7.json)。其取值对应本项目 JaxAHT checkout 中 `lbf_7x7_nolevels` 所使用的 Jumanji 环境设置。这里建立的是独立环境接口，不是完整 JaxAHT training pipeline 的复现。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `grid_size` | 7 | 7×7 grid |
| `num_agents` | 2 | 两个可由外部控制的角色；环境不指定哪个角色是 ego |
| `num_food` | 3 | 每个 episode 初始放置三份 food |
| `fov` | 7 | 默认 observation 覆盖整个 grid |
| `max_agent_level` | 2 | agent level 从 1 至 2 取值 |
| `force_coop` | `true` | 默认两名角色需要共同 LOAD 才能采集 food |
| `horizon` | 100 | 每个 episode 最多 100 次 transition；映射为 Jumanji 的 `time_limit` |
| `normalize_reward` | `true` | 保留 Jumanji 的 reward normalization |
| `penalty` | 0.0 | 不额外惩罚未成功的 LOAD |
| `team_reward_reduction` | `mean` | 从原生 per-agent rewards 明确计算一个 team reward |

`nolevels` 是 JaxAHT 的 task 名称，**不能据此理解为所有 agent level 都等于 1**。此配置下，agent level 为 1 或 2；`force_coop=true` 时，各 food 的 level 取两名 agent 的 level 之和，同一 episode 内的 food level 相同。`horizon=100` 对应 Jumanji 1.1.0 constructor 的实际默认参数 `time_limit=100`；该版本 docstring 中的 200 与代码不一致，因此配置显式记录 100。

本模块与旧 Fastap LBF 场景不同。旧场景采用 6×6 grid、两名 ego 加一至两名 teammate、局部 observation 和 25-step horizon。旧模型的 observation shape、role 约定和 reward 数值不能直接移植到这里。

## 接口边界

| 接口 | 职责 |
| --- | --- |
| `reset(key)` | 使用显式 PRNG key 生成新 episode，返回 observation 与独立 state |
| `observe(state)` | 从给定 state 读取各 agent 的 vector observation |
| `action_mask(state)` | 返回每个 agent 的可用动作 mask；它不是 policy 的一部分 |
| `global_state(state)` | 提供供 centralized critic 或诊断使用的全局数值表示 |
| `step(key, state, joint_actions)` | 接收所有 agent 的动作，返回包含后继 state、observation、reward 和结束标记的结构化结果 |
| `step_and_reset(key, state, joint_actions)` | 显式选择 auto-reset；调用者仍须使用返回的 terminal transition 记录 reward 和 episode 结束 |

动作按角色索引排列。环境层不交换角色、不采样 teammate、不调用 policy，也不保存 recurrent hidden state。后续 BRDiv、TrajeDi、HSP 或其他方法可以复用同一游戏接口；这种接口可接入性并不表示这些方法已经在 LBF 上完成训练或验证。

`reset` 与 `observe` 返回的 observation 为 `LBFObservation`，包含 `agents_view`、`action_mask` 和 `step_count`。默认 `agents_view` 的 shape 为 `[2, 15]`，包含 food triples 和以当前 agent 为首的 agent triples。`action_mask` 的 shape 为 `[2, 6]`。动作编号依次为 `0=NOOP`、`1=UP`、`2=DOWN`、`3=LEFT`、`4=RIGHT`、`5=LOAD`。

`global_state(state)` 默认返回 21 维 float32 向量，顺序为 agent `[row, column, level, loading]`、food `[row, column, level, eaten]`，最后是 `step_count`。它仅供方法显式选用，不自动附加到 actor observation 中。`env.spec` 记录上述 shape、dtype、坐标顺序、动作语义与 reward 口径。

`step` 返回 `LBFTransition`，字段为 `observation`、`state`、`agent_rewards`、`team_reward`、`terminated`、`truncated` 和 `info`；`.done` 是两种结束标记的逻辑或。`.discount` 在真正 `terminated` 时为 0，其他情况下为 1，保留 timeout 时使用 final observation 进行 bootstrap 的可能性。方法层仍须明确自己的 timeout 处理方案。

`terminated` 表示所有 food 已被采集；`truncated` 表示达到 time limit 且任务尚未完成。普通 `step` 保留实际 terminal observation；episode 结束后再次调用时，返回不继续推进的 state 和零 reward。需要连续 rollout 时，调用显式的 `step_and_reset`，其 `info["final_observation"]` 与 `info["final_state"]` 保留真实的动作后状态。不能使用 reset 后的新一局 observation 代替 timeout bootstrap 的输入。

`step` 接收形为 `[num_agents]` 的 integer actions。超出 0–5 的动作会转换为 `NOOP`，并在 `info["invalid_actions"]` 中标记；形状或 dtype 不符合接口时拒绝调用。合法动作编号的移动结果仍由 upstream 的碰撞和边界规则决定。LBF 的一步 dynamics 是确定性的，`step` 的 `key` 为统一接口而保留；随机性用于 `reset` 与显式 auto-reset。

## Reward 的计量口径

Jumanji 原生 reward 是按 agent level 分配的向量，不能直接当作“每个 agent 都获得同一个完整团队 reward”。接口保留该向量，同时另给出：

```text
team_reward = mean(native_agent_rewards)
```

这一默认 mean 口径与本项目 JaxAHT `LBFWrapper(share_rewards=True)` 的定义一致；这里不引入 hidden reward shaping。若显式配置 `team_reward_reduction="sum"`，则使用原生 reward 向量的 sum，并在 `spec` 中记录。默认配置下，完整采集三份 food 时：

- 累计 `sum(native_agent_rewards)` 为 1；
- 累计 `team_reward` 为 0.5；
- 两个 agent 的原生累计 reward 可能因 level 不同而不同。

因此，报告应明确使用原生 per-agent return、其 sum，还是 `team_reward` return。若以后修改 `normalize_reward`、`penalty` 或 agent 数量，不能继续假定默认的 0.5 标度。

## 运行与依赖

本次复用项目内已有的 Python 环境，无需重新安装依赖：

```bash
source scripts/lbf-env.sh
envs/jaxaht/bin/python -B scripts/check_lbf_gpu_env.py \
  outputs/lbf_env_check_01 --config configs/lbf_gpu_7x7.json
```

复查时使用新的 output directory。上面的入口负责 GPU admission、设备绑定和监测；不要绕过它直接运行 GPU 示例。

Python 为 `envs/jaxaht/bin/python`，直接依赖版本记录于 [`requirements-lbf-gpu.txt`](../requirements-lbf-gpu.txt)。环境模块不依赖 JaxAHT 的 agent 或 training code；复用其虚拟环境只是复用已安装的 JAX、CUDA 和 Jumanji packages。

`lbf-env.sh` 将 cache、temporary files 和可选日志目录显式指向本项目下的 `.cache/lbf/`、`.tmp/lbf/` 和 `outputs/`，不修改 `HOME`。该脚本不启动 GPU，也不自行分配显存。

所有 GPU 检查或后续训练均须经项目的 GPU 2 monitor 启动。每次启动前核实物理 GPU 2 的 UUID、剩余显存、已有进程和共享预算；不得把逻辑 `cuda:0` 误认为物理 GPU 0。该 adapter 不绕过 monitor 的预算与峰值检查。

以下调用形式供已经完成 GPU 初始化的 monitored worker 内部使用：

```python
import jax
import jax.numpy as jnp
from lbf_gpu import LBFConfig, LBFEnvironment

env = LBFEnvironment(LBFConfig())
reset_key, step_key = jax.random.split(jax.random.PRNGKey(7))
observation, state = env.reset(reset_key)
transition = env.step(step_key, state, jnp.array([0, 0], dtype=jnp.int32))
# 方法层可分别读取 observation.agents_view、transition.agent_rewards、
# transition.team_reward 与 transition.done；环境没有自行选择动作。
```

单环境接口可以直接通过 `jax.vmap(env.reset)(reset_keys)` 和 `jax.vmap(env.step)(step_keys, states, joint_actions)` 扩展为 batch。batch 维度由调用方管理，不改变每个环境内部稳定的 agent 顺序。

## 验证范围与后续接入

环境验证应覆盖固定棋盘上的合作 LOAD、level 不足、碰撞、reward 计数、terminal 与 timeout 区分、PRNG 可复现性、batched transition，以及输出数组驻留 GPU。环境可运行只说明接口和这些已测行为通过检查，不说明已训练出有效 teammate，也不说明 ego 已具备合作能力。

当前 adapter 直接调用 Jumanji。仅凭这一调用关系，不能宣称已验证与完整 JaxAHT wrapper stack 的全部行为一致，也不能宣称已验证与原始 CPU `lbforaging` 的完整 parity。auto-reset、reward aggregation、observation adapter 和任务配置应作为明确的接口约定记录；跨实现 parity 若有需要，应另外执行专门测试。

接入训练时，方法层负责：按 `spec` 创建网络、独立管理 policy PRNG 与 recurrent state、生成所有角色的动作、选择 reward 口径、处理终止与 bootstrap，以及保存训练 provenance。游戏层继续只负责 state transition 和 observation。
