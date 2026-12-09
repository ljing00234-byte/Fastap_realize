# HSP：GPU Overcooked 历史环境检查

更新：2026-12-09。本文保留首次安装与验证游戏环境的历史记录，当时没有启动 HSP 训练。后续新增的解耦 agent、S1 训练器、启动命令和实现边界见 [GPU agent 与 S1 训练模块](hsp-agent-training.md)；以下旧环境探针及其结果保持原样，不作为新训练模块的验证结果。

## 实现来源与范围

用户明确要求游戏环境也运行在 GPU。作者发布的 [samjia2000/HSP](https://github.com/samjia2000/HSP) 使用 Python/NumPy 的 CPU 游戏环境；训练入口中的 CUDA 选项只控制策略网络。此次没有安装或执行该 CPU 游戏引擎。

- 作者源码保存在 `third_party/HSP`，固定提交 `79be728dafaa6217cc15d285525bb4dc149bdeda`，跟踪源码未修改。这里只读取其静态地图配置，作为后续移植参考。
- GPU 游戏引擎直接使用开源 JaxMARL 0.0.7 的 Overcooked，未修改安装包中的环境源码。
- 独立 Python 环境为 `envs/hsp-gpu`：Python 3.11.13、JAX/JAXlib 0.5.3、CUDA 12 插件、Flax 0.10.2、NumPy 1.26.4。依赖锁文件为 `requirements-hsp-gpu-env-lock.txt`。
- 源码、依赖、缓存、临时文件及验证输出均在项目目录内。没有更改现有 JaxAHT 环境或安装系统级依赖。

这是 **HSP GPU 移植所需的环境基础**，不能称为原作者 HSP 代码原样复现。在此次检查的 HSP 官方仓库和当前 JaxAHT 中没有找到原生 GPU HSP 训练入口。

## Counter Circuit 配置

HSP 的 Counter Circuit 名称为 `random3`，使用 `old` 版本。验证脚本从固定版本的 `random3.layout` 解析静态数据，没有导入作者的 CPU 环境。

| 项目 | 当前验证设置 |
| --- | --- |
| 地图 | Counter Circuit，8 列 × 5 行；地形与 JaxMARL `counter_circuit` 逐项一致 |
| 玩家位置 | 按 HSP 编号：玩家 1 为 `(3,3)`，玩家 2 为 `(3,1)`；坐标从 0 开始 |
| 初始物品 | 空手、空锅 |
| 回合长度 | 400 步 |
| 汤与得分 | 3 个洋葱，烹饪常数 20，出餐共享奖励 20 |
| 计算设备 | 物理 GPU 2，UUID `GPU-f18c4a59-a337-be2f-1db0-ee7d39dd2efd` |

**当时的差异与后续处理：** 原始探针中 JaxMARL 的初始朝向随机，而 HSP 标准初态朝北。新 `hsp_gpu/environment.py` 适配器已固定为朝北，并接入交互事件、隐藏奖励与稠密塑形；原始 `scripts/check_hsp_gpu_env.py` 没有修改，复跑旧探针仍对应旧检查范围。完整观测表示和状态转换的一致性尚未验证；候选伙伴筛选、MEP 与 S2 自适应 ego 尚未实现。详细范围见 [新模块说明](hsp-agent-training.md)。

## 历史验证结果

本次记录在 `outputs/hsp_gpu_env_20261209/`：

- 8 个回合 × 400 步，共 3,200 步，采用随机合法动作；正常终止和自动重置，观测与奖励均为有限值。
- 51 个结果数组叶节点的设备均为 GPU；设置 `JAX_PLATFORMS=cuda`，没有 CPU 游戏模拟或训练回退。CPU 仅负责启动、静态配置解析和结果文件写入。
- 对“玩家已持有汤、面向出餐口”的人工构造状态执行一次 GPU 交互，得到共享奖励 20，库存清空。该检查只验证出餐机制，不表示随机策略或训练模型学会了做饭。
- 源码哈希、布局哈希、依赖版本、设备、显存预算及详细结果保存在 `probe.json`；实际显存峰值和退出码见 `launches/*/monitor.json`。
- 依赖一致性检查通过；资源监控的 13 个测试通过；启动和验证脚本语法检查通过。

检查使用现有 GPU 2 监控器，沿用项目总显存上限 10,824 MiB，并计入暂停 TrajeDi 的占用及峰值预留。预估本次验证峰值 1,536 MiB，实测检查进程峰值 **580 MiB**、项目累计峰值 **2,412 MiB**，退出码为 0。没有启动额外训练。

## 安装与复验旧探针

```bash
bash scripts/setup-hsp-gpu-env.sh
source scripts/hsp-env.sh
envs/hsp-gpu/bin/python -B scripts/check_hsp_gpu_env.py \
  outputs/hsp_gpu_env_recheck --expected-peak-mib 1536
```

使用新的输出目录。每次验证都会重新检查 GPU 2、已有项目任务与共享预算；资源不足时不启动。安装脚本只准备环境和固定作者源码，不自动占用 GPU 或启动训练。

之前的 TrajeDi K8 已按要求暂停并确认没有 GPU 计算，保留内存状态以便日后恢复，仍占用约 1.8 GiB 显存；BRDiv 工作没有继续执行。
