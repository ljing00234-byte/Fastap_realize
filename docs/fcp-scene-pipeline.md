# FCP：Overcooked 绘图与 LBF 训练衔接

本任务依据用户要求，等待当前 Overcooked 三个 ego seeds 完成后，先生成实测结果图，再启动 LBF 的 FCP 实验。实现为服务器上的独立后台 controller，不依赖聊天窗口持续打开；服务器或 controller 中断时不会自行恢复。

## 执行顺序

1. 等待 `outputs/overcooked_rebuild/ego_fcp_suite_001` 的三个 seeds 完成，重新检查完整训练预算、state/export integrity、final 与 validation-selected evaluations，并确认原 controller 已退出。
2. 生成 `reports/fcp-overcooked-ego/index.html`、五组 SVG/PNG、可追溯数据及 SHA-256 manifest。每个 seed 的 training curves、reward shaping、optimization diagnostics、逐 partner/seat 结果及 seed 汇总单独保留。只有三个完整 seeds 的正式报告可以放行下一阶段。
3. 将两个新增 LBF launcher 登记到 GPU monitor 的 pending-memory reservation 名单。修改只在 Overcooked 已退出且本项目 GPU 进程为空时执行，使用已审查的修改前后 SHA-256；不改变共享预算、admission 或运行监控逻辑。
4. 依次执行 LBF population compiler profile、native-interface 与 production-shape checks，然后连续训练 12 个 self-play policies，各 10M joint environment steps，形成 36 个 checkpoints。
5. 对冻结的 LBF FCP36 pool 执行 ego compiler profile 和 production-shape checks；通过后顺序训练三个 ego seeds，各 833 updates / 99.96M steps，并分别完成 final 与 validation-selected evaluations。

配置为 `configs/fcp_scene_pipeline.json`。任何非零退出、缺失结果、源代码变更、报告不完整或显存检查失败都会阻止后续阶段。完成训练预算不表示 convergence；training-partner evaluation 不表示 held-out generalization。

## 图的证据范围

当前数据支持 FCP ego 的 learning curves、36 个训练 checkpoints 上的配对结果和三个 ego seeds 的描述性比较。初始 motivation 方案中的真实队友库 cross-play、应对组/专属约定统计及外部 4×4 diagnostic panel，需要另外的数据。当前报告保留这些证据缺口，不把训练队友结果替换成外部评测。

报告沿用紫色风格和中英切换。SVG/PNG 可单独导出；各图标注计量单位、样本数量及 final/validation-selected 区别。报告由原始记录重建，生成文件不提交至 Git；exporter、配置和执行协议提交同步。

## 启动与检查

```bash
source scripts/hsp-env.sh
envs/hsp-gpu/bin/python -B scripts/run_fcp_scene_pipeline.py \
  outputs/fcp_scene_pipeline_001 --check-inputs
envs/hsp-gpu/bin/python -u -B scripts/run_fcp_scene_pipeline.py \
  outputs/fcp_scene_pipeline_001
```

实际后台启动使用独立 session、关闭标准输入，并将输出写入同名 `.log` 文件。检查 `outputs/fcp_scene_pipeline_001/status.json` 可确定当前阶段；各阶段有独立日志和原始输出。controller 的信号处理只停止自己启动的后续子进程，不停止或修改上游 Overcooked 训练。

全部运行继续使用物理 GPU 2、共享上限 10,824 MiB，以及项目内的 cache/temp/model/output。各 LBF worker 暂申报 3,000 MiB peak，启动前与运行中仍需实测检查。compiler profile 是估计，不能替代 runtime peak 监控。

## 中断处理

controller 不自动重启失败阶段，也不覆盖已有目录。尤其在 GPU monitor 登记之后，原 Overcooked source hash 已按计划变化，应依据 `runtime_protocol.json` 和登记记录核查，再使用明确的新路径或经过验证的完整 checkpoint 恢复。不得直接重复启动旧队列，也不得将重新初始化当作 resume。
