# NEST motivation report

本目录是离线、无构建的中英文实验汇报骨架。直接用浏览器打开 `index.html`，右上角切换中文／English。紫色色调沿用项目既有的 Fastap 公式复习页。没有外部字体、CDN、网络请求或第三方脚本；页面不依赖 HTTP 服务。

The report is a buildless, offline bilingual page. Open `index.html` in a browser and switch between Chinese and English. Both languages use exactly the same measurements. Missing results remain visibly empty and are never converted to zero.

## 文件

- `index.html`：三个 challenge 的汇报内容、图表容器、训练／测试口径。
- `styles.css`：紫色风格、移动端布局与打印样式。
- `app.js`：中英文切换、矩阵／图表渲染、JSON 导入校验。
- `results.js`：模板中为 `window.NEST_RESULTS = null`，不包含虚构结果。
- `results.schema.json`：结果数据的 JSON Schema。
- `export_results.py`：将真实汇总数据与静态页面打包到项目 `outputs/` 下。

## 持久填充结果

训练程序生成符合下面接口的 `report-results.json` 后，在项目根目录运行：

```bash
python3 -B reports/nest-motivation/export_results.py \
  outputs/<run>/report-results.json \
  --output-dir outputs/<run>/report
```

打开 `outputs/<run>/report/index.html` 即可看到填充后的中英双语汇报。每次还会生成 **`standalone.html` 单文件版本**：CSS、JavaScript 和结果均安全内嵌，可只复制这一份文件到 Mac 桌面后双击打开，图表、语言切换和 JSON 导入都不需要额外文件或网络。可选的“查看实验方案”链接指向同目录 `experiment-plan.md`；不复制方案文件不会影响页面主要功能。

导出工具只接受项目 `outputs/` 内的目标目录，避免把实验数据写入需要提交的模板。以后数据更新时重跑相同命令即可。导出不含任何测量值的单文件骨架：

```bash
python3 -B reports/nest-motivation/export_results.py --empty \
  --output-dir outputs/nest_report_scaffold_20261208
```

页面中的“导入结果 JSON”只改变当前浏览器页面，不写入磁盘；刷新后会恢复随页 `results.js`。输入文件上限为 10 MiB，适合汇总数据，不用于上传逐回合轨迹。“恢复随页数据”可撤销本次导入。数据无需上传到任何服务器。

## 实验一的数据契约

```json
{
  "schema_version": 1,
  "updated_at": "2026-12-08T18:00:00+08:00",
  "source": "outputs/<run>/crossplay.json",
  "experiment1": {
    "status": "training",
    "seeds": [7],
    "row_labels": ["S1V1", "S1V2", "S1V3", "S1V4", "S2V1", "S2V2", "S2V3", "S2V4", "S3V1", "S3V2", "S3V3", "S3V4", "S4V1", "S4V2", "S4V3", "S4V4"],
    "column_labels": ["BR-S1V1", "BR-S1V2", "BR-S1V3", "BR-S1V4", "BR-S2V1", "BR-S2V2", "BR-S2V3", "BR-S2V4", "BR-S3V1", "BR-S3V2", "BR-S3V3", "BR-S3V4", "BR-S4V1", "BR-S4V2", "BR-S4V3", "BR-S4V4", "SH-S1", "SH-S2", "SH-S3", "SH-S4"],
    "raw_returns": null,
    "normalized_returns": null,
    "standard_errors": null,
    "finding": null,
    "metadata": {
      "run_dir": "outputs/<run>",
      "training_steps": null,
      "requested_steps_per_partner": 10000000,
      "convergence_validated": false,
      "smoke": false,
      "eval_episodes": 100,
      "normalization_note": "Divide each row by its measured specialist return; an invalid denominator yields null."
    }
  },
  "experiment2": null,
  "experiment3": null
}
```

上例仅演示接口，时间、路径及运行状态需要替换为真实信息。模板本身不预载这份示例。

- `raw_returns`、`normalized_returns`、`standard_errors` 为 **16 行 × 20 列**二维数组，元素是有限数值或 `null`；没有整张矩阵时字段可省略或设 `null`。
- 行固定为 S1V1 到 S4V4；前 16 列为对应专门伙伴，最后 4 列为共享伙伴。自定义 label 仅修改显示名称，不改变这个顺序。
- 未测格子和无效归一化结果用 `null`，不能用 0。原始回报 0 是有效测量值。
- `status` 可为 `planned`、`validating`、`training`、`evaluating`、`partial`、`complete`、`failed`。实验一只有所有 320 个原始均值都存在时才能标 `complete`；“complete”仅表示结果矩阵完整，不代表假设得到支持或训练已经收敛。
- `seeds` 记录独立训练种子。只有一个种子时自动显示“单种子预实验”。`standard_errors` 是原始回报标准误，必须明确是跨评测回合还是跨训练种子；页面只展示提供的数值，不自动制造跨种子统计。
- `finding` 可以为 `null` 或 `{"zh":"经审核的中文结论","en":"Reviewed finding in English"}`。页面不会根据矩阵颜色自动判断支持 NEST。
- `metadata` 保存任意可 JSON 序列化的运行信息。建议包括代码版本、环境版本、动作选择规则、评测开局、脚本清单路径、检查点、真实训练步数与归一化有效性说明。
- `metadata.requested_steps_per_partner` 显示每个伙伴计划的训练步数，不冒充实际完成步数；`convergence_validated: false` 明确显示“尚未验证收敛”，矩阵完整与训练收敛是两件事；`smoke: true` 将状态和提示明确标为“流程测试”，不作为科学结论。

### 多种子结果与统计口径

多种子汇总继续使用同一份 16×20 数据结构。以下可选 `metadata` 字段会显示在图 1 的元信息中；缺失字段不会自动推断：

- `tuning_seeds`、`independent_replication_seeds`：分别记录参与调参的训练种子和参数冻结后的独立复核种子，格式为不重复的整数或字符串数组。页面分别标注“调参种子”和“独立复核种子”，不把调参结果冒充独立验证。
- `standard_error_unit`：记录标准误的统计单位。汇总器当前输出 `"across training-seed means; ddof=1; null for one seed"`，页面双语显示为按训练种子计算：先求每个种子的评测均值，再取这些均值的样本标准差除以种子数平方根；仅一个种子时标准误为 `null`。评测回合数不能替代独立训练种子数。其他非空字符串按原文显示。
- `empirically_stable_partners`：达到预先设定经验稳定性条件的伙伴数量，显示为该数量／`seeds.length × 20`；仅接受不超过总数的非负整数。满足有限预算下的稳定性条件不代表数学意义的最优响应，`convergence_validated: false` 的全局警告仍然保留。
- `normalized_standard_errors`：可选的 16×20 归一化回报标准误矩阵，元素必须为非负有限数或 `null`。归一化视图只读取该矩阵，原始视图仍读取 `experiment1.standard_errors`；不能用原始回报的标准误替代归一化标准误。整张可选矩阵格式错误时页面忽略它，不影响已有回报显示；缺失值不显示标准误。

聚合统计必须由分析脚本根据实测逐种子数据生成。页面只负责展示，不根据颜色或均值反推稳定性，也不制造标准误。

## 实验二与三的扩展接口

实验二使用两个各自标明尺度的面板，避免不同量纲的数值直接比较：

```json
{
  "status": "planned",
  "seeds": [],
  "metrics": {
    "trajectory_distance": {
      "unit": {"zh": "标准化特征上的 MMD", "en": "MMD on standardized features"},
      "same_strategy": {"mean": null, "ci95": null},
      "different_strategy": {"mean": null, "ci95": null}
    },
    "response_loss": {
      "unit": {"zh": "归一化回报损失", "en": "Normalized return loss"},
      "same_strategy": {"mean": null, "ci95": null},
      "different_strategy": {"mean": null, "ci95": null}
    }
  },
  "finding": null
}
```

将该对象放在 `experiment2`。`ci95` 提供时是 `[下限, 上限]`；没有有效区间就保留 `null`。每组逐对原始数据和统计方法仍保存在原始运行目录，而非仅保留两根柱子。

实验三的 `conditions` 包含 `trajectory`、`strategy`、`union`、`nested` 四种唯一 ID；每种条件可以逐步补充：

```json
{
  "status": "planned",
  "seeds": [],
  "conditions": [
    {"id": "trajectory", "raw_returns": null, "normalized_returns": null, "coverage": null, "robustness": null},
    {"id": "strategy", "raw_returns": null, "normalized_returns": null, "coverage": null, "robustness": null},
    {"id": "union", "raw_returns": null, "normalized_returns": null, "coverage": null, "robustness": null},
    {"id": "nested", "raw_returns": null, "normalized_returns": null, "coverage": null, "robustness": null}
  ],
  "finding": null
}
```

每张矩阵为 4×4，行是 S1–S4，列是 V1–V4。四张图的原始回报共享色阶，便于横向比较。`coverage` 是 0–1 的比例；`robustness` 按实验预先规定的比率填写，页面统一显示百分数。统计口径和阈值记录在 `metadata`，不得把缺失指标写成 0。

## 交互与无障碍

实验一支持原始／归一化切换；选中格子后可用方向键移动，逐格显示准确回报。缺失格使用斜线和破折号，未见做法采用虚线边界，颜色之外也能辨别状态。图表所在区域可横向滚动；窄屏与打印有独立布局。语言选择在浏览器允许时仅保存到本地偏好，不保存上传的结果数据。
