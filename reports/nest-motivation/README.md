# NEST 实验方案骨架 / Experiment outline

紫色、中英双语、离线 HTML。页面依据[总计划书](../../docs/nest-official-motivation-plan.md)建立目录与实验大纲，预留后续结果的位置。

页面结构包括研究问题、四项待检验假设（1、2、3、5）、实验协议、三组结果图和判定标准。它不展示当前项目进度、运行状态、功能检查或下一步任务清单。附带模板中的测量与结论均为空。

计划中的 4×4 脚本网格是未来的受控诊断面板，并非真实生成队友的预设类别。假设和预期图形不作为已有实验结论。

## 打开与导出

直接打开 `index.html`；同目录保留 `styles.css`、`results.js`、`app.js`。语言按钮支持中文和 English，不依赖字体服务或 CDN。

导出可单独复制的离线文件：

```bash
envs/nest/bin/python reports/nest-motivation/export_results.py \
  --empty --output-dir outputs/nest-official-report
```

打开输出目录中的 `standalone.html` 即可。该文件内嵌 CSS、页面逻辑与空结果模板。输出目录也保留多文件版本、JSON 摘要、schema 和详细计划书。所有导出文件须位于项目的 `outputs/` 内。

## 后续填充结果

1. 将 `results.template.json` 复制到 `outputs/`，保留来源与结构字段。
2. 实验完成后填入对应图的测量值，并补齐可追溯的来源、训练种子和评估局数。
3. 在页面导入 JSON 预览，或将导出命令中的 `--empty` 替换为该 JSON 的路径。
4. 检查中文和英文下的图、统计单位、来源与结论，再用于汇报。

| 结果区域 | 数据字段 | 预留内容 |
|---|---|---|
| 图一：队友交叉配对 | `crossplay` | TrajeDi、BRDiv 各 8×8 的平均基础回报，以及可选标准误 |
| 图二：队友库统计 | `statistics` | 应对组数、每组成员数、专属约定依赖候选比例；三种单位分别展示 |
| 图三：ego 诊断 | `ego` | TrajeDi、BRDiv、合并库三个 4×4 回报矩阵与失败归因 |
| 假设判定 | `findings` | 假设 1、2、3、5 的人工审核结论；默认均为 `pending` |

`null` 表示尚无测量，`0` 表示实测零值，二者不能互换。标准误非空时，必须有对应均值；其计算口径应记录在 `source` 指向的分析材料中。

失败归因的单位是 16 个诊断格子：`strategy_uncovered`、`execution_brittle`、`unclassified`。三项必须全部为空或全部为非负整数，总数不超过 16。没有填入失败数的格子不自动记为成功。

## 数据格式与边界

数据格式为 `schema_version: 2`、`scope: official-jaxaht-reproduction`。结构仅接收官方 JaxAHT 复现路线；旧版 `experiment1/2/3` 数据不会自动转换进来。填写仓库地址不等于证实数据来源，仍需人工审核原始产物。

`provenance` 保存仓库 URL 与完整源码提交。`runs`、`protocol` 和可选的 `functionality` 仅保留数据兼容性，不在这个方案骨架中构成进度或功能检查板块。附带模板中的运行记录均为空，`functionality` 为 `null`。原始训练、功能评估及排查记录应在独立材料中管理。

图一的强对角线本身不能证明做法单一；图二每组成员数不能等同于独立做法数；有限伙伴面板上的失败不能推广到所有合理伙伴。图三无法映射的生成策略应保留未分类。阴性结果同样记录。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s tests -p test_nest_official_report.py
```

导出器与浏览器验证输入，`results.schema.json` 提供编辑器结构提示。测试检查空模板、旧格式拒绝、测量来源、标准误与均值对应、归因总数、离线导出及页面不含项目进度板块。模型、轨迹、原始训练输出和导出文件保留在项目目录中，不提交到 Git。

## English

This purple, offline bilingual page is an experiment outline with a table of contents and reserved result sections. It contains the research questions, four hypotheses (1, 2, 3, 5), the protocol, three figure groups and decision criteria. It does not display current project progress, run status, functionality checks or a task dashboard.

The bundled template contains no measurements or established findings. Later, fill the three figure groups using a reviewed schema-v2 JSON summary, with provenance, training seeds and evaluation episode counts. Export a portable `standalone.html` using the command above. `null` means unmeasured; zero is a real observation. Internal compatibility fields are retained but are not rendered as progress sections. Keep operational assessments in separate records.
