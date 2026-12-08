"use strict";

// Pure validation is also exported for offline checks; browser data is never HTML.
(function (root) {
  const STATUSES = ["planned", "validating", "training", "evaluating", "partial", "complete", "failed"];
  const CONDITIONS = ["trajectory", "strategy", "union", "nested"];
  const isObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
  const numberOrNull = (v) => v === null || (typeof v === "number" && Number.isFinite(v));
  function validateMatrix(value, rows, cols, path) {
    if (value === undefined || value === null) return;
    if (!Array.isArray(value) || value.length !== rows || value.some((r) => !Array.isArray(r) || r.length !== cols || r.some((v) => !numberOrNull(v)))) {
      throw new Error(`${path}: expected ${rows} × ${cols} finite numbers or null.`);
    }
  }
  function validateText(value, path) {
    if (value !== undefined && value !== null && typeof value !== "string" && !(isObject(value) && [value.zh, value.en].every((v) => v === undefined || typeof v === "string"))) {
      throw new Error(`${path}: expected text or {zh, en}.`);
    }
  }
  function validateResults(value) {
    if (value === null) return null;
    if (!isObject(value) || value.schema_version !== 1) throw new Error("Expected a JSON object with schema_version: 1.");
    for (const key of ["updated_at", "source"]) if (value[key] !== undefined && typeof value[key] !== "string") throw new Error(`${key}: expected text.`);
    for (let n = 1; n <= 3; n++) {
      const e = value[`experiment${n}`];
      if (e === undefined || e === null) continue;
      if (!isObject(e)) throw new Error(`experiment${n}: expected an object.`);
      if (e.status !== undefined && !STATUSES.includes(e.status)) throw new Error(`experiment${n}.status: unsupported status.`);
      if (e.seeds !== undefined && (!Array.isArray(e.seeds) || e.seeds.some((s) => !(typeof s === "string" || (typeof s === "number" && Number.isInteger(s)))) || new Set(e.seeds).size !== e.seeds.length)) throw new Error(`experiment${n}.seeds: expected distinct seed identifiers.`);
      if (e.metadata !== undefined && !isObject(e.metadata)) throw new Error(`experiment${n}.metadata: expected an object.`);
      validateText(e.finding, `experiment${n}.finding`);
    }
    const e1 = value.experiment1;
    if (e1) {
      for (const key of ["raw_returns", "normalized_returns", "standard_errors"]) validateMatrix(e1[key], 16, 20, `experiment1.${key}`);
      if (e1.standard_errors && e1.standard_errors.some((row) => row.some((v) => v !== null && v < 0))) throw new Error("Standard errors cannot be negative.");
      for (const [key, size] of [["row_labels", 16], ["column_labels", 20]]) {
        if (e1[key] !== undefined && (!Array.isArray(e1[key]) || e1[key].length !== size || e1[key].some((s) => typeof s !== "string" || s.length > 200))) throw new Error(`experiment1.${key}: expected ${size} short labels.`);
      }
      if (e1.status === "complete" && (!e1.raw_returns || e1.raw_returns.some((row) => row.some((v) => v === null)))) throw new Error("Complete experiment1 requires all 320 raw returns. Use partial while cells are missing.");
    }
    const e2 = value.experiment2;
    if (e2 && e2.metrics !== undefined) {
      if (!isObject(e2.metrics)) throw new Error("experiment2.metrics: expected an object.");
      for (const key of ["trajectory_distance", "response_loss"]) {
        const metric = e2.metrics[key];
        if (metric === undefined || metric === null) continue;
        if (!isObject(metric)) throw new Error(`experiment2.metrics.${key}: expected an object.`);
        validateText(metric.unit, `${key}.unit`);
        for (const group of ["same_strategy", "different_strategy"]) {
          const result = metric[group];
          if (result === undefined || result === null) continue;
          if (!isObject(result) || !numberOrNull(result.mean)) throw new Error(`${key}.${group}: expected {mean: number|null}.`);
          if (result.ci95 !== undefined && result.ci95 !== null && (!Array.isArray(result.ci95) || result.ci95.length !== 2 || result.ci95.some((v) => typeof v !== "number" || !Number.isFinite(v)) || result.ci95[0] > result.ci95[1])) throw new Error(`${key}.${group}.ci95: expected [lower, upper].`);
        }
      }
    }
    const e3 = value.experiment3;
    if (e3 && e3.conditions !== undefined) {
      if (!Array.isArray(e3.conditions)) throw new Error("experiment3.conditions: expected an array.");
      const used = new Set();
      for (const condition of e3.conditions) {
        if (!isObject(condition) || !CONDITIONS.includes(condition.id) || used.has(condition.id)) throw new Error("experiment3.conditions: unknown or duplicated condition id.");
        used.add(condition.id);
        for (const key of ["raw_returns", "normalized_returns"]) validateMatrix(condition[key], 4, 4, `experiment3.${condition.id}.${key}`);
        for (const key of ["coverage", "robustness"]) if (condition[key] !== undefined && !numberOrNull(condition[key])) throw new Error(`${condition.id}.${key}: expected a finite number or null.`);
        if (condition.coverage !== undefined && condition.coverage !== null && (condition.coverage < 0 || condition.coverage > 1)) throw new Error("Coverage must lie between 0 and 1.");
      }
    }
    return value;
  }
  if (typeof module !== "undefined" && module.exports) module.exports = { validateResults, validateMatrix };
  if (typeof document === "undefined") return;

  let lang = "zh", mode = "raw", data = null;
  try { lang = localStorage.getItem("nest-report-language") === "en" ? "en" : "zh"; } catch (_) { /* file:// or privacy mode */ }
  const t = (zh, en) => lang === "zh" ? zh : en;
  const byId = (id) => document.getElementById(id);
  const text = (node, value) => { node.textContent = value; };
  const localized = (value) => typeof value === "string" ? value : value && (value[lang] || value.zh || value.en) || "";
  const format = (v, digits = 2) => Number.isFinite(v) ? v.toLocaleString(lang === "zh" ? "zh-CN" : "en", { maximumFractionDigits: digits, minimumFractionDigits: digits }) : "—";
  const emptyMatrix = (rows, cols) => Array.from({ length: rows }, () => Array(cols).fill(null));
  const defaultRows = Array.from({ length: 16 }, (_, i) => `S${Math.floor(i / 4) + 1}V${i % 4 + 1}`);
  const defaultColumns = [...defaultRows.map((id) => `BR-${id}`), ...Array.from({ length: 4 }, (_, i) => `SH-S${i + 1}`)];
  let initialError = "";
  try { data = validateResults(root.NEST_RESULTS === undefined ? null : root.NEST_RESULTS); }
  catch (error) { initialError = error.message; }
  const bundledData = data;
  const translations = Array.from(document.querySelectorAll("[data-en]")).map((element) => ({ element, zh: element.textContent, en: element.dataset.en }));
  const ariaTranslations = Array.from(document.querySelectorAll("[data-aria-en]")).map((element) => ({ element, zh: element.getAttribute("aria-label"), en: element.dataset.ariaEn }));
  function element(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  }
  function statusLabel(value) {
    const labels = {
      planned: ["等待结果", "Awaiting results"], validating: ["校验中", "Validating"], training: ["训练中", "Training"],
      evaluating: ["评测中", "Evaluating"], partial: ["部分结果", "Partial results"], complete: ["结果已导入", "Results available"], failed: ["运行需检查", "Run needs attention"]
    };
    return t(...(labels[value] || labels.planned));
  }
  function updateStatus(id, exp) {
    const value = exp && exp.status || "planned";
    byId(id).dataset.status = value;
    text(byId(id), statusLabel(value));
  }
  function paint(value, maximum) {
    if (value === null || !Number.isFinite(value)) return {};
    const fraction = Math.max(0, Math.min(1, value / (maximum || 1)));
    const from = [244, 239, 249], to = [86, 50, 132];
    return { background: `rgb(${from.map((a, i) => Math.round(a + (to[i] - a) * fraction)).join(",")})`, color: fraction > 0.62 ? "#fff" : "#3e245e" };
  }
  function applyColor(node, value, maximum) { Object.assign(node.style, paint(value, maximum)); }
  function finding(id, exp) {
    text(byId(id), localized(exp && exp.finding) || t("等待实测与审核；不以预期图形代替结论。", "Awaiting measurements and review; expected patterns are not findings."));
  }
  function renderGrid() {
    const table = element("table", "setup-grid");
    const header = element("tr"); header.append(element("th", "", t("策略／做法", "Strategy / variant")));
    for (let v = 1; v <= 4; v++) header.append(element("th", "", `V${v}`));
    table.append(header);
    for (let s = 1; s <= 4; s++) {
      const row = element("tr"); const heading = element("th", "", `S${s}`); heading.scope = "row"; row.append(heading);
      for (let v = 1; v <= 4; v++) row.append(element("td", s === 4 || v === 4 ? "heldout" : "", s === 4 || v === 4 ? t("留出", "Held out") : t("训练", "Train")));
      table.append(row);
    }
    byId("training-grid").replaceChildren(table);
  }
  function renderCrossplay() {
    const exp = data && data.experiment1 || {};
    const metadata = exp.metadata || {};
    // Optional metadata must not make an otherwise valid report unusable.
    let normalizedErrors = null;
    try {
      const candidate = metadata.normalized_standard_errors;
      validateMatrix(candidate, 16, 20, "metadata.normalized_standard_errors");
      if (Array.isArray(candidate) && !candidate.some((row) => row.some((v) => v !== null && v < 0))) normalizedErrors = candidate;
    } catch (_) { /* Ignore malformed optional uncertainty; never substitute raw SE. */ }
    const errors = mode === "raw" ? exp.standard_errors : normalizedErrors;
    const matrix = exp[mode === "raw" ? "raw_returns" : "normalized_returns"] || emptyMatrix(16, 20);
    const rows = exp.row_labels || defaultRows, columns = exp.column_labels || defaultColumns;
    const values = matrix.flat().filter((v) => v !== null && Number.isFinite(v));
    const maximum = mode === "normalized" ? 1 : Math.max(1, ...values);
    const table = element("table", "matrix");
    table.setAttribute("aria-label", t("交叉配对回报", "Cross-play returns"));
    const thead = element("thead"), groups = element("tr");
    const axis = element("th", "row-label", t("队友", "Teammate")); axis.rowSpan = 2; groups.append(axis);
    const specialist = element("th", "group-head group-end", t("16 个专门伙伴", "16 specialist partners")); specialist.colSpan = 16; groups.append(specialist);
    const shared = element("th", "group-head", t("4 个共享伙伴", "4 shared partners")); shared.colSpan = 4; groups.append(shared);
    thead.append(groups);
    const labels = element("tr");
    columns.forEach((label, col) => {
      const th = element("th", `col-label${col === 15 ? " group-end" : ""}`, label.replace(/^BR-/, "").replace(/^SH-/, ""));
      th.scope = "col"; th.title = label; labels.append(th);
    });
    thead.append(labels); table.append(thead);
    const body = element("tbody");
    matrix.forEach((rowValues, row) => {
      const tr = element("tr", row % 4 === 3 && row !== 15 ? "strategy-end" : "");
      const th = element("th", "row-label", rows[row]); th.scope = "row"; tr.append(th);
      rowValues.forEach((value, col) => {
        const td = element("td", col === 15 ? "group-end" : "");
        const missing = value === null || !Number.isFinite(value), heldout = row % 4 === 3 && col >= 16;
        const button = element("button", [missing ? "missing" : "", heldout ? "heldout" : ""].filter(Boolean).join(" "), missing ? "—" : format(value, mode === "raw" ? 1 : 2));
        button.type = "button"; button.tabIndex = row === 0 && col === 0 ? 0 : -1;
        button.dataset.row = row; button.dataset.col = col;
        const se = errors ? errors[row][col] : null;
        const detail = `${rows[row]} × ${columns[col]} · ${mode === "raw" ? t("原始回报", "Raw return") : t("归一化回报", "Normalized return")}: ${missing ? t("未测或无效", "Not measured or invalid") : format(value, 4)}${Number.isFinite(se) ? ` · SE ${format(se, 4)}` : ""}${heldout ? t(" · 共享伙伴未见 V4", " · V4 unseen by shared partners") : ""}`;
        button.setAttribute("aria-label", detail); button.title = detail;
        applyColor(button, value, maximum);
        const inspect = () => { text(byId("cell-detail"), detail); };
        button.addEventListener("focus", () => {
          const previous = table.querySelector('button[tabindex="0"]');
          if (previous && previous !== button) previous.tabIndex = -1;
          button.tabIndex = 0; inspect();
        });
        button.addEventListener("mouseenter", inspect); button.addEventListener("click", inspect);
        td.append(button); tr.append(td);
      });
      body.append(tr);
    });
    table.append(body);
    table.addEventListener("keydown", (event) => {
      const button = event.target.closest("button[data-row]"); if (!button) return;
      const offsets = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] };
      if (!offsets[event.key]) return;
      event.preventDefault();
      const [dr, dc] = offsets[event.key]; const row = Math.max(0, Math.min(15, +button.dataset.row + dr)), col = Math.max(0, Math.min(19, +button.dataset.col + dc));
      const next = table.querySelector(`button[data-row="${row}"][data-col="${col}"]`);
      button.tabIndex = -1; next.tabIndex = 0; next.focus();
    });
    byId("crossplay").replaceChildren(table);
    text(byId("color-low"), "0"); text(byId("color-high"), format(maximum, mode === "raw" ? 0 : 1));
    text(byId("exp1-count"), `${values.length} / 320 ${t("格已填充", "cells populated")}`);
    const seeds = exp.seeds || [];
    let meta = seeds.length ? `${t("训练种子", "Training seeds")}: ${seeds.join(", ")}${seeds.length === 1 ? t(" · 单种子预实验", " · Single-seed pilot") : ""}` : t("首轮计划：1 个种子；尚未导入测量值。", "First planned run: one seed. No measurements imported.");
    if (metadata.eval_episodes !== undefined) meta += ` · ${metadata.eval_episodes} ${t("回合／配对", "episodes / pair")}`;
    if (Number.isFinite(metadata.requested_steps_per_partner)) meta += ` · ${t("每伙伴计划训练", "Requested training per partner")}: ${format(metadata.requested_steps_per_partner, 0)} ${t("步", "steps")}`;
    const validSeedList = (value) => Array.isArray(value) && value.every((seed) => typeof seed === "string" || (typeof seed === "number" && Number.isInteger(seed))) && new Set(value).size === value.length;
    for (const [key, zh, en] of [["tuning_seeds", "调参种子", "Tuning seeds"], ["independent_replication_seeds", "独立复核种子", "Independent replication seeds"]]) {
      if (validSeedList(metadata[key])) meta += ` · ${t(zh, en)}: ${metadata[key].length ? metadata[key].join(", ") : t("无", "None")}`;
    }
    const errorUnit = metadata.standard_error_unit;
    if (typeof errorUnit === "string" && errorUnit.trim()) {
      const trainingSeedUnits = ["training_seed", "training_seeds", "across_training_seeds", "across training-seed means; ddof=1; null for one seed"];
      meta += ` · ${t("标准误口径", "SE unit")}: ${trainingSeedUnits.includes(errorUnit) ? t("按训练种子计算（种子均值的样本标准差／√种子数；单种子不估计）", "Across training seeds (sample SD of seed means / √seed count; unavailable for one seed)") : errorUnit}`;
    }
    const stable = metadata.empirically_stable_partners, totalPartners = seeds.length * 20;
    if (totalPartners && Number.isInteger(stable) && stable >= 0 && stable <= totalPartners) meta += ` · ${t("达到预设稳定性标准的伙伴", "Partners meeting empirical stability criteria")}: ${stable} / ${totalPartners}`;
    text(byId("exp1-meta"), meta);
    const cautions = [];
    if (metadata.smoke === true) cautions.push(t("流程测试：这些数值只用于检查训练与评测是否跑通，不能作为动机验证结果。", "Smoke test: these values check the training and evaluation pipeline only; they are not evidence for the motivation claims."));
    if (metadata.convergence_validated === false) cautions.push(metadata.empirical_stability === false
      ? t("整体收敛检验未通过：部分伙伴未达到预设经验稳定性门槛，不能把完整矩阵视作最佳响应已有效。", "The overall convergence check did not pass: some partners did not meet the predefined empirical stability criteria. A complete matrix does not establish valid best responses.")
      : t("尚未验证收敛：矩阵完整不代表伙伴已收敛或达到最佳响应。", "Convergence has not been validated: a complete matrix does not establish converged partners or best responses."));
    byId("exp1-caution").hidden = cautions.length === 0;
    text(byId("exp1-caution"), cautions.join(" "));
    if (!values.length) text(byId("cell-detail"), t("等待实测矩阵；灰紫色斜线表示缺失，并非零回报。", "Awaiting a measured matrix. Hatched cells indicate missing values, not zero returns."));
    else text(byId("cell-detail"), t("选择格子或使用方向键查看对应回报。", "Select a cell or use the arrow keys to inspect its value."));
    updateStatus("exp1-status", exp);
    if (metadata.smoke === true) { text(byId("exp1-status"), t("流程测试数据", "Smoke-test data")); byId("exp1-status").dataset.status = "validating"; }
    finding("exp1-finding", exp);
  }
  function svgElement(tag, attributes, content) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    if (content !== undefined) node.textContent = content;
    return node;
  }
  function metricPanel(title, metric) {
    const panel = element("div", "metric-panel"); panel.append(element("h4", "", title));
    const unit = localized(metric && metric.unit) || t("尺度待记录", "Scale not yet recorded");
    panel.append(element("p", "small", unit));
    const groups = [metric && metric.same_strategy, metric && metric.different_strategy];
    const names = [t("同策略／不同做法", "Same strategy / new variant"), t("不同策略／同做法", "New strategy / same variant")];
    if (!groups.some((g) => g && Number.isFinite(g.mean))) {
      const empty = element("div", "metric-empty"); empty.append(element("strong", "", "—"), element("span", "", t("等待逐对评测结果", "Awaiting pairwise measurements")), element("span", "small", t("每组 24 对队友", "24 teammate pairs per group"))); panel.append(empty); return panel;
    }
    const values = groups.flatMap((g) => g && Number.isFinite(g.mean) ? [g.mean, ...(g.ci95 || [])] : []);
    const minimum = Math.min(0, ...values), maximum = Math.max(0.01, ...values), extent = maximum - minimum;
    const y = (v) => 145 - (v - minimum) / extent * 112;
    const svg = svgElement("svg", { viewBox: "0 0 420 190", role: "img", "aria-label": title });
    svg.append(svgElement("line", { x1: 42, x2: 410, y1: y(0), y2: y(0), stroke: "#cfc2da" }));
    for (const v of [minimum, maximum]) svg.append(svgElement("text", { x: 36, y: y(v) + 4, "text-anchor": "end", fill: "#796c83", "font-size": "11" }, format(v)));
    groups.forEach((group, index) => {
      const x = index ? 290 : 130;
      if (group && Number.isFinite(group.mean)) {
        svg.append(svgElement("rect", { x: x - 36, y: Math.min(y(group.mean), y(0)), width: 72, height: Math.max(1, Math.abs(y(group.mean) - y(0))), fill: index ? "#563284" : "#bca0d3", rx: 3 }));
        if (group.ci95) {
          const [low, high] = group.ci95;
          svg.append(svgElement("line", { x1: x, x2: x, y1: y(low), y2: y(high), stroke: "#292139", "stroke-width": 1.5 }));
          for (const bound of [low, high]) svg.append(svgElement("line", { x1: x - 6, x2: x + 6, y1: y(bound), y2: y(bound), stroke: "#292139" }));
        }
        svg.append(svgElement("text", { x, y: Math.max(14, y(Math.max(group.mean, ...(group.ci95 || [group.mean]))) - 8), "text-anchor": "middle", fill: "#3e245e", "font-size": 13 }, format(group.mean)));
      } else svg.append(svgElement("text", { x, y: 90, "text-anchor": "middle", fill: "#796c83" }, "—"));
      const parts = names[index].split(lang === "zh" ? "／" : " / ");
      parts.forEach((part, line) => svg.append(svgElement("text", { x, y: 165 + 14 * line, "text-anchor": "middle", fill: "#62546e", "font-size": 11 }, part)));
    });
    panel.append(svg, element("p", "small", t("误差线仅在数据提供 95% 区间时显示。", "Error bars appear only when 95% intervals are supplied.")));
    return panel;
  }
  function renderMetrics() {
    const exp = data && data.experiment2 || {}, metrics = exp.metrics || {};
    byId("metric-comparison").replaceChildren(metricPanel(t("轨迹距离", "Trajectory distance"), metrics.trajectory_distance), metricPanel(t("共享伙伴的应对损失", "Shared-partner response loss"), metrics.response_loss));
    updateStatus("exp2-status", exp); finding("exp2-finding", exp);
  }
  function renderPopulations() {
    const exp = data && data.experiment3 || {}, conditions = exp.conditions || [];
    const definitions = [
      ["trajectory", t("(a) 轨迹式", "(a) Trajectory-style"), "S1 × V1–V3", 3],
      ["strategy", t("(b) 策略式", "(b) Strategy-style"), "S1–S3 × V1", 3],
      ["union", t("(c) 并列合并", "(c) Flat union"), t("(a) ∪ (b)，去重", "(a) ∪ (b), deduplicated"), 5],
      ["nested", t("(d) 嵌套", "(d) Nested"), "S1–S3 × V1–V3", 9]
    ];
    const maximum = Math.max(1, ...conditions.flatMap((condition) => (condition.raw_returns || []).flat()).filter(Number.isFinite));
    const cards = definitions.map(([id, title, composition, count]) => {
      const result = conditions.find((c) => c.id === id) || {}, matrix = result.raw_returns || emptyMatrix(4, 4);
      const card = element("div", "population-card"); card.append(element("h4", "", title), element("p", "composition", `${composition} · ${count} ${t("个队友", "teammates")}`));
      const table = element("table", "mini-matrix"); table.setAttribute("aria-label", `${title} · ${t("原始回报", "raw return")}`);
      const head = element("tr"); head.append(element("th", "", "")); for (let v = 1; v <= 4; v++) head.append(element("th", "", `V${v}`)); table.append(head);
      matrix.forEach((values, row) => {
        const tr = element("tr"); const th = element("th", "", `S${row + 1}`); th.scope = "row"; tr.append(th);
        values.forEach((value, col) => {
          const missing = value === null || !Number.isFinite(value);
          const td = element("td", `${missing ? "missing " : ""}${row === 3 || col === 3 ? "heldout" : ""}`, missing ? "—" : format(value, 1));
          td.title = `S${row + 1}V${col + 1}: ${missing ? t("未测或无效", "Not measured or invalid") : format(value, 4)}`; applyColor(td, value, maximum); tr.append(td);
        }); table.append(tr);
      });
      card.append(table);
      const metrics = element("div", "mini-metrics");
      for (const [key, label] of [["coverage", t("策略覆盖率", "Strategy coverage")], ["robustness", t("执行稳健度", "Execution robustness")]]) {
        const row = element("div"); row.append(element("span", "", label), element("b", "", Number.isFinite(result[key]) ? `${format(result[key] * 100, 1)}%` : "—")); metrics.append(row);
      }
      card.append(metrics); return card;
    });
    byId("population-results").replaceChildren(...cards); updateStatus("exp3-status", exp); finding("exp3-finding", exp);
  }
  function renderProvenance() {
    const parts = [];
    if (data && data.source) parts.push(`${t("来源", "Source")}: ${data.source}`);
    if (data && data.updated_at) parts.push(`${t("更新时间", "Updated")}: ${data.updated_at}`);
    const metadata = data && data.experiment1 && data.experiment1.metadata;
    if (metadata && metadata.run_dir) parts.push(`${t("运行目录", "Run directory")}: ${metadata.run_dir}`);
    text(byId("data-provenance"), parts.join(" · ") || t("尚未导入结果。当前页面是待填充的实验汇报骨架。", "No results imported. This page is a report scaffold awaiting measured evidence."));
  }
  function render() {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    document.title = t("NEST · 动机验证实验", "NEST · Motivation Study");
    translations.forEach(({ element, zh, en }) => text(element, lang === "zh" ? zh : en));
    ariaTranslations.forEach(({ element, zh, en }) => element.setAttribute("aria-label", lang === "zh" ? zh : en));
    byId("lang-zh").setAttribute("aria-pressed", String(lang === "zh")); byId("lang-en").setAttribute("aria-pressed", String(lang === "en"));
    byId("mode-raw").setAttribute("aria-pressed", String(mode === "raw")); byId("mode-normalized").setAttribute("aria-pressed", String(mode === "normalized"));
    renderGrid(); renderCrossplay(); renderMetrics(); renderPopulations(); renderProvenance();
  }
  for (const choice of ["zh", "en"]) byId(`lang-${choice}`).addEventListener("click", () => {
    lang = choice; try { localStorage.setItem("nest-report-language", lang); } catch (_) { /* local persistence optional */ } render();
    if (byId("import-status").textContent && !byId("import-status").classList.contains("error")) text(byId("import-status"), t("显示语言已切换；测量数据保持不变。", "Display language changed; measurements are unchanged."));
  });
  for (const choice of ["raw", "normalized"]) byId(`mode-${choice}`).addEventListener("click", () => { mode = choice; render(); });
  byId("choose-results").addEventListener("click", () => byId("import-results").click());
  byId("import-results").addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0]; if (!file) return;
    try {
      if (file.size > 10 * 1024 * 1024) throw new Error(t("结果文件超过 10 MiB，请只导入汇总数据。", "Results file exceeds 10 MiB; import summary data only."));
      const candidate = validateResults(JSON.parse(await file.text()));
      if (candidate === null) throw new Error(t("导入文件必须是结果对象。", "Imported file must contain a results object."));
      data = candidate; render(); byId("import-status").classList.remove("error");
      text(byId("import-status"), t(`已导入 ${file.name}。仅更新当前页面；持久保存请使用导出工具。`, `Imported ${file.name}. This changes the current page only; use the export tool to save the report.`));
    } catch (error) {
      byId("import-status").classList.add("error"); text(byId("import-status"), `${t("导入失败，保留原数据", "Import failed; previous data retained")}: ${error.message}`);
    } finally { event.target.value = ""; }
  });
  byId("reset-results").addEventListener("click", () => { data = bundledData; render(); byId("import-status").classList.remove("error"); text(byId("import-status"), t("已恢复随页面提供的数据。", "Restored data bundled with this page.")); });
  render();
  if (initialError) { byId("import-status").classList.add("error"); text(byId("import-status"), `${t("随页数据无效，已显示空态", "Bundled data invalid; showing empty states")}: ${initialError}`); }
})(typeof window === "undefined" ? globalThis : window);
