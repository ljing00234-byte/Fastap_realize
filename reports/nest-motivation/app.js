/* Offline NEST report. Imported values are rendered as text, never HTML. */
(function () {
  "use strict";

  const METHODS = ["trajedi", "brdiv"];
  const EGOS = ["trajedi", "brdiv", "union"];
  const RUNS = ["brdiv", "trajedi", "ego_trajedi", "ego_brdiv", "ego_union"];
  const MATRIX_FIELDS = ["values", "standard_errors", "seeds", "episodes_per_cell", "source"];
  const FAILURE_KEYS = ["strategy_uncovered", "execution_brittle", "unclassified"];
  const FINDING_KEYS = ["1", "2", "3", "5"];
  const STATUSES = ["planned", "running", "complete", "failed"];
  const FINDINGS = ["pending", "supported", "not_supported", "inconclusive"];
  const REPOSITORY = "https://github.com/LARG/jax-aht";
  const isObject = value => value !== null && typeof value === "object" && !Array.isArray(value);
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const integer = (value, minimum = 0) => Number.isInteger(value) && value >= minimum;

  function assert(condition, message) {
    if (!condition) throw new Error(message);
  }
  function exactKeys(value, expected, label) {
    assert(isObject(value), label + " must be an object");
    const actual = Object.keys(value).sort();
    const keys = expected.slice().sort();
    assert(actual.length === keys.length && actual.every((key, i) => key === keys[i]),
      label + " must contain exactly: " + keys.join(", "));
  }
  function nullableText(value, label) {
    assert(value === null || typeof value === "string", label + " must be text or null");
  }
  function validSeeds(value, label) {
    assert(Array.isArray(value) && value.every(seed => integer(seed)) && new Set(value).size === value.length,
      label + " must contain distinct nonnegative integer seeds");
  }
  function matrix(value, size, label, nonnegative = false) {
    if (value === null) return;
    assert(Array.isArray(value) && value.length === size && value.every(row =>
      Array.isArray(row) && row.length === size && row.every(cell =>
        cell === null || (finite(cell) && (!nonnegative || cell >= 0)))),
    label + " must contain " + size + " rows and columns of finite numbers or null");
  }
  function measuredMatrix(block, size, label) {
    matrix(block.values, size, label + ".values");
    matrix(block.standard_errors, size, label + ".standard_errors", true);
    validSeeds(block.seeds, label + ".seeds");
    assert(block.episodes_per_cell === null || integer(block.episodes_per_cell, 1),
      label + ".episodes_per_cell must be a positive integer or null");
    nullableText(block.source, label + ".source");
    if (block.standard_errors !== null) {
      block.standard_errors.forEach((row, i) => row.forEach((value, j) => {
        assert(value === null || (block.values !== null && block.values[i][j] !== null),
          label + ": standard errors require measured values at the same cells");
      }));
    }
    const hasMeasurements = block.values !== null && block.values.some(row => row.some(cell => cell !== null));
    if (hasMeasurements) {
      assert(block.seeds.length > 0 && block.episodes_per_cell !== null &&
        typeof block.source === "string" && block.source.trim().length > 0,
      label + ": measurements require source, seeds and episodes_per_cell");
    }
  }
  function validateResults(data) {
    assert(isObject(data) && data.schema_version === 2,
      "Expected schema_version: 2; legacy controlled/script results are not accepted");
    exactKeys(data, ["schema_version", "scope", "updated_at", "provenance", "runs", "protocol",
      "crossplay", "statistics", "ego", "findings"].concat(Object.prototype.hasOwnProperty.call(data, "functionality") ? ["functionality"] : []), "report");
    assert(data.scope === "official-jaxaht-reproduction", "scope must be official-jaxaht-reproduction");
    assert(typeof data.updated_at === "string" && data.updated_at.trim().length > 0, "updated_at must be nonempty text");
    exactKeys(data.provenance, ["repository", "commit"], "provenance");
    assert(data.provenance.repository === REPOSITORY, "Expected the official JaxAHT repository");
    assert(typeof data.provenance.commit === "string" && /^[0-9a-f]{40}$/.test(data.provenance.commit),
      "provenance.commit must be a full lowercase Git SHA");
    exactKeys(data.runs, RUNS, "runs");
    RUNS.forEach(name => {
      const run = data.runs[name];
      const label = "runs." + name;
      exactKeys(run, ["status", "completed_seeds", "population_size", "actual_steps", "seconds", "convergence_verified", "artifact"], label);
      assert(STATUSES.includes(run.status), label + ".status is invalid");
      validSeeds(run.completed_seeds, label + ".completed_seeds");
      assert(run.population_size === (name === "ego_union" ? 16 : 8), label + ".population_size is invalid");
      assert(run.actual_steps === null || integer(run.actual_steps, 1), label + ".actual_steps must be a positive integer or null");
      assert(run.seconds === null || (finite(run.seconds) && run.seconds >= 0), label + ".seconds must be nonnegative or null");
      assert(typeof run.convergence_verified === "boolean", label + ".convergence_verified must be boolean");
      nullableText(run.artifact, label + ".artifact");
      if (run.status === "complete") {
        assert(run.completed_seeds.length > 0 && run.actual_steps !== null && typeof run.artifact === "string" && run.artifact.trim().length > 0,
          label + ": complete requires steps, completed_seeds and an artifact reference");
      }
    });
    exactKeys(data.protocol, ["matched_generation_steps", "paper_alignment_verified", "diagnostic_panel_calibrated", "thresholds_registered"], "protocol");
    assert(data.protocol.matched_generation_steps === null || integer(data.protocol.matched_generation_steps, 1),
      "protocol.matched_generation_steps must be a positive integer or null");
    ["paper_alignment_verified", "diagnostic_panel_calibrated", "thresholds_registered"].forEach(key => {
      assert(typeof data.protocol[key] === "boolean", "protocol." + key + " must be boolean");
    });
    exactKeys(data.crossplay, METHODS, "crossplay");
    METHODS.forEach(name => {
      exactKeys(data.crossplay[name], MATRIX_FIELDS, "crossplay." + name);
      measuredMatrix(data.crossplay[name], 8, "crossplay." + name);
    });
    exactKeys(data.statistics, METHODS, "statistics");
    METHODS.forEach(name => {
      const block = data.statistics[name];
      const label = "statistics." + name;
      const keys = ["strategy_count", "members_per_group", "partner_specific_fraction"];
      exactKeys(block, keys.concat(["source"]), label);
      nullableText(block.source, label + ".source");
      keys.forEach(key => {
        const low = key === "members_per_group" ? 1 : 0;
        const high = key === "partner_specific_fraction" ? 1 : 8;
        assert(block[key] === null || (finite(block[key]) && block[key] >= low && block[key] <= high),
          label + "." + key + " must be between " + low + " and " + high + ", or null");
      });
      if (keys.some(key => block[key] !== null)) {
        assert(typeof block.source === "string" && block.source.trim().length > 0, label + ": measurements require source");
      }
    });
    exactKeys(data.ego, EGOS, "ego");
    EGOS.forEach(name => {
      const block = data.ego[name];
      const label = "ego." + name;
      exactKeys(block, MATRIX_FIELDS.concat(["failures"]), label);
      measuredMatrix(block, 4, label);
      exactKeys(block.failures, FAILURE_KEYS, label + ".failures");
      const counts = FAILURE_KEYS.map(key => block.failures[key]);
      if (counts.some(count => count !== null)) {
        assert(counts.every(count => integer(count)) && counts.reduce((a, b) => a + b, 0) <= 16,
          label + ".failures must be all null, or nonnegative integer counts summing to at most 16");
        assert(typeof block.source === "string" && block.source.trim().length > 0, label + ".failures requires source");
      }
    });
    exactKeys(data.findings, FINDING_KEYS, "findings");
    assert(FINDING_KEYS.every(key => FINDINGS.includes(data.findings[key])), "findings contains an unsupported status");
    if (data.functionality !== undefined && data.functionality !== null) {
      const block = data.functionality;
      exactKeys(block, ["checked_at", "evaluation_seed", "episodes_per_member", "source", "interface_checks_passed", "rows"], "functionality");
      assert(typeof block.checked_at === "string" && block.checked_at.trim().length > 0, "functionality.checked_at must be nonempty text");
      assert(integer(block.evaluation_seed), "functionality.evaluation_seed must be a nonnegative integer");
      assert(integer(block.episodes_per_member, 1), "functionality.episodes_per_member must be a positive integer");
      assert(typeof block.source === "string" && block.source.trim().length > 0, "functionality.source must be nonempty text");
      assert(typeof block.interface_checks_passed === "boolean", "functionality.interface_checks_passed must be boolean");
      assert(Array.isArray(block.rows) && block.rows.length === 8, "functionality.rows must contain eight members");
      const seen = new Set();
      block.rows.forEach(row => {
        exactKeys(row, ["member", "official_mean_return", "official_positive_episodes", "empty_mean_return", "empty_positive_episodes", "empty_onion_in_pot"], "functionality.row");
        assert(integer(row.member) && row.member < 8 && !seen.has(row.member), "functionality members must be distinct integers from 0 to 7");
        seen.add(row.member);
        ["official_mean_return", "empty_mean_return"].forEach(key => assert(finite(row[key]), "functionality." + key + " must be finite"));
        ["official_positive_episodes", "empty_positive_episodes"].forEach(key => assert(integer(row[key]) && row[key] <= block.episodes_per_member, "functionality." + key + " must be an episode count"));
        assert(finite(row.empty_onion_in_pot) && row.empty_onion_in_pot >= 0, "functionality.empty_onion_in_pot must be nonnegative");
      });
    }
    return data;
  }

  if (typeof module !== "undefined" && module.exports) module.exports = { validateResults };
  if (typeof document === "undefined" || typeof window === "undefined") return;

  let language = "zh";
  let data;
  let bundled;
  let importedName = null;
  let importMessage = null;
  const t = (zh, en) => language === "zh" ? zh : en;
  const names = { trajedi: "TrajeDi", brdiv: "BRDiv", union: "Union" };
  const $ = id => document.getElementById(id);
  const number = (value, digits = 0) => value === null ? "—" : value.toLocaleString(language === "zh" ? "zh-CN" : "en-US", { maximumFractionDigits: digits });
  const clone = value => JSON.parse(JSON.stringify(value));
  function node(tag, className, content) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (content !== undefined) el.textContent = content;
    return el;
  }
  function append(parent, ...children) {
    children.forEach(child => parent.appendChild(child));
    return parent;
  }
  function replace(id, ...children) {
    const parent = $(id);
    if (parent) parent.replaceChildren(...children);
  }
  function methodName(name) { return name === "union" ? t("合并队友库", "Union") : names[name]; }
  function badge(text, status = "pending") { return node("span", "status-badge " + status, text); }
  function measuredValues(collection) {
    return Object.values(collection).flatMap(block => block.values === null ? [] : block.values.flat().filter(value => value !== null));
  }
  function commonScale(collection) {
    const values = measuredValues(collection);
    return values.length ? { min: Math.min(0, ...values), max: Math.max(0, ...values) } : null;
  }
  function color(value, scale) {
    const ratio = scale.max === scale.min ? 0 : (value - scale.min) / (scale.max - scale.min);
    const low = [245, 239, 250], high = [86, 50, 132];
    return { background: "rgb(" + low.map((v, i) => Math.round(v + (high[i] - v) * ratio)).join(",") + ")", foreground: ratio > .58 ? "#ffffff" : "#563284" };
  }
  function renderMatrix(name, block, size, scale, ego) {
    const card = node("article", "chart-card");
    const measured = block.values === null ? 0 : block.values.flat().filter(value => value !== null).length;
    append(card, append(node("div", "card-header"), node("h4", "", methodName(name) + (ego ? " ego" : "")),
      badge(measured ? t("已测量 ", "Measured ") + measured + "/" + size * size : t("结果待填", "Results to be filled"), measured ? "complete" : "pending")));
    const wrap = node("div", "table-scroll");
    const table = node("table", "heatmap-table");
    table.setAttribute("aria-label", methodName(name) + " " + (ego ? t("4×4 外部诊断回报", "4 by 4 external diagnostic returns") : t("8×8 内部交叉配对回报", "8 by 8 internal cross-play returns")));
    const header = node("tr");
    const corner = node("th", "", ego ? "S / E" : "T / P");
    corner.scope = "col";
    header.appendChild(corner);
    for (let col = 0; col < size; col++) {
      const th = node("th", "", (ego ? "E" : "P") + (col + 1));
      th.scope = "col";
      header.appendChild(th);
    }
    table.appendChild(append(node("thead"), header));
    const body = node("tbody");
    for (let row = 0; row < size; row++) {
      const tr = node("tr");
      const th = node("th", "", (ego ? "S" : "T") + (row + 1));
      th.scope = "row";
      tr.appendChild(th);
      for (let col = 0; col < size; col++) {
        const value = block.values === null ? null : block.values[row][col];
        const error = block.standard_errors === null ? null : block.standard_errors[row][col];
        const cell = node("td", "heat-cell" + (value === null ? " missing" : ""));
        cell.appendChild(node("span", "cell-value", number(value, 1)));
        let label = (ego ? "S" : "T") + (row + 1) + " × " + (ego ? "E" : "P") + (col + 1) + ": ";
        label += value === null ? t("尚未测量，不代表零分或失败", "Not measured; not zero or failure") : t("回报 ", "Return ") + number(value, 2);
        if (error !== null) label += t("；标准误 ", "; standard error ") + number(error, 2);
        cell.title = label;
        cell.setAttribute("aria-label", label);
        if (value !== null && scale) {
          const colors = color(value, scale);
          cell.style.backgroundColor = colors.background;
          cell.style.color = colors.foreground;
        }
        tr.appendChild(cell);
      }
      body.appendChild(tr);
    }
    table.appendChild(body);
    wrap.appendChild(table);
    card.appendChild(wrap);
    const legend = node("div", "legend");
    if (scale) append(legend, node("span", "", number(scale.min, 1)), node("span", "legend-gradient"), node("span", "", number(scale.max, 1)), node("span", "", t("同组统一色阶", "Shared scale")));
    else append(legend, node("span", "", t("— = 尚未测量；不是 0 分", "— = unmeasured; not zero")));
    card.appendChild(legend);
    const caption = measured ? t("训练种子：", "Training seeds: ") + block.seeds.join(", ") + t(" · 每格回合数：", " · Episodes/cell: ") + number(block.episodes_per_cell) : t("结果待填。", "Results to be filled.");
    append(card, node("p", "chart-caption", caption));
    if (block.source) append(card, node("p", "chart-caption source-path", t("来源：", "Source: ") + block.source));
    return card;
  }
  function renderCrossplay() {
    const scale = commonScale(data.crossplay);
    replace("crossplay-panels", ...METHODS.map(name => renderMatrix(name, data.crossplay[name], 8, scale, false)));
  }
  function renderStatistics() {
    const definitions = [
      ["strategy_count", t("应对策略组数", "Response groups"), t("单位：组 · 0–8", "Unit: groups · 0–8"), 8],
      ["members_per_group", t("每个应对组的成员数", "Members per response group"), t("单位：人 / 组 · 做法覆盖代理", "Unit: members/group · Execution-coverage proxy"), 8],
      ["partner_specific_fraction", t("特殊约定候选比例", "Special-convention candidate fraction"), t("单位：百分比 · 0–100%", "Unit: percent · 0–100%"), 1]
    ];
    const cards = definitions.map(([key, title, unit, max]) => {
      const card = append(node("article", "chart-card"), node("h4", "", title), node("p", "stat-unit", unit));
      METHODS.forEach(name => {
        const value = data.statistics[name][key];
        const label = value === null ? "—" : key === "partner_specific_fraction" ? number(value * 100, 1) + "%" : number(value, 2);
        const track = node("div", "bar-track" + (value === null ? " unmeasured-track" : ""));
        if (value !== null) {
          const fill = node("div", "bar-fill");
          fill.style.width = (value / max * 100) + "%";
          fill.style.backgroundColor = name === "trajedi" ? "#b095c6" : "#65408b";
          track.appendChild(fill);
        }
        append(card, append(node("div", "stat-row"), node("span", "", methodName(name)), track, node("strong", "", label)));
      });
      append(card, node("p", "chart-caption", t("缺失值显示为 —，不参与比较。", "Missing values are shown as — and excluded from comparisons.")));
      METHODS.forEach(name => {
        if (data.statistics[name].source) append(card, node("p", "chart-caption source-path", methodName(name) + t(" 来源：", " source: ") + data.statistics[name].source));
      });
      return card;
    });
    replace("strategy-statistics", ...cards);
  }
  function renderEgos() {
    const scale = commonScale(data.ego);
    replace("ego-panels", ...EGOS.map(name => renderMatrix(name, data.ego[name], 4, scale, true)));
    const rows = EGOS.map(name => {
      const counts = data.ego[name].failures;
      const measured = FAILURE_KEYS.every(key => counts[key] !== null);
      const track = node("div", "bar-track" + (measured ? "" : " unmeasured-track"));
      const row = node("div", "failure-row");
      const labels = [t("策略覆盖不足", "Strategy uncovered"), t("执行不稳健", "Execution brittle"), t("未分类", "Unclassified")];
      if (measured) {
        FAILURE_KEYS.forEach((key, i) => {
          const segment = node("div", "failure-segment " + ["coverage", "execution", "unclassified"][i]);
          segment.style.width = (counts[key] / 16 * 100) + "%";
          segment.title = labels[i] + ": " + counts[key];
          if (counts[key] > 0) segment.textContent = counts[key];
          track.appendChild(segment);
        });
      }
      append(row, node("span", "", methodName(name)), track, node("span", "", measured ? FAILURE_KEYS.reduce((sum, key) => sum + counts[key], 0) + "/16" : "—"));
      row.setAttribute("aria-label", methodName(name) + ": " + (measured ? FAILURE_KEYS.map((key, i) => labels[i] + " " + counts[key]).join("; ") : t("尚未归因，不代表零次失败", "Not classified; not zero failures")));
      return row;
    });
    const legend = node("div", "legend failure-legend");
    [["#65408b", t("策略覆盖不足", "Strategy uncovered")], ["#a888c1", t("执行不稳健", "Execution brittle")], ["#ded3e8", t("未分类", "Unclassified")]].forEach(([c, label]) => {
      const swatch = node("span", "legend-swatch"); swatch.style.backgroundColor = c;
      append(legend, swatch, node("span", "", label));
    });
    replace("failure-bars", ...rows, legend, node("p", "chart-caption", t("分母为 16 个脚本测试格。空白条表示尚未归因；已归因条中未填色部分不自动记为成功。", "The denominator is 16 scripted test cells. Empty tracks are unclassified; unused space in measured tracks is not automatically counted as success.")));
  }
  function renderImportStatus() {
    const target = $("import-status");
    if (!target) return;
    target.classList.toggle("error", Boolean(importMessage && importMessage.error));
    if (!importMessage) target.textContent = t("仅接受官方复现 v2 数据；旧受控实验与自实现格式不兼容。", "Accepts official-reproduction v2 data only; legacy controlled and custom-implementation formats are incompatible.");
    else if (importMessage.error) target.textContent = t("导入失败：", "Import failed: ") + importMessage.error;
    else if (importMessage.kind === "import") target.textContent = t("已导入：", "Imported: ") + importedName + t("。数据仅保留在当前页面。", ". Data is held in this page only.");
    else if (importMessage.kind === "reset") target.textContent = t("已恢复随页结果。", "Bundled results restored.");
    else target.textContent = t("已下载空白模板；请按实际评测结果填写图表数据。", "Blank template downloaded; fill figure data from actual evaluations.");
  }
  function translateStatic() {
    document.querySelectorAll("[data-en]").forEach(el => {
      if (!el.hasAttribute("data-zh")) el.setAttribute("data-zh", el.textContent);
      el.textContent = el.getAttribute(language === "en" ? "data-en" : "data-zh");
    });
    document.querySelectorAll("[data-aria-en]").forEach(el => {
      if (!el.hasAttribute("data-aria-zh")) el.setAttribute("data-aria-zh", el.getAttribute("aria-label") || "");
      el.setAttribute("aria-label", el.getAttribute(language === "en" ? "data-aria-en" : "data-aria-zh"));
    });
    document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
    document.title = t("NEST · 实验方案", "NEST · Experiment Plan");
    ["zh", "en"].forEach(lang => {
      const button = $("lang-" + lang);
      if (button) {
        button.classList.toggle("active", lang === language);
        button.setAttribute("aria-pressed", String(lang === language));
      }
    });
  }
  function render() {
    translateStatic();
    renderCrossplay(); renderStatistics(); renderEgos(); renderImportStatus();
  }
  function blankTemplate() {
    const template = clone(bundled);
    RUNS.forEach(key => Object.assign(template.runs[key], { status: "planned", completed_seeds: [], actual_steps: null, seconds: null, convergence_verified: false, artifact: null }));
    Object.assign(template.protocol, { matched_generation_steps: null, paper_alignment_verified: false, diagnostic_panel_calibrated: false, thresholds_registered: false });
    [template.crossplay, template.ego].forEach(collection => Object.values(collection).forEach(block => {
      Object.assign(block, { values: null, standard_errors: null, seeds: [], episodes_per_cell: null, source: null });
      if (block.failures) FAILURE_KEYS.forEach(key => { block.failures[key] = null; });
    }));
    METHODS.forEach(name => Object.keys(template.statistics[name]).forEach(key => { template.statistics[name][key] = null; }));
    FINDING_KEYS.forEach(key => { template.findings[key] = "pending"; });
    template.functionality = null;
    return template;
  }
  function setup() {
    try {
      bundled = clone(validateResults(window.NEST_RESULTS));
      data = clone(bundled);
    } catch (error) {
      replace("import-status", node("span", "", "Figure data could not be loaded / 图表数据无法加载：" + error.message));
      return;
    }
    ["zh", "en"].forEach(lang => $("lang-" + lang).addEventListener("click", () => { language = lang; render(); }));
    $("import-results").addEventListener("change", async event => {
      const file = event.target.files[0];
      if (!file) return;
      try {
        assert(file.size <= 10 * 1024 * 1024, "Import summary data only: input exceeds 10 MiB");
        const next = validateResults(JSON.parse(await file.text()));
        data = clone(next);
        importedName = file.name;
        importMessage = { kind: "import" };
        render();
      } catch (error) {
        importMessage = { error: error.message };
        renderImportStatus();
      } finally { event.target.value = ""; }
    });
    $("reset-results").addEventListener("click", () => {
      data = clone(bundled); importedName = null; importMessage = { kind: "reset" }; render();
    });
    $("download-template").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(blankTemplate(), null, 2) + "\n"], { type: "application/json;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = node("a"); link.href = url; link.download = "nest-official-results.template.json";
      document.body.appendChild(link); link.click(); link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      importMessage = { kind: "download" }; renderImportStatus();
    });
    render();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", setup, { once: true });
  else setup();
})();
