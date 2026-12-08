"""Validate measured summary JSON and export an offline report inside outputs/."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil


TEMPLATE = Path(__file__).resolve().parent
ROOT = TEMPLATE.parents[1]
STATUSES = {"planned", "validating", "training", "evaluating", "partial", "complete", "failed"}
CONDITIONS = {"trajectory", "strategy", "union", "nested"}


def finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)


def matrix(value, rows, cols, label):
    if value is None:
        return
    if (not isinstance(value, list) or len(value) != rows or
            any(not isinstance(row, list) or len(row) != cols or
                any(cell is not None and not finite_number(cell) for cell in row)
                for row in value)):
        raise ValueError(f"{label} must contain {rows} rows and {cols} columns of finite numbers or null")


def translated_text(value, label):
    if value is None or isinstance(value, str):
        return
    if isinstance(value, dict) and all(key not in value or isinstance(value[key], str) for key in ("zh", "en")):
        return
    raise ValueError(f"{label} must be text or a zh/en object")


def validate(data):
    if not isinstance(data, dict) or data.get("schema_version") != 1 or isinstance(data.get("schema_version"), bool):
        raise ValueError("Expected an object with schema_version: 1")
    for key in ("source", "updated_at"):
        if key in data and not isinstance(data[key], str):
            raise ValueError(f"{key} must be text")
    for name in ("experiment1", "experiment2", "experiment3"):
        exp = data.get(name)
        if exp is None:
            continue
        if not isinstance(exp, dict) or exp.get("status", "planned") not in STATUSES:
            raise ValueError(f"Invalid {name} object or status")
        seeds = exp.get("seeds", [])
        if (not isinstance(seeds, list) or any(isinstance(seed, bool) or not isinstance(seed, (int, str)) for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError(f"{name}.seeds must list distinct integer or string identifiers")
        if "metadata" in exp and not isinstance(exp["metadata"], dict):
            raise ValueError(f"{name}.metadata must be an object")
        translated_text(exp.get("finding"), f"{name}.finding")
    exp = data.get("experiment1") or {}
    for name in ("raw_returns", "normalized_returns", "standard_errors"):
        matrix(exp.get(name), 16, 20, f"experiment1.{name}")
    errors = exp.get("standard_errors")
    if errors and any(value is not None and value < 0 for row in errors for value in row):
        raise ValueError("Standard errors cannot be negative")
    for key, count in (("row_labels", 16), ("column_labels", 20)):
        if key in exp and (not isinstance(exp[key], list) or len(exp[key]) != count or
                           any(not isinstance(value, str) or len(value) > 200 for value in exp[key])):
            raise ValueError(f"experiment1.{key} must contain {count} short labels")
    raw = exp.get("raw_returns")
    if exp.get("status") == "complete" and (raw is None or any(value is None for row in raw for value in row)):
        raise ValueError("Complete experiment1 requires all 320 raw returns; use partial while cells are missing")
    exp = data.get("experiment2") or {}
    metrics = exp.get("metrics", {})
    if not isinstance(metrics, dict):
        raise ValueError("experiment2.metrics must be an object")
    for name in ("trajectory_distance", "response_loss"):
        metric = metrics.get(name)
        if metric is None:
            continue
        if not isinstance(metric, dict):
            raise ValueError(f"{name} must be an object")
        translated_text(metric.get("unit"), f"{name}.unit")
        for group in ("same_strategy", "different_strategy"):
            result = metric.get(group)
            if result is None:
                continue
            if not isinstance(result, dict) or "mean" not in result or (result["mean"] is not None and not finite_number(result["mean"])):
                raise ValueError(f"{name}.{group}.mean must be finite or null")
            bounds = result.get("ci95")
            if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2 or
                                       not all(finite_number(v) for v in bounds) or bounds[0] > bounds[1]):
                raise ValueError(f"{name}.{group}.ci95 must be [lower, upper]")
    exp = data.get("experiment3") or {}
    conditions = exp.get("conditions", [])
    if not isinstance(conditions, list):
        raise ValueError("experiment3.conditions must be an array")
    used = set()
    for condition in conditions:
        if not isinstance(condition, dict) or condition.get("id") not in CONDITIONS or condition["id"] in used:
            raise ValueError("Unknown or duplicate experiment3 condition id")
        used.add(condition["id"])
        for name in ("raw_returns", "normalized_returns"):
            matrix(condition.get(name), 4, 4, f"experiment3.{condition['id']}.{name}")
        for name in ("coverage", "robustness"):
            value = condition.get(name)
            if value is not None and not finite_number(value):
                raise ValueError(f"{name} must be finite or null")
        coverage = condition.get("coverage")
        if coverage is not None and not 0 <= coverage <= 1:
            raise ValueError("Coverage must lie between 0 and 1")
    return data


def reject_constant(value):
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}")


def inline_data_script(data):
    """Serialize as inert JSON text inside JavaScript, safe in an HTML script."""
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    # Escape HTML-significant characters in the outer JavaScript string too:
    # HTML parses </script> before JavaScript parses string literal boundaries.
    encoded = json.dumps(payload, ensure_ascii=True)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return "// Exported data; null means no measurements.\nwindow.NEST_RESULTS = JSON.parse(" + encoded + ");\n"


def standalone_html(page, data):
    """Keep styles, behavior, and measurements in one portable local file."""
    css = (TEMPLATE / "styles.css").read_text(encoding="utf-8")
    app = (TEMPLATE / "app.js").read_text(encoding="utf-8")
    # These are authored source assets, not imported results. Fail visibly if a
    # future edit introduces an HTML closing tag that needs explicit handling.
    if re.search(r"</style", css, re.IGNORECASE) or re.search(r"</script", app, re.IGNORECASE):
        raise ValueError("Static source contains an unsafe inline closing tag")
    page = page.replace('<link rel="stylesheet" href="styles.css">', "<style>\n" + css + "\n</style>")
    page = page.replace('<script src="results.js" defer></script>', "<script>\n" + inline_data_script(data) + "</script>")
    page = page.replace('<script src="app.js" defer></script>', "")
    # Inline scripts do not honor defer. Run the UI only after its DOM exists.
    page = page.replace("</body>", "<script>\n" + app + "\n</script>\n</body>")
    page = page.replace('href="README.md"', 'href="#protocol"')
    return page


def export_report(source, destination):
    destination = Path(destination).resolve()
    outputs = (ROOT / "outputs").resolve()
    if outputs not in destination.parents:
        raise ValueError("Report destination must be a subdirectory of this project's outputs/")
    data = None
    if source is not None:
        source = Path(source).resolve()
        if source.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("Import summary data only: input exceeds 10 MiB")
        data = validate(json.loads(source.read_text(encoding="utf-8"), parse_constant=reject_constant))
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("styles.css", "app.js", "README.md", "results.schema.json"):
        shutil.copyfile(TEMPLATE / name, destination / name)
    shutil.copyfile(ROOT / "docs/nest-motivation-plan.md", destination / "experiment-plan.md")
    page = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    page = page.replace('href="../../docs/nest-motivation-plan.md"', 'href="experiment-plan.md"')
    (destination / "index.html").write_text(page, encoding="utf-8")
    script = inline_data_script(data)
    temp = destination / "results.js.tmp"
    temp.write_text(script, encoding="utf-8")
    temp.replace(destination / "results.js")
    standalone = destination / "standalone.html"
    temp_page = standalone.with_suffix(".html.tmp")
    temp_page.write_text(standalone_html(page, data), encoding="utf-8")
    temp_page.replace(standalone)
    (destination / "report-results.json").write_text(payload + "\n", encoding="utf-8")
    return destination / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, help="measured report-results.json")
    parser.add_argument("--empty", action="store_true", help="export a scaffold with no measurements")
    parser.add_argument("--output-dir", type=Path, required=True, help="report directory inside project outputs/")
    args = parser.parse_args()
    if args.empty == (args.source is not None):
        parser.error("Provide either source JSON or --empty, but not both")
    try:
        path = export_report(args.source, args.output_dir)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Cannot export report: {error}\n")
    print(path)
    print(path.parent / "standalone.html")


if __name__ == "__main__":
    main()
