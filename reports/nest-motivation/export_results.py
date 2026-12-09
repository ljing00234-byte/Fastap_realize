"""Validate measured summary JSON and export an offline report inside outputs/."""

import argparse
import json
import math
from pathlib import Path
import re
import shutil


TEMPLATE = Path(__file__).resolve().parent
ROOT = TEMPLATE.parents[1]
STATUSES = {"planned", "running", "complete", "failed"}
METHODS = {"trajedi", "brdiv"}
EGOS = {"trajedi", "brdiv", "union"}
RUNS = METHODS | {"ego_" + name for name in EGOS}
FINDINGS = {"pending", "supported", "not_supported", "inconclusive"}
MATRIX_FIELDS = {"values", "standard_errors", "seeds", "episodes_per_cell", "source"}
FAILURES = {"strategy_uncovered", "execution_brittle", "unclassified"}


def finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def exact_keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} must contain exactly: {', '.join(sorted(expected))}")


def nullable_text(value, label):
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{label} must be text or null")


def seeds(value, label):
    if not isinstance(value, list) or any(not integer(v) for v in value) or len(set(value)) != len(value):
        raise ValueError(f"{label} must contain distinct nonnegative integer seeds")


def matrix(value, rows, cols, label, nonnegative=False):
    if value is None:
        return
    if (not isinstance(value, list) or len(value) != rows or
            any(not isinstance(row, list) or len(row) != cols or
                any(cell is not None and (not finite_number(cell) or (nonnegative and cell < 0))
                    for cell in row) for row in value)):
        raise ValueError(f"{label} must contain {rows} rows and {cols} columns of finite numbers or null")


def measured_matrix(block, size, label):
    matrix(block["values"], size, size, f"{label}.values")
    matrix(block["standard_errors"], size, size, f"{label}.standard_errors", nonnegative=True)
    seeds(block["seeds"], f"{label}.seeds")
    count = block["episodes_per_cell"]
    if count is not None and not integer(count, 1):
        raise ValueError(f"{label}.episodes_per_cell must be a positive integer or null")
    nullable_text(block["source"], f"{label}.source")
    has_values = block["values"] is not None and any(v is not None for row in block["values"] for v in row)
    errors = block["standard_errors"]
    if errors is not None:
        for i, row in enumerate(errors):
            for j, value in enumerate(row):
                if value is not None and (block["values"] is None or block["values"][i][j] is None):
                    raise ValueError(f"{label}: a standard error requires a measured value at the same cell")
    if has_values and (not block["seeds"] or count is None or not block["source"] or not block["source"].strip()):
        raise ValueError(f"{label}: measurements require source, seeds and episodes_per_cell")


def validate_functionality(block):
    """A completed two-protocol assessment, independent of whether agents succeed."""
    if block is None:
        return
    label = "functionality"
    exact_keys(block, {"checked_at", "evaluation_seed", "episodes_per_member", "source", "interface_checks_passed", "rows"}, label)
    for key in ("checked_at", "source"):
        if not isinstance(block[key], str) or not block[key].strip():
            raise ValueError(f"{label}.{key} must be nonempty text")
    if not integer(block["evaluation_seed"]):
        raise ValueError("functionality.evaluation_seed must be a nonnegative integer")
    if not integer(block["episodes_per_member"], 1):
        raise ValueError("functionality.episodes_per_member must be a positive integer")
    if type(block["interface_checks_passed"]) is not bool:
        raise ValueError("functionality.interface_checks_passed must be boolean")
    rows = block["rows"]
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("functionality.rows must contain all eight members")
    used = set()
    for row in rows:
        exact_keys(row, {"member", "official_mean_return", "official_positive_episodes", "empty_mean_return", "empty_positive_episodes", "empty_onion_in_pot"}, "functionality.rows[]")
        member = row["member"]
        if not integer(member) or member > 7 or member in used:
            raise ValueError("functionality.rows must contain distinct member IDs from 0 through 7")
        used.add(member)
        for key in ("official_mean_return", "empty_mean_return", "empty_onion_in_pot"):
            if not finite_number(row[key]) or (key == "empty_onion_in_pot" and row[key] < 0):
                raise ValueError(f"functionality.rows[].{key} must be finite; onion events cannot be negative")
        for key in ("official_positive_episodes", "empty_positive_episodes"):
            if not integer(row[key]) or row[key] > block["episodes_per_member"]:
                raise ValueError(f"functionality.rows[].{key} must be an integer between zero and episodes_per_member")


def validate(data):
    """Validate v2 official summaries; legacy script/self-implementation data is incompatible."""
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data.get("schema_version") != 2:
        raise ValueError("Expected schema_version: 2; legacy controlled/script results are not accepted")
    required = {"schema_version", "scope", "updated_at", "provenance", "runs", "protocol", "crossplay", "statistics", "ego", "findings"}
    exact_keys(data, required | ({"functionality"} if "functionality" in data else set()), "report")
    if data["scope"] != "official-jaxaht-reproduction":
        raise ValueError("scope must be official-jaxaht-reproduction")
    if not isinstance(data["updated_at"], str) or not data["updated_at"].strip():
        raise ValueError("updated_at must be nonempty text")
    exact_keys(data["provenance"], {"repository", "commit"}, "provenance")
    if data["provenance"]["repository"] != "https://github.com/LARG/jax-aht":
        raise ValueError("Expected the official JaxAHT repository")
    commit = data["provenance"]["commit"]
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("provenance.commit must be a full lowercase Git SHA")
    exact_keys(data["runs"], RUNS, "runs")
    for name, run in data["runs"].items():
        label = f"runs.{name}"
        exact_keys(run, {"status", "completed_seeds", "population_size", "actual_steps", "seconds", "convergence_verified", "artifact"}, label)
        if not isinstance(run["status"], str) or run["status"] not in STATUSES:
            raise ValueError(f"{label}.status is invalid")
        seeds(run["completed_seeds"], f"{label}.completed_seeds")
        expected_size = 16 if name == "ego_union" else 8
        if type(run["population_size"]) is not int or run["population_size"] != expected_size:
            raise ValueError(f"{label}.population_size must be {expected_size}")
        if run["actual_steps"] is not None and not integer(run["actual_steps"], 1):
            raise ValueError(f"{label}.actual_steps must be a positive integer or null")
        if run["seconds"] is not None and (not finite_number(run["seconds"]) or run["seconds"] < 0):
            raise ValueError(f"{label}.seconds must be nonnegative or null")
        if type(run["convergence_verified"]) is not bool:
            raise ValueError(f"{label}.convergence_verified must be boolean")
        nullable_text(run["artifact"], f"{label}.artifact")
        if run["status"] == "complete" and (not run["completed_seeds"] or run["actual_steps"] is None or not run["artifact"] or not run["artifact"].strip()):
            raise ValueError(f"{label}: complete requires steps, completed_seeds and an artifact reference")
    exact_keys(data["protocol"], {"matched_generation_steps", "paper_alignment_verified", "diagnostic_panel_calibrated", "thresholds_registered"}, "protocol")
    protocol = data["protocol"]
    if protocol["matched_generation_steps"] is not None and not integer(protocol["matched_generation_steps"], 1):
        raise ValueError("protocol.matched_generation_steps must be a positive integer or null")
    for key in ("paper_alignment_verified", "diagnostic_panel_calibrated", "thresholds_registered"):
        if type(protocol[key]) is not bool:
            raise ValueError(f"protocol.{key} must be boolean")
    exact_keys(data["crossplay"], METHODS, "crossplay")
    for name, block in data["crossplay"].items():
        exact_keys(block, MATRIX_FIELDS, f"crossplay.{name}")
        measured_matrix(block, 8, f"crossplay.{name}")
    exact_keys(data["statistics"], METHODS, "statistics")
    for name, block in data["statistics"].items():
        label = f"statistics.{name}"
        exact_keys(block, {"strategy_count", "members_per_group", "partner_specific_fraction", "source"}, label)
        nullable_text(block["source"], f"{label}.source")
        for key in ("strategy_count", "members_per_group", "partner_specific_fraction"):
            value = block[key]
            low, high = (0, 1) if key == "partner_specific_fraction" else (0 if key == "strategy_count" else 1, 8)
            if value is not None and (not finite_number(value) or not low <= value <= high):
                raise ValueError(f"{label}.{key} must be between {low} and {high}, or null")
        if any(block[key] is not None for key in ("strategy_count", "members_per_group", "partner_specific_fraction")) and (not block["source"] or not block["source"].strip()):
            raise ValueError(f"{label}: measurements require source")
    exact_keys(data["ego"], EGOS, "ego")
    for name, block in data["ego"].items():
        label = f"ego.{name}"
        exact_keys(block, MATRIX_FIELDS | {"failures"}, label)
        measured_matrix(block, 4, label)
        exact_keys(block["failures"], FAILURES, f"{label}.failures")
        values = list(block["failures"].values())
        if any(v is not None for v in values):
            if any(not integer(v) for v in values) or sum(values) > 16:
                raise ValueError(f"{label}.failures must be all null, or nonnegative integer counts summing to at most 16")
            if not block["source"] or not block["source"].strip():
                raise ValueError(f"{label}.failures requires source")
    exact_keys(data["findings"], {"1", "2", "3", "5"}, "findings")
    if any(not isinstance(value, str) or value not in FINDINGS for value in data["findings"].values()):
        raise ValueError("findings must use pending, supported, not_supported or inconclusive")
    validate_functionality(data.get("functionality"))
    return data


def empty_report():
    """Build a genuine empty scaffold even when the bundled snapshot records a finished run."""
    data = json.loads((TEMPLATE / "results.template.json").read_text(encoding="utf-8"))
    for run in data["runs"].values():
        run.update(status="planned", completed_seeds=[], actual_steps=None, seconds=None,
                   convergence_verified=False, artifact=None)
    data["protocol"].update(matched_generation_steps=None, paper_alignment_verified=False,
                            diagnostic_panel_calibrated=False, thresholds_registered=False)
    for collection in (data["crossplay"], data["ego"]):
        for block in collection.values():
            block.update(values=None, standard_errors=None, seeds=[], episodes_per_cell=None, source=None)
            if "failures" in block:
                block["failures"] = dict.fromkeys(FAILURES)
    for block in data["statistics"].values():
        for key in block:
            block[key] = None
    data["findings"] = dict.fromkeys(data["findings"], "pending")
    data["functionality"] = None
    return validate(data)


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
    page = page.replace('href="experiment-plan.md"', 'href="#protocol"')
    return page


def export_report(source, destination):
    destination = Path(destination).resolve()
    outputs = (ROOT / "outputs").resolve()
    if outputs not in destination.parents:
        raise ValueError("Report destination must be a subdirectory of this project's outputs/")
    data = empty_report()
    if source is not None:
        source = Path(source).resolve()
        if source.stat().st_size > 10 * 1024 * 1024:
            raise ValueError("Import summary data only: input exceeds 10 MiB")
        data = validate(json.loads(source.read_text(encoding="utf-8"), parse_constant=reject_constant))
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("styles.css", "app.js", "README.md", "results.schema.json", "results.template.json"):
        shutil.copyfile(TEMPLATE / name, destination / name)
    shutil.copyfile(ROOT / "docs/nest-official-motivation-plan.md", destination / "experiment-plan.md")
    page = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    page = page.replace('href="../../docs/nest-official-motivation-plan.md"', 'href="experiment-plan.md"')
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
