"""Keep the experiment outline empty and validate later result imports safely."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/nest-motivation"
spec = importlib.util.spec_from_file_location("nest_official_report_export", REPORT / "export_results.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def fixture():
    return json.loads((REPORT / "results.template.json").read_text(encoding="utf-8"))


def measured(block, size=8):
    block.update(values=[[0.0] * size for _ in range(size)],
                 standard_errors=[[None] * size for _ in range(size)],
                 seeds=[7], episodes_per_cell=20, source="SYNTHETIC VALIDATION FIXTURE ONLY")
    return block


def functionality_fixture():
    return {
        "checked_at": "2026-12-09T15:00:00+08:00",
        "evaluation_seed": 20261209,
        "episodes_per_member": 32,
        "source": "SYNTHETIC FUNCTIONALITY VALIDATION ONLY",
        "interface_checks_passed": True,
        "rows": [{"member": member, "official_mean_return": 0.0,
                  "official_positive_episodes": 0, "empty_mean_return": 0.0,
                  "empty_positive_episodes": 0, "empty_onion_in_pot": 0.0}
                 for member in range(8)],
    }


class OfficialReportTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("jsonschema"), "optional JSON Schema validator unavailable")
    def test_json_schema_matches_snapshot_and_legacy_boundary(self):
        from jsonschema import Draft202012Validator, ValidationError
        schema = json.loads((REPORT / "results.schema.json").read_text())
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        validator.validate(fixture())
        validator.validate(exporter.empty_report())
        functional = fixture(); functional["functionality"] = functionality_fixture()
        validator.validate(functional)
        functional["functionality"]["rows"][1]["member"] = 0
        with self.assertRaises(ValidationError): validator.validate(functional)
        with self.assertRaises(ValidationError):
            validator.validate({"schema_version": 1, "experiment1": {}})

    def test_optional_functionality_and_unsuccessful_assessments(self):
        data = fixture(); data.pop("functionality", None)
        exporter.validate(data)
        data["functionality"] = None
        exporter.validate(data)
        data["functionality"] = functionality_fixture()
        exporter.validate(data)
        # All-zero task returns still represent a completed, valid assessment.
        self.assertEqual(data["findings"]["1"], "pending")
        data["functionality"]["interface_checks_passed"] = False
        exporter.validate(data)
        self.assertIsNone(exporter.empty_report()["functionality"])

    def test_functionality_member_coverage_and_episode_bounds(self):
        cases = [
            ("duplicate", lambda block: block["rows"][1].update(member=0)),
            ("missing", lambda block: block["rows"].pop()),
            ("too_many_positive", lambda block: block["rows"][0].update(official_positive_episodes=33)),
            ("negative_positive", lambda block: block["rows"][0].update(empty_positive_episodes=-1)),
            ("bool_member", lambda block: block["rows"][0].update(member=False)),
            ("nan_return", lambda block: block["rows"][0].update(empty_mean_return=float("nan"))),
            ("negative_event", lambda block: block["rows"][0].update(empty_onion_in_pot=-0.1)),
            ("source_missing", lambda block: block.update(source=" ")),
            ("zero_episodes", lambda block: block.update(episodes_per_member=0)),
            ("unknown_key", lambda block: block.update(motivation_proven=True)),
        ]
        for label, mutate in cases:
            data = fixture(); data["functionality"] = functionality_fixture(); mutate(data["functionality"])
            with self.subTest(case=label), self.assertRaises(ValueError): exporter.validate(data)

    def test_template_has_no_current_progress_data(self):
        for data in (exporter.validate(fixture()), exporter.empty_report()):
            self.assertTrue(all(run["status"] == "planned" for run in data["runs"].values()))
            self.assertTrue(all(run["actual_steps"] is None and run["seconds"] is None
                                and run["artifact"] is None and run["completed_seeds"] == []
                                and run["convergence_verified"] is False
                                for run in data["runs"].values()))
            self.assertTrue(all(value == "pending" for value in data["findings"].values()))
            self.assertIsNone(data["functionality"])
            self.assertIsNone(data["protocol"]["matched_generation_steps"])
            for collection in (data["crossplay"], data["ego"]):
                for block in collection.values():
                    self.assertIsNone(block["values"])
                    self.assertIsNone(block["standard_errors"])
                    self.assertIsNone(block["source"])
                    self.assertEqual(block["seeds"], [])
                    if "failures" in block:
                        self.assertTrue(all(value is None for value in block["failures"].values()))
            self.assertTrue(all(value is None for block in data["statistics"].values()
                                for value in block.values()))

    def test_legacy_or_wrong_provenance_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "legacy"):
            exporter.validate({"schema_version": 1, "experiment1": {}})
        for key, value in (("scope", "script-experiment"), ("experiment1", {})):
            data = fixture(); data[key] = value
            with self.assertRaises(ValueError): exporter.validate(data)
        data = fixture(); data["provenance"]["repository"] = "https://example.invalid/custom"
        with self.assertRaises(ValueError): exporter.validate(data)

    def test_measurements_require_traceable_context(self):
        for field, missing in (("source", None), ("seeds", []), ("episodes_per_cell", None)):
            data = fixture(); block = measured(data["crossplay"]["brdiv"]); block[field] = missing
            with self.subTest(field=field), self.assertRaises(ValueError): exporter.validate(data)
        data = fixture()
        data["runs"]["brdiv"].update(status="complete", completed_seeds=[11],
                                    actual_steps=1024, seconds=1.0, artifact="synthetic-run.json")
        exporter.validate(data)
        data["runs"]["brdiv"]["artifact"] = None
        with self.assertRaises(ValueError): exporter.validate(data)
        data = fixture(); data["statistics"]["brdiv"]["strategy_count"] = 0
        with self.assertRaises(ValueError): exporter.validate(data)
        data["statistics"]["brdiv"]["source"] = "synthetic validation: zero viable groups"
        exporter.validate(data)

    def test_zero_missing_and_standard_errors(self):
        data = fixture(); block = measured(data["crossplay"]["brdiv"])
        block["values"][0][1] = None; block["standard_errors"][0][0] = 0
        exporter.validate(data)
        block["standard_errors"][0][1] = 0
        with self.assertRaisesRegex(ValueError, "same cell"): exporter.validate(data)
        block["standard_errors"][0][1] = None; block["values"][0][0] = float("nan")
        with self.assertRaises(ValueError): exporter.validate(data)
        block["values"] = [[1]]
        with self.assertRaises(ValueError): exporter.validate(data)
        with self.assertRaises(ValueError):
            json.loads('{"value": NaN}', parse_constant=exporter.reject_constant)

    def test_failure_counts_and_fraction_bounds(self):
        for counts in ((None, 1, 0), (10, 10, 0), (True, 0, 0), (-1, 0, 0)):
            data = fixture(); block = measured(data["ego"]["brdiv"], 4)
            block["failures"] = dict(zip(("strategy_uncovered", "execution_brittle", "unclassified"), counts))
            with self.subTest(counts=counts), self.assertRaises(ValueError): exporter.validate(data)
        data = fixture(); block = measured(data["ego"]["brdiv"], 4)
        block["failures"] = {"strategy_uncovered": 4, "execution_brittle": 3, "unclassified": 1}
        exporter.validate(data)
        data["statistics"]["brdiv"].update(partner_specific_fraction=1.1, source="synthetic")
        with self.assertRaises(ValueError): exporter.validate(data)

    def test_inline_json_does_not_close_script(self):
        data = fixture(); marker = '</script><script>alert("synthetic")</script>&\u2028'
        data["runs"]["brdiv"]["artifact"] = marker
        script = exporter.inline_data_script(exporter.validate(data))
        self.assertNotIn("</script", script.lower())
        encoded = script.split("JSON.parse(", 1)[1].rsplit(");", 1)[0]
        self.assertEqual(json.loads(json.loads(encoded))["runs"]["brdiv"]["artifact"], marker)

    def test_export_is_portable_and_project_scoped(self):
        with self.assertRaisesRegex(ValueError, "outputs"):
            exporter.export_report(None, ROOT / ".tmp/disallowed-report")
        output_root = ROOT / "outputs"; output_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="official-report-test-", dir=output_root) as directory:
            page = exporter.export_report(REPORT / "results.template.json", Path(directory) / "report")
            standalone = page.with_name("standalone.html").read_text(encoding="utf-8")
            self.assertNotIn('src="app.js"', standalone)
            self.assertNotIn('src="results.js"', standalone)
            self.assertNotIn('href="styles.css"', standalone)
            self.assertNotIn('href="experiment-plan.md"', standalone)
            self.assertIn("window.NEST_RESULTS = JSON.parse(", standalone)
            for removed_id in ("progress", "current-run", "functional-check", "next-actions", "data-meta"):
                self.assertNotIn('id="' + removed_id + '"', standalone)
                self.assertNotIn('href="#' + removed_id + '"', standalone)
            for old_value in ("329984000", "329,984,000", "38.125"):
                self.assertNotIn(old_value, standalone)
            self.assertTrue(page.with_name("experiment-plan.md").is_file())
            exporter.validate(json.loads(page.with_name("report-results.json").read_text()))


if __name__ == "__main__":
    unittest.main()
