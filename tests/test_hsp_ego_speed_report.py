"""CPU-only checks against unsupported claims in the speed report."""
from copy import deepcopy
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
import unittest

from scripts import export_hsp_ego_speed_report as report


class SpeedReportTests(unittest.TestCase):
    def setUp(self):
        directory = report.ROOT / "outputs/ego_speed_report_tests"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(dir=directory)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source, self.output = self.root / "source", self.root / "report/index.html"
        self.source.mkdir()
        self.result = dict(status="complete", variant="baseline", mode="full", repeats=2,
                           checkpoint_sha256="checkpoint", protocol_sha256="protocol",
                           configuration={"ppo": {}}, initial_state_digest="state",
                           median_seconds=0.25, rows=[dict(index=1, compute_seconds=0.2),
                                                     dict(index=2, compute_seconds=0.3)])

    def write(self, run, result):
        path = self.source / run / "result.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result))

    def test_incomplete_result_cannot_supply_final_timing_or_agreement(self):
        result = deepcopy(self.result)
        result.update(status="running", variant="candidate")
        result["rows"][0]["comparison"] = {"within_tolerance": False}
        self.write("pending", result)
        runs, _, _ = report.load_runs(self.source)
        self.assertFalse(runs[0]["complete"])
        self.assertEqual(report.agreement(runs[0], "within_tolerance"), report.MISSING)
        report.build(self.source, self.output)
        html = self.output.read_text()
        self.assertNotIn("0.250000", html)
        self.assertIn("未完成；不作最终判断", html)

    def test_record_count_and_median_must_match_rows(self):
        for change in ({"repeats": 20}, {"median_seconds": 0.01}):
            result = dict(self.result, **change)
            self.assertFalse(report.complete_result(result))

    def test_different_checkpoint_is_not_a_speed_reference(self):
        self.write("baseline", self.result)
        candidate = dict(self.result, variant="candidate", checkpoint_sha256="different")
        self.write("candidate", candidate)
        runs, _, _ = report.load_runs(self.source)
        self.assertIsNone(report.reference_for(runs[1], runs))

    def test_baseline_repeat_variation_is_explained_without_optimization_error_claim(self):
        result = dict(self.result, comparison={"within_tolerance": False})
        self.write("baseline_repeat", result)
        report.build(self.source, self.output)
        html = self.output.read_text()
        self.assertIn("不能直接解释为优化引入的错误", html)
        self.assertIn("not equivalence of twenty consecutive candidate training updates", html)

    def paired_result(self):
        rows = []
        for index, seconds in enumerate((0.2, 0.3), 1):
            compared = dict(all_leaves={"within_tolerance": True}, all_environment_rng_assignments_exact=True)
            rows.append(dict(index=index, compute_seconds=dict(baseline=seconds,
                              baseline_repeat=seconds + .01, candidate=seconds - .01),
                             baseline_repeat_comparison=compared, candidate_comparison=compared,
                             audit=dict(baseline_repeat_trace_exact=True, candidate_trace_exact=True),
                             observed_numerical_floor={"critic_parameters": dict(
                                 baseline_repeat_max_abs=1e-7, candidate_max_abs=1e-7,
                                 candidate_exceeds_observed_repeat_max=False)}))
        return dict(self.result, design=report.PAIRED_DESIGN, variant="candidate", rows=rows,
                    median_seconds=dict(baseline=.25, baseline_repeat=.26, candidate=.24),
                    candidate_continuous_updates=False, next_round_state_source="first_baseline_output_only")

    def test_paired_report_keeps_common_input_scope_and_numerical_floor_limit(self):
        self.write("paired", self.paired_result())
        result = report.build(self.source, self.output)
        self.assertEqual(result["complete_records"], 1)
        html = self.output.read_text()
        self.assertIn("0.240000", html)
        self.assertIn("not a statistically established tolerance bound", html)
        self.assertIn("candidate 连续训练 20 次 updates", html)

    def test_paired_claim_requires_baseline_only_input_advancement(self):
        result = self.paired_result()
        result["candidate_continuous_updates"] = True
        self.assertFalse(report.complete_result(result))

    def test_decision_is_escaped_and_four_section_anchors_exist(self):
        self.write("baseline", self.result)
        (self.source / "decision.json").write_text(json.dumps(dict(
            adopted_variant="baseline", reason_zh="<script>unsafe()</script>", reason_en="Kept baseline.")))
        report.build(self.source, self.output)
        html = self.output.read_text()
        self.assertNotIn("<script>unsafe()</script>", html)
        self.assertIn("&lt;script&gt;unsafe()&lt;/script&gt;", html)

        class Sections(HTMLParser):
            ids = []
            def handle_starttag(self, tag, attrs):
                if tag == "section":
                    self.ids.append(dict(attrs)["id"])

        parser = Sections()
        parser.feed(html)
        self.assertEqual(parser.ids, ["method", "measurements", "checks", "decision"])


if __name__ == "__main__":
    unittest.main()
