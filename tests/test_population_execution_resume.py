"""Host-only guards for state-preserving execution migration."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hsp_gpu import HSP_SOURCE_COMMIT, IMPLEMENTATION_VERSION
from hsp_gpu.checkpoints import fingerprint
from scripts import prepare_population_execution_resume as migration


class ExecutionMigrationTests(unittest.TestCase):
    def setUp(self):
        temporary_root = migration.ROOT / ".tmp" / "execution_migration_tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "scripts").mkdir()
        (self.root / "hsp_gpu").mkdir()
        self.monitor = self.root / "scripts/gpu2_monitor.py"
        self.monitor.write_text("new registration")
        kernel = self.root / "hsp_gpu/population_training.py"
        kernel.write_text("unchanged kernel")
        script = self.root / "scripts/benchmark_overcooked_population.py"
        script.write_text("verified benchmark implementation")
        self.old_monitor_hash = "1" * 64
        self.new_monitor_hash = migration.sha256(self.monitor)
        patcher = patch.object(migration, "APPROVED_MONITOR_HASH_PAIR", (self.old_monitor_hash, self.new_monitor_hash))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cfg = dict(method="fcp", gradient_microbatch_size=400, population_size=2, member_seeds=[1, 2],
                        steps_per_member=80000, ppo=dict(num_envs=100, rollout_length=400, update_epochs=15,
                                                       num_minibatches=1, learning_rate=.0005, max_grad_norm=10.))
        self.sources = {str(self.monitor): self.old_monitor_hash, str(kernel): migration.sha256(kernel)}
        self.old_protocol = dict(configuration=self.cfg, source_sha256=self.sources)
        self.new_protocol = deepcopy(self.old_protocol)
        self.new_protocol["configuration"]["gradient_microbatch_size"] = 2000
        self.new_protocol["source_sha256"][str(self.monitor)] = self.new_monitor_hash
        self.run = self.root / "outputs/fcp_original"
        (self.run / "checkpoints").mkdir(parents=True)
        self.protocol_path = self.run / "protocol.json"
        self.dump(self.protocol_path, self.old_protocol)
        self.benchmark_checkpoint = self.checkpoint(1)
        self.resume_checkpoint = self.checkpoint(2)
        self.benchmark_path = self.root / "outputs/benchmark/benchmark.json"
        self.benchmark_path.parent.mkdir()
        self.report = dict(format="overcooked-population-execution-benchmark-v1", status="complete",
                           production_training_updates=0, kernel_sources_verified=True, all_state_arrays_on_gpu=True,
                           baseline_bitwise_repeat_verified=True, benchmark_source_sha256=migration.sha256(script),
                           protocol=str(self.protocol_path), protocol_sha256=migration.sha256(self.protocol_path),
                           checkpoint=str(self.benchmark_checkpoint), checkpoint_sha256=migration.sha256(self.benchmark_checkpoint),
                           checkpoint_update=1, checkpoint_environment_steps=40000,
                           host_only_source_changes=[dict(path=str(self.monitor), recorded_sha256=self.old_monitor_hash,
                                                          current_sha256=self.new_monitor_hash)],
                           cases=[self.case(400, 6., 1.), self.case(2000, 3., 2.)])
        self.dump(self.benchmark_path, self.report)
        self.destination = self.root / "outputs/migration"

    @staticmethod
    def dump(path, obj):
        path.write_text(json.dumps(obj))

    @staticmethod
    def case(size, seconds, speedup):
        return dict(gradient_microbatch_size=size, status="complete", eligible=True, within_compiler_budget=True,
                    timed_final_state_finite=True, original_checkpoint_state_unchanged=True, ppo_epochs=15,
                    num_minibatches=1, median_update_seconds=seconds, speedup_vs_baseline=speedup,
                    timed_update_seconds=[seconds, seconds, seconds],
                    baseline_repeat_bitwise_exact=True,
                    comparison=dict(passed=True, groups={name: dict(exact=True)
                        for name in ("counters_rng_value_norm", "rollout_metrics")}),
                    active_update_comparison={name: dict(passed=True, inactive_members_exact=True)
                        for name in ("actor_params", "critic_params")}, policy_probe=dict(passed=True))

    def checkpoint(self, update):
        path = self.run / "checkpoints" / f"update_{update:06d}.msgpack"
        path.write_bytes(f"opaque full training state {update}".encode())
        candidates = []
        history = []
        for index in range(1, update + 1):
            model = self.run / f"model_{index}.msgpack"
            model.write_bytes(f"actor and critic {index}".encode())
            self.dump(Path(str(model) + ".json"), dict(format=IMPLEMENTATION_VERSION + "-agent",
                payload_sha256=migration.sha256(model), provenance=dict(method="fcp", member_id=1, member_seed=1,
                    environment_steps=index * 40000, source_sha256=self.sources)))
            row = dict(environment_steps=index * 40000, task_return=float(index), model_path=str(model))
            candidates.append(row)
            history.append(dict(environment_steps=index * 40000, task_return=float(index)))
        snapshot = Path(str(path) + ".candidates.json")
        self.dump(snapshot, dict(candidates={"1": candidates, "2": []}, return_history={"1": history, "2": []}))
        self.dump(Path(str(path) + ".json"), dict(format=IMPLEMENTATION_VERSION, upstream_commit=HSP_SOURCE_COMMIT,
            config=self.old_protocol, config_sha256=fingerprint(self.old_protocol), payload_sha256=migration.sha256(path),
            candidate_snapshot_sha256=migration.sha256(snapshot), update_count=update, environment_steps=update * 40000))
        return path

    def prepare(self):
        return migration.prepare_migration(self.resume_checkpoint, self.destination, self.new_protocol,
                                           self.benchmark_path, root=self.root)

    def enable_unroll_fixture(self, *, explicit_old_default=False):
        pairs = {}
        for index, relative in enumerate(("hsp_gpu/population_training.py", "hsp_gpu/population_runner.py",
                                         "scripts/run_overcooked_population.py", "scripts/gpu2_monitor.py")):
            path = self.root / relative
            old = str(index + 2) * 64
            path.write_text(f"reviewed unroll hook {index}")
            new = migration.sha256(path)
            pairs[relative] = (old, new)
            self.sources[str(path)] = old
        if explicit_old_default:
            self.cfg["execution"] = dict(gradient_scan_unroll=1)
        self.cfg["steps_per_member"] = 800000
        self.old_protocol = dict(configuration=self.cfg, source_sha256=self.sources)
        self.new_protocol = deepcopy(self.old_protocol)
        self.new_protocol["configuration"]["execution"] = dict(gradient_scan_unroll=2)
        self.new_protocol["source_sha256"] = {str(self.root / relative): pair[1] for relative, pair in pairs.items()}
        patcher = patch.object(migration, "APPROVED_UNROLL_SOURCE_PAIRS", pairs)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dump(self.protocol_path, self.old_protocol)
        self.benchmark_checkpoint = self.checkpoint(1)
        self.resume_checkpoint = self.checkpoint(2)
        golden_checkpoint = self.checkpoint(13)
        script = self.root / "scripts/benchmark_overcooked_unroll.py"
        script.write_text("verified unroll benchmark")
        self.report.update(format="overcooked-population-unroll-benchmark-v1",
                           benchmark_source_sha256=migration.sha256(script),
                           comparison_helper_sha256=migration.sha256(self.root / "scripts/benchmark_overcooked_population.py"),
                           protocol_sha256=migration.sha256(self.protocol_path),
                           checkpoint_sha256=migration.sha256(self.benchmark_checkpoint),
                           golden_checkpoint=str(golden_checkpoint), golden_checkpoint_sha256=migration.sha256(golden_checkpoint),
                           baseline_continuation_updates=12, baseline_continuation_bitwise_exact=True,
                           execution_source_changes=[dict(path=str(self.root / relative), recorded_sha256=pair[0],
                                                          current_sha256=pair[1]) for relative, pair in pairs.items()],
                           cases=[self.case(400, 6., 1.), self.case(400, 4., 1.5)])
        self.report.pop("host_only_source_changes")
        self.report["cases"][0]["gradient_scan_unroll"] = 1
        self.report["cases"][0]["baseline_continuation_bitwise_exact"] = True
        self.report["cases"][1]["gradient_scan_unroll"] = 2
        self.dump(self.benchmark_path, self.report)

    def enable_math_fixture(self):
        self.enable_unroll_fixture()
        historical = self.root / "outputs/historical_unroll/benchmark.json"
        historical.parent.mkdir()
        self.dump(historical, self.report)
        pairs = deepcopy(migration.APPROVED_UNROLL_SOURCE_PAIRS)
        self.monitor.write_text("math diagnostic registration")
        pairs["scripts/gpu2_monitor.py"] = (pairs["scripts/gpu2_monitor.py"][0], migration.sha256(self.monitor))
        patcher = patch.object(migration, "APPROVED_MATH_SOURCE_PAIRS", pairs)
        patcher.start()
        self.addCleanup(patcher.stop)
        intermediate_pair = (pairs["scripts/gpu2_monitor.py"][0], "a" * 64)
        patcher = patch.object(migration, "APPROVED_MONITOR_HASH_PAIR", intermediate_pair)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.new_protocol["configuration"].pop("execution")
        self.new_protocol["configuration"]["gradient_microbatch_size"] = 2000
        self.new_protocol["source_sha256"][str(self.monitor)] = migration.sha256(self.monitor)
        self.report.update(format="overcooked-population-execution-benchmark-v1",
                           benchmark_source_sha256=migration.sha256(self.root / "scripts/benchmark_overcooked_population.py"),
                           host_only_source_changes=[dict(path=str(self.monitor), recorded_sha256=intermediate_pair[0],
                                                          current_sha256=intermediate_pair[1])],
                           cases=[self.case(400, 6., 1.), self.case(2000, 3., 2.)])
        self.report.pop("execution_source_changes")
        self.report["cases"][1]["comparison"]["passed"] = False
        self.report["cases"][1]["eligible"] = False
        self.report["cases"][1]["active_update_comparison"]["actor_params"]["passed"] = False
        self.report["cases"][1]["policy_probe"]["passed"] = False
        self.dump(self.benchmark_path, self.report)
        script = self.root / "scripts/diagnose_fcp_microbatch_math.py"
        script.write_text("fixed mathematical and actual-rollout checks")
        role = dict(passed=True, gradient_relative_l2=1e-5, gradient_max_abs=1e-7, adam_delta_relative_l2=1e-4,
                    clipping_inactive=True, optimizer_counts=dict(exact=True), parameter_delta=dict(inactive_members_exact=True),
                    **{key: dict(within_tolerance=True) for key in ("parameters", "mu", "nu")})
        state = dict(passed=True, actor=deepcopy(role), critic=deepcopy(role), diagnostic_update_epochs=1,
                     production_update_epochs=15, exact_state=dict(exact=True), exact_rollout=dict(exact=True),
                     raw_loss_entropy=dict(within_tolerance=True))
        self.math_report = dict(format="overcooked-fcp-microbatch-math-validation-v1", status="complete", overall_passed=True,
            diagnostic_source_sha256=migration.sha256(script), gradient_microbatch_size_before=400,
            gradient_microbatch_size_after=2000, gradient_scan_unroll=1,
            gates=migration.MATH_GATES, production_training_updates=0, input_states_unchanged=True,
            helper_sha256={str(self.root / relative): migration.sha256(self.root / relative) for relative in (
                "scripts/benchmark_overcooked_population.py", "scripts/benchmark_overcooked_unroll.py")},
            protocol=str(self.protocol_path), protocol_sha256=migration.sha256(self.protocol_path),
            checkpoint=str(self.benchmark_checkpoint), checkpoint_sha256=migration.sha256(self.benchmark_checkpoint),
            execution_source_changes=[dict(path=str(self.root / relative), recorded_sha256=pair[0], current_sha256=pair[1])
                                      for relative, pair in pairs.items()],
            mathematical_update_validation=dict(passed=True, states={"initialized": deepcopy(state), "trained": deepcopy(state)}),
            policy_distance_validation=dict(passed=True, observation_count=4096, full_update_epochs=15, inference_batch=400,
                                            mean_kl=1e-5, p99_kl=1e-4, greedy_disagreement=.005,
                                            finite=True, rollout_time_steps_covered=400),
            baseline_continuation_evidence=dict(path=str(historical), sha256=migration.sha256(historical)))
        self.math_path = self.root / "outputs/math_validation.json"
        self.dump(self.math_path, self.math_report)

    def prepare_math(self):
        return migration.prepare_migration(self.resume_checkpoint, self.destination, self.new_protocol,
                                           self.benchmark_path, math_evidence=self.math_path, root=self.root)

    def test_math_acceptance_keeps_failed_strict_result_and_unchanged_training_state(self):
        self.enable_math_fixture()
        strict_bytes = self.benchmark_path.read_bytes()
        report = self.prepare_math()
        self.assertEqual(report["acceptance_mode"], "mathematical_and_policy_distance")
        self.assertIs(report["mathematical_acceptance"]["original_strict_comparison_passed"], False)
        self.assertEqual(self.benchmark_path.read_bytes(), strict_bytes)
        self.assertEqual(Path(report["target_checkpoint"]).read_bytes(), self.resume_checkpoint.read_bytes())

    def test_math_acceptance_rejects_new_failed_or_out_of_bound_evidence(self):
        self.enable_math_fixture()
        changes = (
            lambda value: value.update(overall_passed=False),
            lambda value: value["mathematical_update_validation"]["states"]["trained"]["actor"].update(gradient_relative_l2=.01),
            lambda value: value["policy_distance_validation"].update(mean_kl=.002),
            lambda value: value["policy_distance_validation"].update(observation_count=100),
        )
        for change in changes:
            report = deepcopy(self.math_report)
            change(report)
            self.dump(self.math_path, report)
            with self.assertRaises(ValueError):
                self.prepare_math()
            self.assertFalse(self.destination.exists())

    def test_math_acceptance_rejects_other_microbatch_or_unroll_change(self):
        self.enable_math_fixture()
        self.new_protocol["configuration"]["gradient_microbatch_size"] = 4000
        with self.assertRaisesRegex(ValueError, "only permits microbatch400 to2000"):
            self.prepare_math()
        self.new_protocol["configuration"]["gradient_microbatch_size"] = 400
        self.new_protocol["configuration"]["execution"] = dict(gradient_scan_unroll=2)
        with self.assertRaisesRegex(ValueError, "only permits microbatch400 to2000"):
            self.prepare_math()

    def test_math_acceptance_rejects_changed_historical_evidence(self):
        self.enable_math_fixture()
        path = Path(self.math_report["baseline_continuation_evidence"]["path"])
        path.write_text(path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "Historical continuation evidence checksum"):
            self.prepare_math()

    def test_math_uses_only_reviewed_complete_timing_prefix_after_later_oom(self):
        self.enable_math_fixture()
        self.report["status"] = "running"
        self.report.pop("baseline_bitwise_repeat_verified")
        self.report["cases"].append(self.case(4000, 2.5, 2.4))
        self.dump(self.benchmark_path, self.report)
        failure = self.benchmark_path.parent / "failure.json"
        self.dump(failure, dict(status="failed", error="XlaRuntimeError: RESOURCE_EXHAUSTED: later allocation"))
        monitor = self.benchmark_path.parent / "launches/one/monitor.json"
        monitor.parent.mkdir(parents=True)
        self.dump(monitor, dict(status="failed", returncode=1))
        with self.assertRaisesRegex(ValueError, "reviewed partial timing"):
            self.prepare_math()
        hashes = {migration.sha256(self.benchmark_path): dict(failure_sha256=migration.sha256(failure),
                                                            monitor_sha256=migration.sha256(monitor))}
        with patch.object(migration, "APPROVED_PARTIAL_TIMING", hashes):
            report = self.prepare_math()
        self.assertEqual(report["benchmark"]["partial_timing_evidence"]["report_status"], "running")
        self.assertIs(report["mathematical_acceptance"]["original_strict_comparison_passed"], False)

    def enable_optimizer_fixture(self):
        self.enable_math_fixture()
        self.math_report["overall_passed"] = False
        self.math_report["mathematical_update_validation"]["passed"] = False
        self.math_report["policy_distance_validation"].update(passed=False, mean_kl=.000103, p99_kl=.001054)
        for state in self.math_report["mathematical_update_validation"]["states"].values():
            state["passed"] = False
            for key in ("exact_state", "exact_rollout", "raw_loss_entropy"):
                state[key]["finite"] = True
            for role in ("actor", "critic"):
                item = state[role]
                item.update(passed=False, gradient_relative_l2=.000135, recorded_preclip_gradient_norms=[.3, .300001])
                item["optimizer_counts"]["finite"] = True
                for key in ("parameters", "mu", "nu"):
                    item[key].update(finite=True, max_abs=1e-6, atol=2e-5, rtol=0.)
        initialized_critic = self.math_report["mathematical_update_validation"]["states"]["initialized"]["critic"]
        initialized_critic.update(clipping_inactive=False, recorded_preclip_gradient_norms=[35.13665, 35.136654])
        self.dump(self.math_path, self.math_report)

    def prepare_optimizer(self):
        return migration.prepare_migration(self.resume_checkpoint, self.destination, self.new_protocol,
            self.benchmark_path, optimizer_evidence=self.math_path, root=self.root)

    def test_optimizer_decision_keeps_old_failures_and_cross_binds_hashes(self):
        self.enable_optimizer_fixture()
        original = self.math_path.read_bytes()
        report = self.prepare_optimizer()
        self.assertEqual(report["acceptance_mode"], "optimizer_update_and_execution_audit")
        decision = migration.read(report["decision"]["path"])
        self.assertIs(decision["original_math_overall_passed"], False)
        self.assertIs(decision["original_strict_comparison_passed"], False)
        self.assertEqual(self.math_path.read_bytes(), original)
        core = deepcopy(report)
        core.pop("decision")
        self.assertEqual(decision["migration_core_sha256"], fingerprint(core))
        self.assertEqual(report["decision"]["sha256"], migration.sha256(report["decision"]["path"]))

    def test_optimizer_rejects_bad_counts_clipping_moments_delta_or_inactive_state(self):
        self.enable_optimizer_fixture()
        changes = (
            lambda r: r["optimizer_counts"].update(exact=False),
            lambda r: r.update(recorded_preclip_gradient_norms=[9.999, 10.001]),
            lambda r: r.update(recorded_preclip_gradient_norms=[30., 35.]),
            lambda r: r["mu"].update(max_abs=3e-5),
            lambda r: r.update(adam_delta_relative_l2=.002),
            lambda r: r["parameter_delta"].update(inactive_members_exact=False),
        )
        for change in changes:
            report = deepcopy(self.math_report)
            change(report["mathematical_update_validation"]["states"]["trained"]["actor"])
            self.dump(self.math_path, report)
            with self.assertRaises(ValueError):
                self.prepare_optimizer()
            self.assertFalse(self.destination.exists())

    def test_math_and_optimizer_modes_are_mutually_exclusive(self):
        self.enable_optimizer_fixture()
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            migration.prepare_migration(self.resume_checkpoint, self.destination, self.new_protocol,
                self.benchmark_path, math_evidence=self.math_path, optimizer_evidence=self.math_path, root=self.root)

    def test_unroll_preserves_default_one_and_full_state(self):
        self.enable_unroll_fixture()
        report = self.prepare()
        self.assertEqual(report["execution_change"]["mode"], "scan_unroll")
        self.assertEqual(report["execution_change"]["gradient_microbatch_size_after"], 400)
        self.assertEqual(report["execution_change"]["gradient_scan_unroll_before"], 1)
        self.assertEqual(report["execution_change"]["gradient_scan_unroll_after"], 2)
        self.assertEqual(Path(report["target_checkpoint"]).read_bytes(), self.resume_checkpoint.read_bytes())
        self.assertEqual(len(report["source_changes"]), 4)

    def test_unroll_accepts_explicit_one_but_rejects_mixed_changes(self):
        self.enable_unroll_fixture(explicit_old_default=True)
        self.new_protocol["configuration"]["gradient_microbatch_size"] = 2000
        with self.assertRaisesRegex(ValueError, "cannot change together"):
            self.prepare()
        self.new_protocol["configuration"]["gradient_microbatch_size"] = 400
        report = self.prepare()
        self.assertEqual(report["execution_change"]["gradient_scan_unroll_before"], 1)

    def test_unroll_rejects_unreviewed_kernel_change_and_weakened_evidence(self):
        self.enable_unroll_fixture()
        kernel = self.root / "hsp_gpu/population_training.py"
        original = kernel.read_text()
        kernel.write_text(original + " extra math change")
        self.new_protocol["source_sha256"][str(kernel)] = migration.sha256(kernel)
        with self.assertRaisesRegex(ValueError, "Unapproved source"):
            self.prepare()
        kernel.write_text(original)
        self.new_protocol["source_sha256"][str(kernel)] = migration.sha256(kernel)
        self.report["cases"][1]["comparison"]["passed"] = False
        self.dump(self.benchmark_path, self.report)
        with self.assertRaisesRegex(ValueError, "full PPO update"):
            self.prepare()

    def test_unroll_rejects_microbatch_change_hidden_in_benchmark(self):
        self.enable_unroll_fixture()
        self.report["cases"][1]["gradient_microbatch_size"] = 2000
        self.dump(self.benchmark_path, self.report)
        with self.assertRaisesRegex(ValueError, "preserve microbatch400"):
            self.prepare()

    def test_unroll_rejects_other_execution_changes(self):
        self.enable_unroll_fixture()
        self.new_protocol["configuration"]["execution"]["deterministic_kernels"] = False
        with self.assertRaisesRegex(ValueError, "Only the FCP"):
            self.prepare()

    def test_unroll_rejects_comparison_helper_changes_after_benchmark(self):
        self.enable_unroll_fixture()
        (self.root / "scripts/benchmark_overcooked_population.py").write_text("loosened comparison thresholds")
        with self.assertRaisesRegex(ValueError, "comparison-helper"):
            self.prepare()

    def test_unroll_rejects_missing_historical_replay_or_wrong_golden_checkpoint(self):
        self.enable_unroll_fixture()
        for field, value in (("baseline_continuation_bitwise_exact", False),
                             ("golden_checkpoint_sha256", "0" * 64)):
            report = deepcopy(self.report)
            report[field] = value
            self.dump(self.benchmark_path, report)
            with self.assertRaisesRegex(ValueError, "historical 12-update"):
                self.prepare()

    def test_copies_complete_state_without_rewriting_original_and_keeps_later_history(self):
        original_metadata = Path(str(self.resume_checkpoint) + ".json").read_bytes()
        report = self.prepare()
        target = Path(report["target_checkpoint"])
        self.assertEqual(target.read_bytes(), self.resume_checkpoint.read_bytes())
        self.assertEqual(Path(str(target) + ".candidates.json").read_bytes(),
                         Path(str(self.resume_checkpoint) + ".candidates.json").read_bytes())
        self.assertEqual(Path(str(self.resume_checkpoint) + ".json").read_bytes(), original_metadata)
        metadata = migration.read(str(target) + ".json")
        self.assertEqual(metadata["config_sha256"], fingerprint(self.new_protocol))
        self.assertEqual(metadata["execution_migration"]["sha256"], migration.sha256(self.destination / "migration.json"))
        self.assertEqual(report["original_update"], 2)
        self.assertEqual(report["benchmark"]["checkpoint_update"], 1)
        self.assertEqual(len(report["candidate_file_sha256"]), 4)

    def test_rejects_any_scientific_setting_change(self):
        self.new_protocol["configuration"]["ppo"]["update_epochs"] = 5
        with self.assertRaisesRegex(ValueError, "Only the FCP"):
            self.prepare()
        self.assertFalse(self.destination.exists())

    def test_rejects_kernel_or_unapproved_monitor_change(self):
        for path in self.new_protocol["source_sha256"]:
            before = self.new_protocol["source_sha256"][path]
            self.new_protocol["source_sha256"][path] = "0" * 64
            with self.assertRaisesRegex(ValueError, "source checksum"):
                self.prepare()
            self.new_protocol["source_sha256"][path] = before
        with patch.object(migration, "APPROVED_MONITOR_HASH_PAIR", ("wrong", "pair")):
            with self.assertRaisesRegex(ValueError, "Unapproved source"):
                self.prepare()

    def test_rejects_missing_or_failed_numerical_gates_and_no_speedup(self):
        mutations = (
            lambda r: r.update(status="running"),
            lambda r: r.update(baseline_bitwise_repeat_verified=False),
            lambda r: r["cases"][1]["comparison"].update(passed=False),
            lambda r: r["cases"][1]["active_update_comparison"].pop("actor_params"),
            lambda r: r["cases"][1].update(median_update_seconds=6., speedup_vs_baseline=1.),
        )
        for change in mutations:
            report = deepcopy(self.report)
            change(report)
            self.dump(self.benchmark_path, report)
            with self.assertRaises(ValueError):
                self.prepare()
            self.assertFalse(self.destination.exists())

    def test_rejects_tampered_state_and_candidate_payload(self):
        self.resume_checkpoint.write_bytes(b"corrupt state")
        with self.assertRaisesRegex(ValueError, "payload checksum"):
            self.prepare()
        self.resume_checkpoint = self.checkpoint(2)
        (self.run / "model_1.msgpack").write_bytes(b"changed actor")
        with self.assertRaisesRegex(ValueError, "Candidate payload"):
            self.prepare()

    def test_rejects_incomplete_history_even_with_updated_checksum(self):
        path = Path(str(self.resume_checkpoint) + ".candidates.json")
        value = migration.read(path)
        value["return_history"]["1"].pop()
        self.dump(path, value)
        metadata_path = Path(str(self.resume_checkpoint) + ".json")
        metadata = migration.read(metadata_path)
        metadata["candidate_snapshot_sha256"] = migration.sha256(path)
        self.dump(metadata_path, metadata)
        with self.assertRaisesRegex(ValueError, "Full return history"):
            self.prepare()

    def test_rejects_benchmark_from_other_run_or_source(self):
        self.report["checkpoint_sha256"] = "0" * 64
        self.dump(self.benchmark_path, self.report)
        with self.assertRaisesRegex(ValueError, "checkpoint identity"):
            self.prepare()


if __name__ == "__main__":
    unittest.main()
