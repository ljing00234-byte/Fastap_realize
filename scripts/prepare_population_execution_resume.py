"""Prepare an auditable, host-only FCP execution migration after a passed benchmark.

The original checkpoint is immutable. Only gradient_microbatch_size OR execution
gradient_scan_unroll may change. The serialized training state and complete
candidate history remain byte-identical; mixed changes are rejected.
This tool imports no GPU framework and never starts training.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu import HSP_SOURCE_COMMIT, IMPLEMENTATION_VERSION
from hsp_gpu.checkpoints import fingerprint
from scripts.run_overcooked_population import build_protocol

APPROVED_MONITOR_HASH_PAIR = (
    "cc6d86dd25a2f4f57a0d4c37408c12c47882d3aed5c505e37d0fbe46068ae810",
    "8c04189c20c59f0d28a83d0443b87244ae7ed135f639c45a371638ffdd1178e8",
)
MONITOR_CHANGE_REASON = "Register the independent FCP benchmark in shared GPU pending-allocation accounting."
APPROVED_UNROLL_SOURCE_PAIRS = {
    "hsp_gpu/population_training.py": (
        "bdd46c5d27ac2e6339baf60adeafc092a60303dc20888f5db7fcf512943b6ce1",
        "b8ae558b3c18014e378f7eb22030196e8a4c0619c390a60950a42e28e0ebb2a8"),
    "hsp_gpu/population_runner.py": (
        "733190da12455c3bc44c42261b8a5278000c046b04f327e82ce97fa73f4da8bb",
        "d8713ae176e37919eeba237784a7aee07ee3589f11b638bbc8b4ad79954118a1"),
    "scripts/run_overcooked_population.py": (
        "7187faaf2c019e0d94a7164bfdb5502cbb23586e5e28784a40e9a69c4eabf51c",
        "42155ad51b3767c59080167ec2f1eab32561d930634afe1a381940a49d754189"),
    "scripts/gpu2_monitor.py": (
        "cc6d86dd25a2f4f57a0d4c37408c12c47882d3aed5c505e37d0fbe46068ae810",
        "56f0f8b84150bf847edc8f71615da3030fe5210e3a6d07f0f561186a6049b016"),
}
UNROLL_SOURCE_CHANGE_REASON = "Expose only the accumulation scan unroll execution setting; preserve chunk shape and reduction order."
APPROVED_MATH_SOURCE_PAIRS = {
    **APPROVED_UNROLL_SOURCE_PAIRS,
    "scripts/gpu2_monitor.py": (
        "cc6d86dd25a2f4f57a0d4c37408c12c47882d3aed5c505e37d0fbe46068ae810",
        "ce9061bd6f5aee84d12d393538b48e8de6d57971fe21c5450c028bb4c1bde562"),
}
FORMAT = "overcooked-population-execution-migration-v1"
APPROVED_PARTIAL_TIMING = {
    "4be2e98d11b6acd9995fc36b7f44ed0767471b6726528067b4cb862349648922": {
        "failure_sha256": "cfba12fe5027a0ec55f38a03c50aef2ad04dc5aa2568dcc4afdc9958b24bf463",
        "monitor_sha256": "7b89fef047e34c1474d5f5ee28c2e56b9ef3ffbf75baea6eccac66070b643c7e",
    },
}
MATH_GATES = dict(gradient_relative_l2_max=1e-4, adam_delta_relative_l2_max=1e-3,
                  float_absolute_error_max=2e-5, policy_mean_kl_max=1e-4,
                  policy_p99_kl_max=1e-3, greedy_disagreement_max=.01)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def project_path(path, root):
    path = Path(path)
    path = (root / path if not path.is_absolute() else path).resolve()
    path.relative_to(root)
    return path


def validate_configuration_change(old, new):
    before, after = deepcopy(old), deepcopy(new)
    old_size, new_size = before.pop("gradient_microbatch_size"), after.pop("gradient_microbatch_size")
    unrolls = []
    for cfg in (before, after):
        execution = cfg.pop("execution", {})
        if not isinstance(execution, dict):
            raise ValueError("execution must be an object")
        unrolls.append(execution.pop("gradient_scan_unroll", 1))
        if execution:
            cfg["execution"] = execution
    old_unroll, new_unroll = unrolls
    if fingerprint(before) != fingerprint(after) or old.get("method") != "fcp":
        raise ValueError("Only the FCP gradient_microbatch_size OR execution.gradient_scan_unroll may change")
    if any(type(value) is not int or value <= 0 for value in (old_size, new_size, old_unroll, new_unroll)):
        raise ValueError("Execution sizes must be positive integers")
    if old_size != 400 or old_unroll != 1:
        raise ValueError("Execution migration requires the original microbatch400/unroll1 baseline")
    if old_size != new_size and old_unroll != new_unroll:
        raise ValueError("Microbatch and scan unroll cannot change together")
    samples = old["ppo"]["num_envs"] * old["ppo"]["rollout_length"] * 2
    if new_size != old_size:
        if new_size <= old_size or samples % new_size:
            raise ValueError("The new microbatch must increase the 400-sample baseline and partition the full minibatch")
        return dict(mode="microbatch", parameter="gradient_microbatch_size", before=old_size, after=new_size,
                    gradient_microbatch_size_before=old_size, gradient_microbatch_size_after=new_size)
    if new_unroll <= old_unroll:
        raise ValueError("Execution migration must increase microbatch OR scan unroll")
    return dict(mode="scan_unroll", parameter="gradient_scan_unroll", before=old_unroll, after=new_unroll,
                gradient_microbatch_size_before=old_size, gradient_microbatch_size_after=new_size,
                gradient_scan_unroll_before=old_unroll, gradient_scan_unroll_after=new_unroll)


def validate_source_change(old, new, *, root, mode="microbatch"):
    if old.keys() != new.keys():
        raise ValueError("Source-file identity set changed")
    source_pairs = APPROVED_MATH_SOURCE_PAIRS if mode == "math_microbatch" else APPROVED_UNROLL_SOURCE_PAIRS
    if mode in ("scan_unroll", "math_microbatch") and not source_pairs:
        raise ValueError("No reviewed execution source changes have been approved")
    changes = []
    for name, before in old.items():
        path = project_path(name, root)
        after = new[name]
        if sha256(path) != after:
            raise ValueError(f"Current source checksum mismatch: {path}")
        if before != after:
            approved = (APPROVED_MONITOR_HASH_PAIR if path == root / "scripts/gpu2_monitor.py" else None)
            if mode in ("scan_unroll", "math_microbatch"):
                approved = source_pairs.get(str(path.relative_to(root)))
            if (before, after) != approved:
                raise ValueError(f"Unapproved source change: {path}")
            changes.append(dict(path=str(path), recorded_sha256=before, current_sha256=after,
                                reason=MONITOR_CHANGE_REASON if path.name == "gpu2_monitor.py" else UNROLL_SOURCE_CHANGE_REASON))
    if mode in ("scan_unroll", "math_microbatch"):
        for relative, pair in source_pairs.items():
            path = str(root / relative)
            if (old.get(path), new.get(path)) != pair:
                raise ValueError(f"Required reviewed scan-unroll source pair missing: {path}")
    return changes


def checked_checkpoint(path, *, root):
    path = project_path(path, root)
    metadata_path = Path(str(path) + ".json")
    snapshot_path = Path(str(path) + ".candidates.json")
    metadata = read(metadata_path)
    if metadata.get("format") != IMPLEMENTATION_VERSION or metadata.get("upstream_commit") != HSP_SOURCE_COMMIT:
        raise ValueError("Checkpoint implementation/source version mismatch")
    if metadata.get("config_sha256") != fingerprint(metadata["config"]):
        raise ValueError("Checkpoint effective-configuration checksum mismatch")
    if sha256(path) != metadata.get("payload_sha256"):
        raise ValueError("Checkpoint payload checksum mismatch")
    if sha256(snapshot_path) != metadata.get("candidate_snapshot_sha256"):
        raise ValueError("Checkpoint candidate-history checksum mismatch")
    cfg = metadata["config"]["configuration"]
    step_size = cfg["ppo"]["num_envs"] * cfg["ppo"]["rollout_length"]
    updates = metadata.get("update_count")
    target_updates = cfg["steps_per_member"] // step_size * cfg["population_size"]
    if type(updates) is not int or not 0 < updates < target_updates or metadata.get("environment_steps") != updates * step_size:
        raise ValueError("Checkpoint counters are inconsistent or already complete")
    return path, metadata_path, snapshot_path, metadata


def validate_partial_timing(path, report):
    approved = APPROVED_PARTIAL_TIMING.get(sha256(path))
    if approved is None or report.get("status") != "running":
        raise ValueError("Only the reviewed partial timing artifact may supply completed-case timings")
    failure_path = path.parent / "failure.json"
    monitor_paths = list(path.parent.glob("launches/*/monitor.json"))
    if (sha256(failure_path) != approved["failure_sha256"] or len(monitor_paths) != 1
            or sha256(monitor_paths[0]) != approved["monitor_sha256"]):
        raise ValueError("Partial timing failure/monitor evidence changed")
    failure, monitor = read(failure_path), read(monitor_paths[0])
    cases = report.get("cases", [])
    if (failure.get("status") != "failed" or "RESOURCE_EXHAUSTED" not in failure.get("error", "")
            or monitor.get("status") != "failed" or monitor.get("returncode") != 1
            or [case.get("gradient_microbatch_size") for case in cases] != [400, 2000, 4000]
            or any(case.get("status") != "complete" for case in cases)
            or cases[0].get("baseline_repeat_bitwise_exact") is not True):
        raise ValueError("Partial timing does not show the reviewed completed prefix before later OOM")
    return dict(report_status="running", completed_cases=[400, 2000, 4000],
                later_candidate_failed=True, failure_path=str(failure_path), failure_sha256=sha256(failure_path),
                monitor_path=str(monitor_paths[0]), monitor_sha256=sha256(monitor_paths[0]),
                interpretation="Only the completed400/2000 timing cases are used; the overall benchmark did not finish.")


def validate_benchmark(path, *, old_checkpoint, old_metadata, new_protocol, changes, root,
                       allow_nonidentical_update=False):
    path = project_path(path, root)
    report = read(path)
    execution_change = validate_configuration_change(old_metadata["config"]["configuration"], new_protocol["configuration"])
    unroll_mode = execution_change["mode"] == "scan_unroll"
    if allow_nonidentical_update and (unroll_mode or execution_change["before"] != 400 or execution_change["after"] != 2000):
        raise ValueError("Mathematical acceptance only supports microbatch400 to2000")
    partial_timing = (validate_partial_timing(path, report)
                      if allow_nonidentical_update and report.get("status") != "complete" else None)
    expected_format = "overcooked-population-unroll-benchmark-v1" if unroll_mode else "overcooked-population-execution-benchmark-v1"
    if (report.get("format") != expected_format
            or (report.get("status") != "complete" and partial_timing is None)
            or report.get("production_training_updates") != 0
            or report.get("kernel_sources_verified") is not True
            or report.get("all_state_arrays_on_gpu") is not True
            or (report.get("baseline_bitwise_repeat_verified") is not True and partial_timing is None)):
        raise ValueError("Benchmark is incomplete or lacks required numerical/runtime validation")
    benchmark_script = root / ("scripts/benchmark_overcooked_unroll.py" if unroll_mode else "scripts/benchmark_overcooked_population.py")
    if report.get("benchmark_source_sha256") != sha256(benchmark_script):
        raise ValueError("Benchmark implementation changed after evidence was recorded")
    if unroll_mode and report.get("comparison_helper_sha256") != sha256(root / "scripts/benchmark_overcooked_population.py"):
        raise ValueError("Benchmark comparison-helper implementation changed after evidence was recorded")
    source_protocol_path = project_path(report["protocol"], root)
    if report.get("protocol_sha256") != sha256(source_protocol_path):
        raise ValueError("Benchmark source-protocol checksum mismatch")
    source_protocol = read(source_protocol_path)
    effective = {key: source_protocol[key] for key in ("configuration", "source_sha256")}
    if old_metadata["config"] != effective:
        raise ValueError("Resume checkpoint differs from benchmark's original configuration or sources")
    benchmark_checkpoint, _, _, benchmark_metadata = checked_checkpoint(report["checkpoint"], root=root)
    if (benchmark_metadata["config"] != effective
            or report.get("checkpoint_sha256") != benchmark_metadata["payload_sha256"]
            or report.get("checkpoint_update") != benchmark_metadata["update_count"]
            or report.get("checkpoint_environment_steps") != benchmark_metadata["environment_steps"]):
        raise ValueError("Benchmark checkpoint identity does not match its report")
    original_run = source_protocol_path.parent
    if (old_checkpoint.parent != original_run / "checkpoints"
            or benchmark_checkpoint.parent != original_run / "checkpoints"
            or old_metadata["update_count"] < benchmark_metadata["update_count"]):
        raise ValueError("Resume must use the same original run at or after the benchmark checkpoint")
    continuation = None
    if unroll_mode:
        golden, _, _, golden_metadata = checked_checkpoint(report["golden_checkpoint"], root=root)
        if (golden.parent != original_run / "checkpoints" or golden_metadata["config"] != effective
                or report.get("golden_checkpoint_sha256") != golden_metadata["payload_sha256"]
                or report.get("baseline_continuation_updates") != 12
                or golden_metadata["update_count"] != benchmark_metadata["update_count"] + 12
                or report.get("baseline_continuation_bitwise_exact") is not True):
            raise ValueError("Unroll baseline must replay exactly to the original run's historical 12-update checkpoint")
        continuation = dict(checkpoint=str(golden), payload_sha256=golden_metadata["payload_sha256"],
                            update=golden_metadata["update_count"], continuation_updates=12, bitwise_exact=True)
    expected_changes = {(row["path"], row["recorded_sha256"], row["current_sha256"]) for row in changes}
    if allow_nonidentical_update:
        expected_changes = {(str(root / "scripts/gpu2_monitor.py"), *APPROVED_MONITOR_HASH_PAIR)}
    changes_key = "execution_source_changes" if unroll_mode else "host_only_source_changes"
    observed_changes = {(row["path"], row["recorded_sha256"], row["current_sha256"])
                        for row in report.get(changes_key, [])}
    if observed_changes != expected_changes:
        raise ValueError("Benchmark source changes differ from the permitted migration")
    cases = report.get("cases", [])
    parameter = execution_change["parameter"]
    sizes = [row.get(parameter) for row in cases]
    if len(set(sizes)) != len(sizes):
        raise ValueError("Benchmark contains duplicate execution candidates")
    baseline = next((row for row in cases if row.get(parameter) == execution_change["before"]), None)
    selected = next((row for row in cases if row.get(parameter) == execution_change["after"]), None)
    for case in (baseline, selected):
        numerical_gate_required = not allow_nonidentical_update or case is baseline
        if (case is None or case.get("status") != "complete"
                or (numerical_gate_required and case.get("eligible") is not True)
                or case.get("within_compiler_budget") is not True
                or case.get("timed_final_state_finite") is not True
                or case.get("original_checkpoint_state_unchanged") is not True
                or (numerical_gate_required and case.get("comparison", {}).get("passed") is not True)
                or case.get("ppo_epochs") != effective["configuration"]["ppo"]["update_epochs"]
                or case.get("num_minibatches") != effective["configuration"]["ppo"]["num_minibatches"]):
            raise ValueError("Selected benchmark and baseline must pass the full PPO update checks")
        if unroll_mode and case.get("gradient_microbatch_size") != 400:
            raise ValueError("Scan-unroll benchmark must preserve microbatch400")
        groups = case["comparison"].get("groups", {})
        if any(groups.get(name, {}).get("exact") is not True
               for name in ("counters_rng_value_norm", "rollout_metrics")):
            raise ValueError("Benchmark must preserve counters, RNG, ValueNorm and first-rollout metrics exactly")
        active = case.get("active_update_comparison", {})
        if numerical_gate_required and (any(active.get(name, {}).get("passed") is not True
               or active.get(name, {}).get("inactive_members_exact") is not True
               for name in ("actor_params", "critic_params")) or case.get("policy_probe", {}).get("passed") is not True):
            raise ValueError("Benchmark lacks parameter-update-relative or fixed-observation policy validation")
        seconds = case.get("median_update_seconds")
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Benchmark median timing is invalid")
        if allow_nonidentical_update:
            timings = case.get("timed_update_seconds", [])
            if (len(timings) < 3 or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in timings)
                    or not math.isclose(seconds, statistics.median(timings), rel_tol=1e-12)):
                raise ValueError("Mathematical acceptance requires at least3 complete timed updates and their true median")
    if baseline.get("baseline_repeat_bitwise_exact") is not True:
        raise ValueError("Baseline repeat was not bitwise exact")
    if unroll_mode and baseline.get("baseline_continuation_bitwise_exact") is not True:
        raise ValueError("Baseline case lacks exact historical continuation verification")
    speedup = baseline["median_update_seconds"] / selected["median_update_seconds"]
    measured = selected.get("speedup_vs_baseline", 0)
    if not math.isfinite(measured) or not math.isclose(measured, speedup, rel_tol=1e-9) or speedup <= 1.05:
        raise ValueError("Execution migration requires a measured speedup greater than 1.05")
    return dict(path=str(path), sha256=sha256(path), checkpoint=str(benchmark_checkpoint),
                checkpoint_sha256=benchmark_metadata["payload_sha256"],
                checkpoint_update=benchmark_metadata["update_count"],
                protocol=str(source_protocol_path), protocol_sha256=sha256(source_protocol_path),
                benchmark_source_sha256=report["benchmark_source_sha256"],
                comparison_helper_sha256=report.get("comparison_helper_sha256"),
                baseline_historical_continuation=continuation,
                original_strict_comparison_passed=selected["comparison"]["passed"],
                partial_timing_evidence=partial_timing,
                selected_case=selected, baseline_median_seconds=baseline["median_update_seconds"],
                speedup_vs_baseline=speedup,
                interpretation="Single-update numerical validation; not bitwise or long-run learning equivalence.")


def validate_candidate_snapshot(path, metadata, *, root):
    snapshot = read(path)
    cfg = metadata["config"]["configuration"]
    count = cfg["population_size"]
    expected_keys = {str(i + 1) for i in range(count)}
    if set(snapshot.get("candidates", {})) != expected_keys or set(snapshot.get("return_history", {})) != expected_keys:
        raise ValueError("Candidate/history member set is incomplete")
    step_size = cfg["ppo"]["num_envs"] * cfg["ppo"]["rollout_length"]
    per_member = cfg["steps_per_member"] // step_size
    candidate_files = {}
    for member in range(1, count + 1):
        updates = min(per_member, max(0, metadata["update_count"] - (member - 1) * per_member))
        history = snapshot["return_history"][str(member)]
        if [row["environment_steps"] for row in history] != [(i + 1) * step_size for i in range(updates)]:
            raise ValueError("Full return history does not match the checkpoint counters")
        if any(not math.isfinite(row["task_return"]) for row in history):
            raise ValueError("Nonfinite return history")
        seen = set()
        for candidate in snapshot["candidates"][str(member)]:
            steps = candidate["environment_steps"]
            if steps in seen or steps <= 0 or steps > updates * step_size:
                raise ValueError("Candidate steps are duplicated or beyond the checkpoint")
            seen.add(steps)
            model = project_path(candidate["model_path"], root)
            model_metadata_path = Path(str(model) + ".json")
            model_metadata = read(model_metadata_path)
            lineage = model_metadata.get("provenance", {})
            if (model_metadata.get("format") != IMPLEMENTATION_VERSION + "-agent"
                    or sha256(model) != model_metadata.get("payload_sha256")
                    or lineage.get("method") != "fcp" or lineage.get("member_id") != member
                    or lineage.get("member_seed") != cfg["member_seeds"][member - 1]
                    or lineage.get("environment_steps") != steps
                    or lineage.get("source_sha256") != metadata["config"]["source_sha256"]):
                raise ValueError("Candidate payload or lineage checksum mismatch")
            candidate_files[str(model)] = sha256(model)
            candidate_files[str(model_metadata_path)] = sha256(model_metadata_path)
    return candidate_files


def validate_historical_baseline(reference, *, old_metadata, root):
    """Verify the already recorded original-source 12-update replay evidence."""
    path = project_path(reference["path"], root)
    if sha256(path) != reference.get("sha256"):
        raise ValueError("Historical continuation evidence checksum mismatch")
    report = read(path)
    if (report.get("format") != "overcooked-population-unroll-benchmark-v1"
            or report.get("status") != "complete"
            or report.get("baseline_bitwise_repeat_verified") is not True
            or report.get("baseline_continuation_bitwise_exact") is not True
            or report.get("baseline_continuation_updates") != 12
            or report.get("benchmark_source_sha256") != sha256(root / "scripts/benchmark_overcooked_unroll.py")
            or report.get("comparison_helper_sha256") != sha256(root / "scripts/benchmark_overcooked_population.py")):
        raise ValueError("Historical baseline replay evidence is incomplete or changed")
    protocol_path = project_path(report["protocol"], root)
    protocol = read(protocol_path)
    effective = {key: protocol[key] for key in ("configuration", "source_sha256")}
    if sha256(protocol_path) != report.get("protocol_sha256") or effective != old_metadata["config"]:
        raise ValueError("Historical baseline protocol differs from the resumed original run")
    before, _, _, before_meta = checked_checkpoint(report["checkpoint"], root=root)
    golden, _, _, golden_meta = checked_checkpoint(report["golden_checkpoint"], root=root)
    if (before.parent != protocol_path.parent / "checkpoints" or golden.parent != before.parent
            or before_meta["config"] != effective or golden_meta["config"] != effective
            or report.get("checkpoint_sha256") != before_meta["payload_sha256"]
            or report.get("golden_checkpoint_sha256") != golden_meta["payload_sha256"]
            or golden_meta["update_count"] != before_meta["update_count"] + 12):
        raise ValueError("Historical baseline checkpoint identity or progression mismatch")
    baseline = next((case for case in report.get("cases", []) if case.get("gradient_scan_unroll") == 1), {})
    if (baseline.get("gradient_microbatch_size") != 400 or baseline.get("status") != "complete"
            or baseline.get("baseline_repeat_bitwise_exact") is not True
            or baseline.get("baseline_continuation_bitwise_exact") is not True):
        raise ValueError("Historical baseline case did not verify exact continuation")
    expected = {(str(root / name), *pair) for name, pair in APPROVED_UNROLL_SOURCE_PAIRS.items()}
    observed = {(row["path"], row["recorded_sha256"], row["current_sha256"])
                for row in report.get("execution_source_changes", [])}
    if observed != expected:
        raise ValueError("Historical replay source changes differ from the reviewed original hook changes")
    return dict(path=str(path), sha256=sha256(path), checkpoint=str(before),
                checkpoint_sha256=before_meta["payload_sha256"], golden_checkpoint=str(golden),
                golden_checkpoint_sha256=golden_meta["payload_sha256"], continuation_updates=12,
                baseline_continuation_bitwise_exact=True)


def validate_math_evidence(path, *, old_metadata, timing_evidence, changes, root, optimizer_acceptance=False):
    path = project_path(path, root)
    report = read(path)
    if (report.get("format") != "overcooked-fcp-microbatch-math-validation-v1"
            or report.get("status") != "complete" or (not optimizer_acceptance and report.get("overall_passed") is not True)
            or report.get("diagnostic_source_sha256") != sha256(root / "scripts/diagnose_fcp_microbatch_math.py")
            or report.get("gradient_microbatch_size_before") != 400
            or report.get("gradient_microbatch_size_after") != 2000
            or report.get("gradient_scan_unroll") != 1):
        raise ValueError("Mathematical execution evidence is incomplete, changed, or out of scope")
    helpers = report.get("helper_sha256", {})
    required_helpers = {str(root / "scripts/benchmark_overcooked_population.py")}
    if not required_helpers <= helpers.keys():
        raise ValueError("Mathematical evidence does not bind its comparison helpers")
    for name, expected in helpers.items():
        if sha256(project_path(name, root)) != expected:
            raise ValueError("Mathematical evidence comparison helper changed")
    if (report.get("gates") != MATH_GATES or report.get("production_training_updates") != 0
            or report.get("input_states_unchanged") is not True):
        raise ValueError("Mathematical evidence gates changed or diagnostic altered the input training state")
    protocol = project_path(report["protocol"], root)
    effective = {key: read(protocol)[key] for key in ("configuration", "source_sha256")}
    if (effective != old_metadata["config"] or sha256(protocol) != report.get("protocol_sha256")
            or str(protocol) != timing_evidence["protocol"]):
        raise ValueError("Mathematical evidence protocol differs from the timing and resumed run")
    checkpoint, _, _, metadata = checked_checkpoint(report["checkpoint"], root=root)
    if (str(checkpoint) != timing_evidence["checkpoint"] or metadata["config"] != effective
            or report.get("checkpoint_sha256") != metadata["payload_sha256"]):
        raise ValueError("Mathematical and timing evidence must identify the same original checkpoint")
    expected = {(row["path"], row["recorded_sha256"], row["current_sha256"]) for row in changes}
    observed = {(row["path"], row["recorded_sha256"], row["current_sha256"])
                for row in report.get("execution_source_changes", [])}
    if observed != expected:
        raise ValueError("Mathematical evidence source changes differ from the approved migration")
    validation = report.get("mathematical_update_validation", {})
    states = validation.get("states", {})
    if (not optimizer_acceptance and validation.get("passed") is not True) or set(states) != {"initialized", "trained"}:
        raise ValueError("Both initialized and trained first-epoch mathematical checks are required")
    for state in states.values():
        if ((not optimizer_acceptance and state.get("passed") is not True) or state.get("diagnostic_update_epochs") != 1
                or state.get("production_update_epochs") != 15
                or state.get("exact_state", {}).get("exact") is not True
                or state.get("exact_rollout", {}).get("exact") is not True
                or state.get("raw_loss_entropy", {}).get("within_tolerance") is not True):
            raise ValueError("First-epoch mathematical validation failed")
        for name in ("actor", "critic"):
            item = state.get(name, {})
            bounds = (("gradient_max_abs", 2e-5), ("adam_delta_relative_l2", 1e-3)) if optimizer_acceptance else (
                ("gradient_relative_l2", 1e-4), ("adam_delta_relative_l2", 1e-3))
            for key, maximum in bounds:
                value = item.get(key)
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
                    raise ValueError("First-epoch gradient/Adam numerical difference exceeds the declared bounds")
            if not optimizer_acceptance and item.get("clipping_inactive") is not True:
                raise ValueError("First-epoch gradient reconstruction requires inactive clipping")
            if ((not optimizer_acceptance and item.get("passed") is not True) or item.get("gradient_max_abs", math.inf) > 2e-5
                    or item.get("optimizer_counts", {}).get("exact") is not True
                    or item.get("parameter_delta", {}).get("inactive_members_exact") is not True
                    or any(item.get(key, {}).get("within_tolerance") is not True for key in ("parameters", "mu", "nu"))):
                raise ValueError("First-epoch optimizer, parameter, or absolute gradient validation failed")
            if optimizer_acceptance:
                norms = item.get("recorded_preclip_gradient_norms", [])
                clip = effective["configuration"]["ppo"]["max_grad_norm"]
                if (len(norms) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in norms)
                        or (norms[0] >= clip) != (norms[1] >= clip)
                        or not math.isclose(norms[0], norms[1], rel_tol=1e-4, abs_tol=2e-5)):
                    raise ValueError("Optimizer acceptance requires matching clipping branches and close preclip norms")
                for key in ("parameters", "mu", "nu"):
                    record = item[key]
                    maximum = record.get("max_abs")
                    if (record.get("finite") is not True or record.get("atol") != 2e-5 or record.get("rtol") != 0
                            or type(maximum) not in (int, float) or not math.isfinite(maximum) or not 0 <= maximum <= 2e-5):
                        raise ValueError("Optimizer parameter/moment absolute-error or finite check failed")
                if item["optimizer_counts"].get("finite") is not True:
                    raise ValueError("Optimizer counts must be finite and exact")
        if optimizer_acceptance:
            for key in ("exact_state", "exact_rollout", "raw_loss_entropy"):
                if state[key].get("finite") is not True:
                    raise ValueError("Optimizer acceptance requires finite exact states/rollouts and raw losses")
    policy = report.get("policy_distance_validation", {})
    if ((not optimizer_acceptance and policy.get("passed") is not True) or policy.get("finite") is not True
            or policy.get("observation_count", 0) < 4096 or policy.get("rollout_time_steps_covered") != 400
            or policy.get("full_update_epochs") != 15 or policy.get("inference_batch") != 400):
        raise ValueError("Full15-epoch actual-rollout policy-distance evidence is incomplete")
    for key, maximum in (("mean_kl", math.inf if optimizer_acceptance else 1e-4),
                         ("p99_kl", math.inf if optimizer_acceptance else 1e-3), ("greedy_disagreement", .01)):
        value = policy.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not -1e-12 <= value <= maximum:
            raise ValueError("Actual-rollout policy distance exceeds the declared bounds")
    historical = validate_historical_baseline(report["baseline_continuation_evidence"], old_metadata=old_metadata, root=root)
    return dict(path=str(path), sha256=sha256(path), diagnostic_source_sha256=report["diagnostic_source_sha256"],
                helper_sha256=helpers, mathematical_update_validation=validation,
                policy_distance_validation=policy, baseline_historical_continuation=historical,
                original_strict_comparison_passed=timing_evidence["original_strict_comparison_passed"],
                original_math_overall_passed=report["overall_passed"], original_gates=report["gates"],
                optimizer_update_audit_passed=optimizer_acceptance,
                interpretation="The original strict replay result is unchanged. This independent acceptance permits "
                               "a different float32 learning trajectory while retaining the stated PPO objective and settings.")


def prepare_migration(checkpoint, destination, new_protocol, benchmark, *, math_evidence=None,
                      optimizer_evidence=None, root=ROOT):
    if math_evidence is not None and optimizer_evidence is not None:
        raise ValueError("Mathematical and optimizer evidence modes are mutually exclusive")
    acceptance_evidence = math_evidence if math_evidence is not None else optimizer_evidence
    root = Path(root).resolve()
    destination = project_path(destination, root)
    destination.relative_to(root / "outputs")
    if destination == root / "outputs" or destination.exists():
        raise ValueError("Use a new dedicated migration output directory")
    source, old_metadata_path, snapshot_path, metadata = checked_checkpoint(checkpoint, root=root)
    old_effective = metadata["config"]
    new_effective = {key: deepcopy(new_protocol[key]) for key in ("configuration", "source_sha256")}
    execution_change = validate_configuration_change(old_effective["configuration"], new_effective["configuration"])
    if acceptance_evidence is not None and (execution_change["mode"] != "microbatch"
                                     or execution_change["before"] != 400 or execution_change["after"] != 2000):
        raise ValueError("Mathematical execution acceptance only permits microbatch400 to2000 with unroll1")
    changes = validate_source_change(old_effective["source_sha256"], new_effective["source_sha256"],
                                     root=root, mode="math_microbatch" if acceptance_evidence is not None else execution_change["mode"])
    evidence = validate_benchmark(benchmark, old_checkpoint=source, old_metadata=metadata,
                                  new_protocol=new_protocol, changes=changes, root=root,
                                  allow_nonidentical_update=acceptance_evidence is not None)
    mathematical_acceptance = (validate_math_evidence(acceptance_evidence, old_metadata=metadata,
                              timing_evidence=evidence, changes=changes, root=root,
                              optimizer_acceptance=optimizer_evidence is not None) if acceptance_evidence is not None else None)
    candidate_files = validate_candidate_snapshot(snapshot_path, metadata, root=root)
    # Read each immutable source once, and validate again before creating files.
    payload, snapshot_bytes, old_metadata_bytes = source.read_bytes(), snapshot_path.read_bytes(), old_metadata_path.read_bytes()
    if (hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]
            or hashlib.sha256(snapshot_bytes).hexdigest() != metadata["candidate_snapshot_sha256"]
            or json.loads(old_metadata_bytes) != metadata):
        raise ValueError("Source checkpoint changed during migration validation")
    target = destination / source.name
    report = dict(format=FORMAT, status="prepared", created_at=datetime.now(timezone.utc).isoformat(),
                  original_checkpoint=str(source), original_payload_sha256=metadata["payload_sha256"],
                  original_metadata_path=str(old_metadata_path), original_metadata_sha256=sha256(old_metadata_path),
                  original_snapshot_path=str(snapshot_path), original_snapshot_sha256=metadata["candidate_snapshot_sha256"],
                  original_effective_configuration=old_effective, new_effective_configuration=new_effective,
                  original_update=metadata["update_count"], original_environment_steps=metadata["environment_steps"],
                  execution_change=execution_change,
                  source_changes=changes, benchmark=evidence, candidate_file_sha256=candidate_files,
                  acceptance_mode=("optimizer_update_and_execution_audit" if optimizer_evidence is not None else
                                   "mathematical_and_policy_distance" if math_evidence is not None else "strict_replay"),
                  mathematical_acceptance=mathematical_acceptance,
                  payload_byte_identical=True, candidate_snapshot_byte_identical=True,
                  target_checkpoint=str(target), target_payload_sha256=metadata["payload_sha256"],
                  migration_script_sha256=sha256(__file__),
                  interpretation="State-preserving execution migration. Floating-point reduction order changes; "
                                 "neither bitwise update equivalence nor identical long-run trajectories are claimed.")
    decision_bytes = None
    if optimizer_evidence is not None:
        decision = dict(format="overcooked-fcp-optimizer-execution-decision-v1", adopted=True,
            acceptance_mode=report["acceptance_mode"], migration_path=str(destination / "migration.json"),
            migration_core_sha256=fingerprint(report),
            migration_hash_scope="Canonical JSON of migration.json with the decision field omitted; avoids a cyclic file hash.",
            original_strict_comparison_passed=evidence["original_strict_comparison_passed"],
            original_math_overall_passed=mathematical_acceptance["original_math_overall_passed"],
            original_math_threshold_results=read(mathematical_acceptance["path"]),
            original_strict_selected_case=evidence["selected_case"],
            reason="Adopt microbatch2000 for the measured throughput gain while preserving the PPO objective, "
                   "full80000-sample minibatch,15epochs and Adam update count. Applied clipped-gradient differences "
                   "and optimizer updates pass the independent execution audit. Original failed replay and policy-distance "
                   "gates remain failed; clipping may correctly be active in both executions.",
            criteria=dict(applied_gradient_max_abs=2e-5, adam_delta_relative_l2_max=1e-3,
                          parameter_moment_max_abs=2e-5, preclip_norm_relative_tolerance=1e-4,
                          preclip_norm_absolute_tolerance=2e-5, matching_clip_branches=True,
                          greedy_disagreement_max=.01, policy_kl="Recorded without declaring the former KL gates passed"),
            measured_speedup=evidence["speedup_vs_baseline"],
            limitation="Different float32 update and sampling trajectories are accepted. Long-run return equivalence and convergence are not established.")
        decision_bytes = (json.dumps(decision, indent=2, allow_nan=False) + "\n").encode()
        report["decision"] = dict(path=str(destination / "decision.json"),
                                  sha256=hashlib.sha256(decision_bytes).hexdigest(),
                                  migration_core_sha256=decision["migration_core_sha256"])
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    migrated_metadata = deepcopy(metadata)
    migrated_metadata.update(config=new_effective, config_sha256=fingerprint(new_effective),
                             execution_migration=dict(path=str(destination / "migration.json"),
                                 sha256=hashlib.sha256(report_bytes).hexdigest(),
                                 original_metadata_sha256=report["original_metadata_sha256"]))
    destination.mkdir(parents=True, exist_ok=False)
    target.write_bytes(payload)
    Path(str(target) + ".candidates.json").write_bytes(snapshot_bytes)
    (destination / "original_checkpoint_metadata.json").write_bytes(old_metadata_bytes)
    (destination / "migration.json").write_bytes(report_bytes)
    if decision_bytes is not None:
        (destination / "decision.json").write_bytes(decision_bytes)
    (destination / "protocol.json").write_text(json.dumps(new_protocol, indent=2, allow_nan=False) + "\n")
    # Publish metadata last: an interrupted preparation cannot be resumed as valid.
    Path(str(target) + ".json").write_text(json.dumps(migrated_metadata, indent=2, allow_nan=False) + "\n")
    if sha256(target) != metadata["payload_sha256"] or sha256(Path(str(target) + ".candidates.json")) != metadata["candidate_snapshot_sha256"]:
        raise ValueError("Copied checkpoint validation failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    evidence_group = parser.add_mutually_exclusive_group()
    evidence_group.add_argument("--math-evidence", type=Path,
                        help="Independent fixed-scope mathematical/policy-distance evidence; never alters strict benchmark results")
    evidence_group.add_argument("--optimizer-evidence", type=Path,
                               help="Independent clipped-gradient/optimizer execution audit; failed former gates remain unchanged")
    args = parser.parse_args()
    report = prepare_migration(args.checkpoint, args.destination, build_protocol(args.config), args.benchmark,
                               math_evidence=args.math_evidence, optimizer_evidence=args.optimizer_evidence)
    print(json.dumps(dict(status="execution_migration_prepared", checkpoint=report["target_checkpoint"],
                          environment_steps=report["original_environment_steps"],
                          payload_byte_identical=True, execution_change=report["execution_change"])))


if __name__ == "__main__":
    main()
