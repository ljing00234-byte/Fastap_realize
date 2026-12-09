"""Resume an HSP population with a reviewed, evidenced execution revision.

This CPU-only entry point preserves the original population/source snapshots.
It does not authorize an algorithm change or activate an unmeasured prototype.
All GPU jobs still use the original queue's admission, monitoring and recovery.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_hsp_population as queue

ENTRY = "scripts/run_hsp_population_revision.py"
EXECUTION_FILES = frozenset({"hsp_gpu/runner.py", "hsp_gpu/training.py", "hsp_gpu/fast_training.py"})
ALLOWED_CHANGES = EXECUTION_FILES | {ENTRY}
REQUIRED_CHECKS = frozenset({
    "training_state_bitwise_equal", "training_metrics_bitwise_equal",
    "training_configuration_unchanged", "checkpoint_compatible",
    "gpu_budget_respected", "speedup_measured",
})


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_path(name, root):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name:
        raise ValueError(f"Invalid source-relative path: {name}")
    resolved = (root / path).resolve()
    if root not in resolved.parents:
        raise ValueError(f"Source path leaves the project: {name}")
    return resolved


def source_map(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("A nonempty complete source map is required")
    if any(not isinstance(name, str) or not isinstance(sha, str) or
           re.fullmatch(r"[0-9a-f]{64}", sha) is None for name, sha in value.items()):
        raise ValueError("Source maps require relative names and SHA256 values")
    return value


def validate_revision(record, pool_dir, *, root):
    """Validate the declared transition and its immutable benchmark evidence."""
    if (not isinstance(record, dict) or not isinstance(record.get("id"), str) or
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", record["id"]) is None):
        raise ValueError("A bounded revision id is required")
    if not isinstance(record.get("reason"), str) or not record["reason"].strip():
        raise ValueError("State the reviewed execution change")
    snapshot_path = pool_dir / "source_snapshot.json"
    frozen_path = pool_dir / "frozen_config.json"
    if file_sha(snapshot_path) != record.get("original_source_snapshot_sha256"):
        raise ValueError("Original source snapshot checksum mismatch")
    if file_sha(frozen_path) != record.get("original_frozen_config_sha256"):
        raise ValueError("Original frozen configuration checksum mismatch")
    old = source_map(record.get("old_files"))
    new = source_map(record.get("new_files"))
    if old != queue.read_json(snapshot_path).get("files"):
        raise ValueError("Revision does not start from the complete original source map")
    if not set(old).issubset(new):
        raise ValueError("An execution revision cannot remove original source files")
    changed = {name for name, sha in new.items() if old.get(name) != sha}
    if not changed.issubset(ALLOWED_CHANGES):
        raise ValueError(f"Unreviewed source changes: {sorted(changed - ALLOWED_CHANGES)}")
    if ENTRY not in new or not changed.intersection(EXECUTION_FILES):
        raise ValueError("Bind the revision entry point and a measured execution change")
    for name, expected in new.items():
        if file_sha(source_path(name, root)) != expected:
            raise ValueError(f"Current source differs from reviewed revision: {name}")
    actual_modules = {str(path.relative_to(root)) for path in (root / "hsp_gpu").glob("*.py")}
    recorded_modules = {name for name in new if Path(name).parent == Path("hsp_gpu")}
    if actual_modules != recorded_modules:
        raise ValueError("Revision source map omits or invents an HSP module")
    evidence = record.get("evidence", {})
    if not isinstance(evidence, dict) or not isinstance(evidence.get("path"), str) or not evidence["path"]:
        raise ValueError("Name the immutable execution evidence file")
    evidence_path = Path(evidence.get("path", ""))
    if not evidence_path.is_absolute():
        evidence_path = root / evidence_path
    evidence_path = evidence_path.resolve()
    if root / "outputs" not in evidence_path.parents:
        raise ValueError("Execution evidence must remain in project outputs/")
    if file_sha(evidence_path) != evidence.get("sha256"):
        raise ValueError("Execution evidence checksum mismatch")
    report = queue.read_json(evidence_path)
    checks = report.get("checks", {}) if isinstance(report, dict) else {}
    if (not isinstance(report, dict) or report.get("accepted") is not True or
            not isinstance(checks, dict) or not REQUIRED_CHECKS.issubset(checks) or
            any(value is not True for value in checks.values())):
        raise ValueError("Execution evidence must accept all required equivalence, budget and speed checks")
    tested_files = source_map(report.get("source_files"))
    for name in changed.intersection(EXECUTION_FILES):
        if tested_files.get(name) != new[name]:
            raise ValueError(f"Evidence did not test this execution source: {name}")
    for name in tested_files.keys() & new.keys():
        if tested_files[name] != new[name]:
            raise ValueError(f"Evidence refers to different reviewed source: {name}")
    return evidence_path


class RevisionQueue(queue.PopulationQueue):
    def __init__(self, pool_dir, config_path, revision_path, retry_failed=False, poll_seconds=5):
        super().__init__(pool_dir, config_path, retry_failed, poll_seconds)
        self.revision_path = queue.local_path(revision_path)
        self.revision = None
        self.revision_info = None

    def freeze(self):
        # A revision cannot initialize a new protocol and call it a continuation.
        for name in ("source_snapshot.json", "frozen_config.json", "ledger.json"):
            if not (self.pool_dir / name).is_file():
                raise ValueError(f"Reviewed continuation requires existing {name}")
        super().freeze()
        self.revision = queue.read_json(self.revision_path)
        self.evidence_path = validate_revision(self.revision, self.pool_dir, root=ROOT)
        self.revision_sha = file_sha(self.revision_path)
        self.revision_info = {"id": self.revision["id"], "path": str(self.revision_path),
                              "sha256": self.revision_sha,
                              "evidence": dict(self.revision["evidence"])}
        revisions = self.ledger.setdefault("source_revisions", [])
        for previous in revisions:
            if previous["id"] == self.revision_info["id"] and previous != self.revision_info:
                raise ValueError("Revision id already refers to another reviewed record")
        if self.revision_info not in revisions:
            revisions.append(self.revision_info)
        self.sources = {"files": dict(self.revision["new_files"]), "revision": self.revision["id"]}

    def verify_sources(self):
        if self.revision is None or file_sha(self.revision_path) != self.revision_sha:
            raise RuntimeError("Reviewed revision record changed or was not loaded")
        validate_revision(self.revision, self.pool_dir, root=ROOT)
        super().verify_sources()

    def launch(self, run_dir, action, extras):
        self.verify_sources()
        entry = self.entry(self.active_seed)
        history = {"stage": action, "run_dir": str(run_dir), "revision_id": self.revision["id"],
                   "revision_sha256": self.revision_sha, "scheduled_at": queue.now()}
        if "--resume" in extras:
            history["resume_checkpoint"] = extras[extras.index("--resume") + 1]
        entry.setdefault("execution_history", []).append(history)
        # The inherited heartbeat persists this entry together with actual PIDs.
        return super().launch(run_dir, action, extras)

    def write_manifest(self):
        super().write_manifest()
        path = self.pool_dir / "manifest.json"
        manifest = queue.read_json(path)
        manifest["source_revisions"] = self.ledger.get("source_revisions", [])
        queue.write_json(path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_dir", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    candidate = RevisionQueue(args.pool_dir, args.config, args.revision, args.retry_failed)
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/hsp-env.sh before starting a reviewed continuation")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Queue received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    candidate.run()


if __name__ == "__main__":
    main()
