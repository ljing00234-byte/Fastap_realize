"""CPU-only validation of an evidenced ego execution revision.

This entry point does not launch training or rewrite existing protocols. A future
worker must revalidate immediately before GPU initialization, load the parent
checkpoint with ``parent_configuration``, and save with ``current_configuration``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu import HSP_SOURCE_COMMIT
from hsp_gpu.checkpoints import fingerprint

FORMAT = "hsp-gpu-ego-execution-revision-v1"
ENTRY = "scripts/run_hsp_ego_revision.py"
ALLOWED_CHANGES = frozenset({
    "hsp_gpu/ego_training.py", "hsp_gpu/ego_agents.py", "hsp_gpu/ego_runner.py",
    "scripts/run_hsp_ego.py",
})
REQUIRED_CHECKS = frozenset({
    "training_state_equivalent", "training_metrics_equivalent",
    "training_configuration_unchanged", "frozen_partner_pool_unchanged",
    "checkpoint_compatible", "gpu_budget_respected", "speedup_measured",
})


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def local_path(path, root):
    path = Path(path)
    if ".." in path.parts:
        raise ValueError("Paths must not contain parent traversal")
    path = (path if path.is_absolute() else root / path).resolve()
    if root not in path.parents:
        raise ValueError("Path leaves the project")
    return path


def source_map(value, root):
    if not isinstance(value, dict) or not value:
        raise ValueError("A nonempty complete source map is required")
    result = {}
    for name, sha in value.items():
        if not isinstance(name, str) or not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("Source maps require paths and SHA256 values")
        path = str(local_path(name, root))
        if path in result:
            raise ValueError("Duplicate normalized source path")
        result[path] = sha
    return result


def effective_configuration(protocol):
    value = {key: protocol[key] for key in
             ("configuration", "partner_seeds", "input_sha256", "source_sha256")}
    if "execution_revision" in protocol:
        value["execution_revision"] = protocol["execution_revision"]
    return value


def validate_revision(revision_path, *, parent_protocol_path, checkpoint_path,
                      current_protocol, root=ROOT):
    """Verify disk hashes and return separate parent/current resume provenance.

    ``current_protocol`` must be freshly built by ``run_hsp_ego.build_protocol``;
    all declared current sources and inputs are also independently hashed here.
    Numerical equivalence is allowed: evidence must state the actual tolerance
    and measurements, rather than calling numerical agreement bitwise equality.
    """
    root = Path(root).resolve()
    revision_path = local_path(revision_path, root)
    parent_protocol_path = local_path(parent_protocol_path, root)
    checkpoint_path = local_path(checkpoint_path, root)
    record, previous = read_json(revision_path), read_json(parent_protocol_path)
    if (record.get("format") != FORMAT or not isinstance(record.get("id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", record["id"])):
        raise ValueError("Unsupported execution revision or revision id")
    if not isinstance(record.get("reason"), str) or not record["reason"].strip():
        raise ValueError("State the execution change")
    if file_sha(parent_protocol_path) != record.get("original_protocol_sha256"):
        raise ValueError("Original protocol checksum mismatch")
    # Only execution provenance may differ; the scientific protocol stays exact.
    ignored = {"source_sha256", "execution_revision"}
    if ({k: v for k, v in previous.items() if k not in ignored}
            != {k: v for k, v in current_protocol.items() if k not in ignored}):
        raise ValueError("Scientific configuration or frozen partner pool changed")

    old = source_map(record.get("old_source_sha256"), root)
    new = source_map(record.get("new_source_sha256"), root)
    if old != source_map(previous["source_sha256"], root):
        raise ValueError("Revision must include the complete original source map")
    if new != source_map(current_protocol["source_sha256"], root) or set(old) != set(new):
        raise ValueError("Revision must include the complete current source map without additions or removals")
    changed = {str(Path(name).relative_to(root)) for name in new if new[name] != old[name]}
    if not changed or not changed.issubset(ALLOWED_CHANGES):
        raise ValueError(f"Unreviewed or absent execution source changes: {sorted(changed)}")
    modules = {str(path.resolve()) for path in (root / "hsp_gpu").glob("*.py")}
    recorded_modules = {name for name in new if Path(name).parent == root / "hsp_gpu"}
    if modules != recorded_modules:
        raise ValueError("Source map omits or invents an HSP module")
    for name, expected in new.items():
        if file_sha(name) != expected:
            raise ValueError(f"Current source differs from revision: {name}")
    for name, expected in source_map(current_protocol["input_sha256"], root).items():
        if file_sha(name) != expected:
            raise ValueError(f"Current input differs from frozen protocol: {name}")
    # This independent entry point is intentionally outside the frozen source map.
    execution = source_map(record.get("execution_source_sha256"), root)
    if set(execution) != {str(root / ENTRY)} or file_sha(root / ENTRY) != execution[str(root / ENTRY)]:
        raise ValueError("Bind the actual revision entry point without unknown execution modules")

    metadata_path = Path(str(checkpoint_path) + ".json")
    parent_binding = record.get("parent_checkpoint", {})
    if (local_path(parent_binding.get("path", ""), root) != checkpoint_path
            or file_sha(checkpoint_path) != parent_binding.get("payload_sha256")
            or file_sha(metadata_path) != parent_binding.get("metadata_sha256")):
        raise ValueError("Parent checkpoint binding mismatch")
    metadata = read_json(metadata_path)
    parent_effective = effective_configuration(previous)
    if (metadata.get("format") != "hsp-gpu-ego-rnn-v1"
            or metadata.get("upstream_commit") != HSP_SOURCE_COMMIT
            or metadata.get("configuration") != parent_effective
            or metadata.get("configuration_sha256") != fingerprint(parent_effective)
            or metadata.get("payload_sha256") != parent_binding["payload_sha256"]):
        raise ValueError("Parent checkpoint does not match the original protocol")
    update, steps = metadata.get("update_count"), metadata.get("environment_steps")
    configuration = previous["configuration"]
    ppo = configuration["ppo"]
    if (type(update) is not int or update < 0 or type(steps) is not int
            or steps != update * ppo["num_envs"] * ppo["rollout_length"]
            or steps > configuration["total_environment_steps"]):
        raise ValueError("Invalid parent checkpoint counters")

    binding = record.get("evidence", {})
    evidence_path = local_path(binding.get("path", ""), root)
    if root / "outputs" not in evidence_path.parents:
        raise ValueError("Evidence must remain in project outputs")
    if file_sha(evidence_path) != binding.get("sha256"):
        raise ValueError("Execution evidence checksum mismatch")
    evidence = read_json(evidence_path)
    checks = evidence.get("checks", {})
    if (evidence.get("accepted") is not True or not isinstance(checks, dict)
            or not REQUIRED_CHECKS.issubset(checks) or any(value is not True for value in checks.values())):
        raise ValueError("Evidence must accept every required equivalence, budget and speed check")
    tested = source_map(evidence.get("source_files"), root)
    for name in changed:
        path = str(root / name)
        if tested.get(path) != new[path]:
            raise ValueError(f"Evidence did not test this execution source: {name}")
    for name, sha in tested.items():
        if file_sha(name) != sha or (name in new and new[name] != sha):
            raise ValueError(f"Evidence source no longer matches: {name}")

    info = dict(id=record["id"], path=str(revision_path), sha256=file_sha(revision_path),
                original_protocol_path=str(parent_protocol_path),
                original_protocol_sha256=record["original_protocol_sha256"],
                parent_checkpoint=dict(parent_binding), evidence=dict(binding))
    current_effective = effective_configuration(current_protocol)
    current_effective["execution_revision"] = info
    return dict(status="validated_cpu_only", execution_revision=info,
                parent_configuration=parent_effective, current_configuration=current_effective,
                changed_files=sorted(changed), initial_update_count=update,
                initial_environment_steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--parent-protocol", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    from scripts.run_hsp_ego import build_protocol
    result = validate_revision(args.revision, parent_protocol_path=args.parent_protocol,
                               checkpoint_path=args.resume, current_protocol=build_protocol(args.config))
    print(json.dumps({key: value for key, value in result.items()
                      if key not in {"parent_configuration", "current_configuration"}}, indent=2))


if __name__ == "__main__":
    main()
