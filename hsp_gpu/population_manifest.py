"""Host-only population selection and immutable frozen-pool provenance.

The compatibility ``seed`` is a unique evaluation ID, not an independent
training replicate. Real member seeds and checkpoint lineage remain explicit.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "hsp-gpu-frozen-pool-v1"
TAGS = ("init", "mid", "final")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_path(path, root=ROOT):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    path.relative_to(root.resolve())
    return path


def upstream_candidate_save(method, *, global_update_index, member_update_index,
                            total_updates, member_target_updates, population_size=12):
    """Pinned zero-based save cadence, including the dense early-save branches."""
    if method == "mep":
        index = global_update_index
        if index < 50:
            return True
        if index < 500:
            return index % 2 == 0
        return index % (50*population_size) == 0 or index == total_updates-1
    if method == "fcp":
        index = member_update_index
        if index < 50:
            return True
        if index < 100:
            return index % 2 == 0
        return index % 25 == 0 or index == member_target_updates-1
    raise ValueError("Unknown population method")


def select_checkpoints(candidates, history=None):
    """Select the earliest, half-final-return and final saved candidates.

The official extraction script interpolates training-return observations at
100-step spacing before locating half the final return and the nearest saved
checkpoint. Here the clock is explicitly per-member joint environment steps.
Scored candidates are post-update exports paired with preceding rollout
scores. Untrained MEP init exports retain a null score and do not enter the
midpoint search. No test evaluation is used.
"""
    all_rows = sorted(candidates, key=lambda row: row["environment_steps"])
    if not all_rows or len({row["environment_steps"] for row in all_rows}) != len(all_rows):
        raise ValueError("Checkpoint candidates must have unique steps")
    for row in all_rows:
        # The first global MEP save includes not-yet-updated members. No
        # training return exists for their 0-step initial parameters.
        if row["environment_steps"] == 0 and row["task_return"] is None:
            continue
        if row["environment_steps"] <= 0 or not math.isfinite(row["task_return"]):
            raise ValueError("Invalid checkpoint steps or return")
    rows = [row for row in all_rows if row["environment_steps"] > 0]
    if not rows:
        raise ValueError("Checkpoint selection requires completed training observations")
    scores = rows if history is None else sorted(history, key=lambda row:row["environment_steps"])
    if (not scores or len({row["environment_steps"] for row in scores}) != len(scores)
            or any(row["environment_steps"]<=0 or not math.isfinite(row["task_return"]) for row in scores)):
        raise ValueError("Return history requires finite unique positive-step observations")
    target = scores[-1]["task_return"] / 2
    best_step, best_distance = scores[0]["environment_steps"], abs(scores[0]["task_return"] - target)
    for left, right in zip(scores, scores[1:]):
        lo, hi = left["environment_steps"], right["environment_steps"]
        for step in range(lo + 1, hi, 100):
            score = left["task_return"] + (right["task_return"] - left["task_return"]) * (step-lo) / (hi-lo)
            if abs(score-target) < best_distance:
                best_step, best_distance = step, abs(score-target)
    middle = min(rows, key=lambda row: (abs(row["environment_steps"]-best_step), row["environment_steps"]))
    return dict(init=all_rows[0], mid=middle, final=rows[-1]), dict(
        target_return=target, interpolated_step=best_step,
        rule="half_final_training_return_interpolated_then_nearest_saved_checkpoint",
        checkpoint_scores="preceding_training_rollout_not_frozen_evaluation")


def entry_for_export(path, *, method, member_id, member_seed, checkpoint_tag, identifier, root=ROOT):
    path = project_path(path, root)
    metadata_path = Path(str(path) + ".json")
    metadata = json.loads(metadata_path.read_text())
    if sha256(path) != metadata["payload_sha256"]:
        raise ValueError("Export checksum differs from metadata")
    return dict(seed=identifier, id=f"{method}:{member_id}:{checkpoint_tag}", method=method,
                member_id=member_id, member_seed=member_seed, checkpoint_tag=checkpoint_tag,
                role=0, model_path=str(path), metadata_path=str(metadata_path),
                payload_sha256=metadata["payload_sha256"], metadata_sha256=sha256(metadata_path))


def write_pool(path, entries, *, method, sources, selection=None, purpose="training_pool", root=ROOT):
    path = project_path(path, root)
    payload = dict(format=FORMAT, method=method, purpose=purpose, count=len(entries), teammates=entries,
                   includes_mep=any(e["method"] == "mep" for e in entries),
                   upstream_commit="79be728dafaa6217cc15d285525bb4dc149bdeda",
                   seed_semantics="seed is an evaluation identifier; member_seed is training provenance",
                   source_sha256={str(project_path(p, root)): sha256(project_path(p, root)) for p in sources},
                   selection=selection or {}, full_transition_parity_verified=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    try:
        validate_pool(temporary, root=root)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(path)
    return payload


def validate_pool(path, *, root=ROOT):
    path = project_path(path, root)
    pool = json.loads(path.read_text())
    if pool.get("format") != FORMAT or pool.get("count", 0) != len(pool.get("teammates", [])) or not pool["count"]:
        raise ValueError("Invalid frozen population manifest")
    if len({entry["seed"] for entry in pool["teammates"]}) != pool["count"]:
        raise ValueError("Evaluation identifiers must be unique")
    if len({entry["id"] for entry in pool["teammates"]}) != pool["count"]:
        raise ValueError("Member/checkpoint identifiers must be unique")
    files, partners, architecture = {str(path): sha256(path)}, [], None
    for name, digest in pool.get("source_sha256", {}).items():
        source = project_path(name, root)
        if sha256(source) != digest:
            raise ValueError(f"Population source changed: {source}")
        files[str(source)] = digest
    for entry in pool["teammates"]:
        model = project_path(entry["model_path"], root)
        metadata_path = project_path(entry["metadata_path"], root)
        metadata = json.loads(metadata_path.read_text())
        if (metadata.get("format") != "hsp-gpu-s1-v1-agent" or entry.get("role") != 0 or metadata.get("role") != 0
                or sha256(model) != entry["payload_sha256"]
                or metadata["payload_sha256"] != entry["payload_sha256"]
                or sha256(metadata_path) != entry["metadata_sha256"]):
            raise ValueError(f"Frozen export identity/checksum mismatch: {entry['id']}")
        if entry["method"] in ("mep", "fcp"):
            lineage = metadata.get("provenance", {})
            if any(lineage.get(key) != entry[key] for key in ("method", "member_id", "member_seed")):
                raise ValueError(f"Population member lineage mismatch: {entry['id']}")
            use = pool.get("purpose", "training_pool")
            origin = lineage.get("purpose", "training_pool")
            if use not in (origin, "response_reference"):
                raise ValueError(f"Population purpose would leak held-out training lineage: {entry['id']}")
        signature = {key: metadata[key] for key in ("agent_config", "observation_shape", "action_dim")}
        if architecture is not None and signature != architecture:
            raise ValueError("Frozen policies must expose the same observation/actor architecture")
        architecture = signature
        files[str(model)], files[str(metadata_path)] = entry["payload_sha256"], entry["metadata_sha256"]
        partners.append(dict(seed=entry["seed"], path=str(model), metadata_path=str(metadata_path),
                             payload_sha256=entry["payload_sha256"], metadata_sha256=entry["metadata_sha256"],
                             id=entry["id"], method=entry["method"], member_id=entry["member_id"],
                             member_seed=entry["member_seed"], checkpoint_tag=entry["checkpoint_tag"]))
    return dict(pool=pool, partners=partners, architecture=architecture, input_sha256=files,
                partner_architecture=architecture, partner_seeds=[p["seed"] for p in partners])


validate_frozen_pool = validate_pool


def compose_hsp_pool(biased_path, mep_path, output_path, *, root=ROOT):
    biased_path, mep_path = project_path(biased_path, root), project_path(mep_path, root)
    biased = json.loads(biased_path.read_text())
    mep = validate_pool(mep_path, root=root)["pool"]
    if biased.get("format") != "hsp-gpu-selected-biased-pool-v1" or biased.get("count") != 18:
        raise ValueError("HSP composition requires the existing 18 selected biased policies")
    selected = [dict(e) for e in mep["teammates"] if e["method"] == "mep" and e["member_id"] in range(1, 7)]
    if {(e["member_id"], e["checkpoint_tag"]) for e in selected} != {(i, tag) for i in range(1, 7) for tag in TAGS}:
        raise ValueError("MEP members 1..6 must each supply init/mid/final")
    entries = []
    for original in biased["teammates"]:
        entry = dict(original)
        entry.update(id=f"hsp:{original['seed']}:selected", method="hsp", member_id=original["seed"],
                     member_seed=original["seed"], checkpoint_tag="selected", seed=len(entries)+1)
        entries.append(entry)
    for entry in selected:
        entry["seed"] = len(entries)+1
        entries.append(entry)
    return write_pool(output_path, entries, method="hsp", sources=[biased_path, mep_path], root=root,
                      selection={"biased_count":18, "mep_member_ids":list(range(1,7)), "mep_tags":list(TAGS)})
