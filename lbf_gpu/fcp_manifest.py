"""Host-only frozen LBF FCP pool identity and checkpoint lineage validation."""
import json
from pathlib import Path

from hsp_gpu.population_manifest import sha256, project_path, select_checkpoints, upstream_candidate_save

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "lbf-fcp-frozen-pool-v1"


def validate_pool(path, *, root=ROOT):
    path = project_path(path, root)
    pool = json.loads(path.read_text())
    entries = pool.get("teammates", [])
    expected = {(member, tag) for member in range(1, 13) for tag in ("init", "mid", "final")}
    if (pool.get("format") != FORMAT or pool.get("method") != "fcp" or pool.get("purpose") != "training_pool"
            or pool.get("count") != 36 or len(entries) != 36
            or {(e["member_id"], e["checkpoint_tag"]) for e in entries} != expected
            or len({e["seed"] for e in entries}) != 36):
        raise ValueError("Expected a complete12-member LBF FCP init/mid/final training pool")
    files = {str(path): sha256(path)}
    for source, digest in pool["source_sha256"].items():
        source = project_path(source, root)
        if sha256(source) != digest:
            raise ValueError("Frozen LBF pool source changed")
        files[str(source)] = digest
    architecture, partners = None, []
    for entry in entries:
        model, sidecar = project_path(entry["model_path"], root), project_path(entry["metadata_path"], root)
        metadata = json.loads(sidecar.read_text())
        provenance = metadata.get("provenance", {})
        if (metadata.get("format") != "lbf-hsp-s1-v1-agent"
                or sha256(model) != entry["payload_sha256"] or sha256(sidecar) != entry["metadata_sha256"]
                or metadata.get("payload_sha256") != entry["payload_sha256"]
                or provenance.get("method") != "fcp"
                or any(provenance.get(k) != entry[k] for k in ("member_id", "member_seed"))
                or provenance.get("environment") != pool["environment"]
                or provenance.get("purpose") != "training_pool"
                or entry["checkpoint_tag"] == "final" and provenance.get("environment_steps") != 10_000_000):
            raise ValueError("LBF FCP checkpoint payload or lineage mismatch")
        signature = {key: metadata[key] for key in ("agent_config", "observation_dim", "critic_dim", "action_dim")}
        if architecture is not None and architecture != signature:
            raise ValueError("LBF FCP partner architectures differ")
        architecture = signature
        files[str(model)], files[str(sidecar)] = entry["payload_sha256"], entry["metadata_sha256"]
        partners.append({**entry, "path": str(model), "metadata_path": str(sidecar)})
    return dict(pool=pool, partners=partners, partner_architecture=architecture,
                architecture=architecture, input_sha256=files, partner_seeds=[e["seed"] for e in entries])


def publish_pool(path, candidates, histories, protocol, sources, *, root=ROOT):
    path = project_path(path, root)
    entries, selections = [], {}
    for member in range(1, 13):
        chosen, rule = select_checkpoints(candidates[str(member)], histories[str(member)])
        selections[str(member)] = dict(rule=rule, checkpoints=chosen)
        for tag, row in chosen.items():
            model = project_path(row["model_path"], root)
            sidecar = Path(str(model) + ".json")
            metadata = json.loads(sidecar.read_text())
            entries.append(dict(seed=len(entries) + 1, id=f"fcp:{member}:{tag}", member_id=member,
                member_seed=protocol["configuration"]["member_seeds"][member - 1], method="fcp", checkpoint_tag=tag,
                model_path=str(model), metadata_path=str(sidecar), payload_sha256=metadata["payload_sha256"],
                metadata_sha256=sha256(sidecar)))
    pool = dict(format=FORMAT, method="fcp", purpose="training_pool", count=36, teammates=entries,
        environment=protocol["configuration"]["environment"], selection=selections,
        source_sha256={str(project_path(p, root)): sha256(p) for p in sources},
        scope="LBF adaptation;12 self-play policies with3 checkpoints each, not36 independent policies.",
        convergence_verified=False)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(pool, indent=2, allow_nan=False) + "\n")
    validate_pool(temporary, root=root)
    temporary.replace(path)
    return pool
