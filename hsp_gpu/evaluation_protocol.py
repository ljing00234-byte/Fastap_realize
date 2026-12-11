"""Host-only evaluation contracts; imports no simulator, policy or GPU framework.

Training-pool validation is intentionally allowed to reuse training partners,
but cannot be presented as held-out generalization. Generalization validation
and final test pools must have distinct training lineages, not merely different
checkpoint bytes or evaluation seeds.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import mean


FORMAT = "overcooked-heldout-evaluation-v1"
TASK_REWARD_DEFINITION = "native_shared_delivery_reward_counted_once"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def partner_identity(entry):
    """An ancestor policy, rather than one of its init/mid/final checkpoints."""
    if entry.get("kind") == "official_script":
        values = ("official_script", entry.get("reference_commit"), entry.get("script_name"))
    else:
        values = ("learned", entry.get("source_run_id"), entry.get("source_member_id"))
    if any(value is None or str(value).strip() == "" for value in values):
        raise ValueError("Partner requires an explicit source run/member or script identity")
    return tuple(str(value) for value in values)


def validate_split_lineage(training, validation, test):
    """Reject shared ancestry and duplicate payloads across held-out splits."""
    pools = {"training": list(training), "validation": list(validation), "test": list(test)}
    if not pools["training"] or not pools["test"]:
        raise ValueError("Training and held-out test partner manifests must be nonempty")
    seen_lineage, seen_payload, seen_ids = {}, {}, {}
    for split, entries in pools.items():
        for entry in entries:
            identity = partner_identity(entry)
            name = entry.get("partner_id")
            if not name:
                raise ValueError("Each partner requires a stable partner_id")
            if name in seen_ids and seen_ids[name] != split:
                raise ValueError(f"Partner ID leaks across splits: {name}")
            seen_ids[name] = split
            previous = seen_lineage.setdefault(identity, split)
            if previous != split:
                raise ValueError(f"Partner training lineage leaks across {previous}/{split}: {identity}")
            payload = entry.get("payload_sha256")
            if entry.get("kind") != "official_script" and not payload:
                raise ValueError(f"Learned partner {name} requires payload_sha256")
            if payload:
                previous = seen_payload.setdefault(payload, split)
                if previous != split:
                    raise ValueError(f"Partner payload leaks across {previous}/{split}: {name}")
    return {split: {"checkpoints": len(entries),
                    "source_policies": len({partner_identity(x) for x in entries})}
            for split, entries in pools.items()}


def validate_artifacts(entries, root):
    """Fail closed on missing checkpoints or unverified GPU script adapters."""
    root = Path(root).resolve()
    for entry in entries:
        partner_identity(entry)
        if entry.get("kind") == "official_script":
            if not entry.get("gpu_adapter_verified") or not entry.get("adapter_parity_report"):
                raise ValueError(f"Official script GPU adapter is not verified: {entry.get('script_name')}")
            report = (root / entry["adapter_parity_report"]).resolve()
            report.relative_to(root)
            result = json.loads(report.read_text())
            if (result.get("reference_commit") != entry["reference_commit"] or
                    result.get("script_name") != entry["script_name"] or
                    result.get("action_parity_verified") is not True):
                raise ValueError("Script adapter parity evidence is missing or mismatched")
            source_hashes = result.get("adapter_source_sha256", {})
            if "hsp_gpu/official_scripts.py" not in source_hashes:
                raise ValueError("Script parity evidence must fingerprint the executed GPU adapter")
            for name, expected in source_hashes.items():
                source = (root / name).resolve()
                source.relative_to(root)
                if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Script source changed after action parity: {name}")
            continue
        path = (root / entry["model_path"]).resolve()
        path.relative_to(root)
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["payload_sha256"]:
            raise ValueError(f"Partner checkpoint checksum mismatch: {entry['partner_id']}")


def _finite_returns(values, minimum, label):
    if len(values) < minimum:
        raise ValueError(f"{label} needs at least {minimum} episodes per physical seat")
    result = [float(x) for x in values]
    if any(not math.isfinite(x) for x in result):
        raise ValueError(f"{label} contains nonfinite task returns")
    return result


def _response_run_fields(response_run):
    """Keep the completed run budget separate from the selected model's age."""
    if response_run is None:
        return {}
    target = response_run["target_environment_steps"]
    actual = response_run.get("completed_training_environment_steps", response_run.get("environment_steps"))
    selected = response_run.get("selected_environment_steps", actual)
    if any(type(x) is not int or x < 0 for x in (target, actual, selected)) or selected > actual:
        raise ValueError("Response step counts must be nonnegative integers with selected <= completed")
    return dict(target_environment_steps=target, environment_steps=actual,
                completed_training_environment_steps=actual, selected_environment_steps=selected,
                convergence_verified=response_run.get("convergence_verified") is True,
                best_response_optimality_verified=False)


def _evaluation_records(evaluation, identities, key, *, response_run=None):
    """Convert actual per-episode results; never infer outcomes from summaries."""
    if evaluation.get("horizon") != 400 or type(evaluation.get("seed")) is not int:
        raise ValueError("Canonical records require a 400-step evaluation and an explicit evaluation seed")
    partners = evaluation.get("partners", [])
    if not partners:
        raise ValueError("No evaluated partners; normalization records cannot be generated")
    if evaluation.get("shared_reward_counted_once") is not True:
        raise ValueError("Evaluation must confirm the shared native task reward was counted once")
    declared_reward = evaluation.get("task_reward_definition", TASK_REWARD_DEFINITION)
    if declared_reward != TASK_REWARD_DEFINITION:
        raise ValueError("Evaluation task-reward definition differs from the canonical protocol")
    run_fields = _response_run_fields(response_run)
    records, seen_partners = [], set()
    for partner in partners:
        source_key = partner[key]
        if source_key not in identities or source_key in seen_partners:
            raise ValueError(f"Unknown or duplicate evaluated partner: {source_key}")
        seen_partners.add(source_key)
        partner_id, payload = identities[source_key]
        if not partner_id or not payload:
            raise ValueError("Partner identity and payload/source hash must be nonempty")
        placements = partner.get("placements", {})
        seats = set()
        for placement in placements.values():
            seat = placement.get("ego_physical_player")
            if type(seat) is not int or seat not in (0, 1) or seat in seats:
                raise ValueError("Each evaluated partner requires distinct physical ego seats 0 and 1")
            seats.add(seat)
            if placement.get("role0_physical_player") != 1 - seat:
                raise ValueError("Logical partner seat and physical ego seat are inconsistent")
            if placement.get("all_complete_episodes") is not True or placement.get("all_finite") is not True:
                raise ValueError("Evaluation must pass complete-episode and finite checks")
            returns = _finite_returns(placement.get("task_returns", []), 100, str(partner_id))
            if placement.get("episodes") != len(returns) or evaluation.get("episodes_per_placement") != len(returns):
                raise ValueError("Per-seat episode count differs from saved per-episode results")
            record = dict(partner_id=partner_id, partner_payload_sha256=payload,
                          ego_physical_player=seat, horizon=400,
                          task_reward_definition=TASK_REWARD_DEFINITION,
                          evaluation_seed=evaluation["seed"], episode_ids=list(range(len(returns))),
                          task_returns=returns, **run_fields)
            export_sha = evaluation.get("ego_export_sha256", evaluation.get("ego_export", {}).get("payload_sha256"))
            if export_sha:
                record["ego_export_sha256"] = export_sha
            records.append(record)
        if seats != {0, 1}:
            raise ValueError(f"Partner {partner_id} was not evaluated in both physical seats")
    if seen_partners != set(identities):
        raise ValueError("Partner manifest contains unevaluated policies")
    return records


def learned_evaluation_records(evaluation, partners, *, response_run=None):
    """Build canonical records using frozen partner payload hashes as IDs.

    ``partners`` can be protocol['partners'] entries with seed/payload_sha256,
    or a mapping from integer evaluation IDs to payload hashes. Response pools
    can renumber their sole partner; equal payload hashes preserve its identity.
    ``response_run`` must describe total completed training, separately from the
    checkpoint selected by validation.
    """
    if isinstance(partners, dict):
        mapping = {int(seed): payload for seed, payload in partners.items()}
        if len(mapping) != len(partners):
            raise ValueError("Partner evaluation IDs collide after integer conversion")
    else:
        entries = list(partners)
        mapping = {int(entry["seed"]): entry["payload_sha256"] for entry in entries}
        if len(mapping) != len(entries):
            raise ValueError("Partner evaluation IDs must be unique")
    identities = {seed: (f"learned:{payload}", payload) for seed, payload in mapping.items()}
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Duplicate learned checkpoint payloads cannot count as different evaluation partners")
    return _evaluation_records(evaluation, identities, "seed", response_run=response_run)


def script_evaluation_records(evaluation, parity_reports, *, response_run=None):
    """Use the same script identity digest as run_overcooked_script_response."""
    identities = {}
    for name, evidence in parity_reports.items():
        if not isinstance(evidence, dict):
            evidence = json.loads(Path(evidence).read_text())
        if evidence.get("script_name") != name or evidence.get("action_parity_verified") is not True:
            raise ValueError(f"Missing verified action parity for script {name}")
        identity = digest(dict(script_name=name, reference_commit=evidence["reference_commit"],
                               adapter_source_sha256=evidence["adapter_source_sha256"]))
        identities[name] = (f"script:{name}", identity)
    return _evaluation_records(evaluation, identities, "script_name", response_run=response_run)


def normalize_partner_seat(ego, response, *, minimum_episodes=100, denominator_epsilon=1e-8):
    """Native task-return ratio to an *estimated* best response, per seat.

    Both records must refer to the same partner bytes, seat, horizon, reward
    definition and evaluation RNG. A 10M-step response is not automatically a
    converged or globally optimal best response. Ratios are never clipped to
    one; zero denominators produce an undefined result rather than infinity.
    """
    if minimum_episodes < 100:
        raise ValueError("Final normalization requires >=100 episodes per partner and seat")
    if not math.isfinite(denominator_epsilon) or denominator_epsilon <= 0:
        raise ValueError("Denominator epsilon must be positive and finite")
    for key in ("partner_id", "partner_payload_sha256", "ego_physical_player", "horizon",
                "task_reward_definition", "evaluation_seed"):
        if key not in ego or key not in response or ego[key] != response[key]:
            raise ValueError(f"Ego/response evaluation mismatch: {key}")
    if type(ego["ego_physical_player"]) is not int or ego["ego_physical_player"] not in (0, 1):
        raise ValueError("Expected physical ego seat 0 or 1")
    if ego["horizon"] != 400 or ego["task_reward_definition"] != TASK_REWARD_DEFINITION:
        raise ValueError("Normalization requires the canonical 400-step native task-reward protocol")
    target = response.get("target_environment_steps", 0)
    actual = response.get("completed_training_environment_steps", response.get("environment_steps", 0))
    selected = response.get("selected_environment_steps", actual)
    if (any(type(x) is not int or x < 0 for x in (target, actual, selected)) or
            target < 10_000_000 or actual < target or selected > actual):
        raise ValueError("Response training budget is incomplete; use a completed >=10M-step response")
    first = _finite_returns(ego["task_returns"], minimum_episodes, "ego")
    second = _finite_returns(response["task_returns"], minimum_episodes, "response")
    if len(first) != len(second):
        raise ValueError("Ego and response must use the same number of matched evaluation episodes")
    first_ids = ego.get("episode_ids", list(range(len(first))))
    second_ids = response.get("episode_ids", list(range(len(second))))
    if first_ids != second_ids or len(first_ids) != len(first) or len(set(first_ids)) != len(first_ids):
        raise ValueError("Ego and response must use matching, unique evaluation episode IDs")
    numerator, denominator = mean(first), mean(second)
    ratio = numerator / denominator if denominator > denominator_epsilon else None
    return dict(partner_id=ego["partner_id"], ego_physical_player=ego["ego_physical_player"],
                episodes_per_policy=len(first), ego_task_return_mean=numerator,
                response_task_return_mean=denominator, normalized_task_return=ratio,
                normalization_status="defined" if ratio is not None else "undefined_nonpositive_denominator",
                response_training_budget_complete=True,
                response_completed_training_environment_steps=actual,
                response_selected_checkpoint_environment_steps=selected,
                response_convergence_verified=response.get("convergence_verified") is True,
                best_response_optimality_verified=False,
                interpretation="Ratio to a separately trained empirical response; not an optimality bound.",
                protocol_sha256=digest({key: ego[key] for key in (
                    "partner_id", "partner_payload_sha256", "ego_physical_player", "horizon",
                    "task_reward_definition", "evaluation_seed")}))


def validate_evaluation_plan(config):
    if config.get("format") != FORMAT:
        raise ValueError("Unsupported held-out evaluation protocol")
    if config["horizon"] != 400 or config["episodes_per_partner_per_seat"] < 100:
        raise ValueError("Final evaluation requires 400 steps and >=100 episodes per partner per seat")
    if config["physical_ego_seats"] != [0, 1]:
        raise ValueError("Report the two physical ego seats separately")
    rng_seeds = [config[name] for name in ("training_pool_validation_seed", "heldout_validation_seed", "test_seed")]
    if len(set(rng_seeds)) != len(rng_seeds):
        raise ValueError("Validation and final-test RNG streams must be separate")
    heldout = config["heldout_self_play"]
    if heldout["count"] != 6 or len(set(heldout["seeds"])) != 6 or heldout["checkpoint"] != "final":
        raise ValueError("Expected six independently trained self-play final checkpoints")
    if config["response_training"]["total_environment_steps"] < 10_000_000:
        raise ValueError("Response training target must be at least 10M steps")
    if config["response_training"]["role_assignment"] != "train_both_physical_seats_report_separately":
        raise ValueError("Response role assignment must explicitly cover both physical seats")
    return dict(plan_valid=True, runtime_ready=False,
                pending=["heldout_self_play_training", "official_script_gpu_adapter_parity",
                         "response_training", "checkpoint_and_lineage_validation"],
                warning="A valid plan is not an executed evaluation or verified generalization result.")
