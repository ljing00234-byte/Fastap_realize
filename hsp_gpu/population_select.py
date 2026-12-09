"""Select HSP biased partners from completed, independently evaluated exports.

This is CPU bookkeeping over saved event statistics, not game simulation or
policy inference. The metric and sum-distance greedy rule follow the pinned
author's hsp/scripts/hsp/greedy_select.py. No training/GPU modules are imported.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import HSP_SOURCE_COMMIT, IMPLEMENTATION_VERSION


ROOT = Path(__file__).resolve().parents[1]
EVENT_TYPES = (
    "put_onion_on_X", "put_dish_on_X", "put_soup_on_X",
    "pickup_onion_from_X", "pickup_onion_from_O", "pickup_dish_from_X",
    "pickup_dish_from_D", "pickup_soup_from_X", "USEFUL_DISH_PICKUP",
    "SOUP_PICKUP", "PLACEMENT_IN_POT", "delivery",
)
COHORT_KEYS = ("implementation", "hsp_source_commit", "stage", "layout", "horizon",
               "agent", "ppo", "purpose", "event_names")


def _project_path(value):
    path = Path(value).resolve()
    if path != ROOT and ROOT not in path.parents:
        raise ValueError(f"Population artifacts must remain inside the project: {path}")
    return path


def _read(path):
    return json.loads(_project_path(path).read_text())


def _digest(path):
    return hashlib.sha256(_project_path(path).read_bytes()).hexdigest()


def _write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def normalize_events(event_counts):
    """Normalize each event by the largest candidate count plus author epsilon."""
    counts = np.asarray(event_counts, dtype=np.float64)
    if counts.ndim != 2 or not counts.shape[0] or not counts.shape[1]:
        raise ValueError("Expected a nonempty candidate-by-event matrix")
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Event counts must be finite and nonnegative")
    denominator = counts.max(axis=0) + 1e-3
    return counts / denominator[None, :], denominator


def greedy_select(runs, metric, k, *, selection_seed=0):
    """Author's max-sum-L1 rule, with a reproducibly seeded first candidate.

    The author uses an unseeded np.random.randint, then float32 score storage
    and argmax (first index wins ties). Sort runs first to preserve that tie
    rule. Identical candidates remain eligible: this algorithm does not assert
    that every returned policy has a unique behavior.
    """
    runs = list(runs)
    values = np.asarray(metric, dtype=np.float64)
    if runs != sorted(set(runs)) or values.ndim != 2 or len(values) != len(runs):
        raise ValueError("Runs must be sorted and unique, matching the metric rows")
    if type(k) is not int or not 1 <= k <= len(runs) or not np.isfinite(values).all():
        raise ValueError("Invalid selection size or nonfinite metric")
    if type(selection_seed) is not int or not 0 <= selection_seed < 2**32:
        raise ValueError("selection_seed must be an unsigned 32-bit integer")
    chosen = [int(np.random.RandomState(selection_seed).randint(0, len(runs)))]
    for _ in range(1, k):
        scores = np.zeros(len(runs), dtype=np.float32)
        for index in range(len(runs)):
            if index in chosen:
                scores[index] = -1e9
            else:
                for previous in chosen:
                    scores[index] += abs(values[index] - values[previous]).sum()
        chosen.append(int(scores.argmax()))
    order = [runs[index] for index in chosen]
    return sorted(order), order


def _evaluation_events(evaluation, *, expected_episodes=None, expected_seed=None):
    if evaluation.get("horizon") != 400 or evaluation.get("all_arrays_on_gpu") is not True:
        raise ValueError("Expected complete GPU Counter Circuit evaluation")
    if evaluation.get("shared_reward_counted_once") is not True:
        raise ValueError("Evaluation does not declare shared reward counted once")
    if evaluation.get("event_order") != list(EVENT_TYPES) + ["stay"]:
        raise ValueError("Evaluation event order differs from the HSP event contract")
    if expected_seed is not None and evaluation.get("seed") != expected_seed:
        raise ValueError("Evaluation seed differs from the population protocol")
    episodes = evaluation["episodes_per_placement"]
    if type(episodes) is not int or episodes <= 0 or expected_episodes is not None and episodes != expected_episodes:
        raise ValueError("Evaluation episode count differs from the population protocol")
    conditions = evaluation["conditions"]
    required = ("learned_stochastic", "learned_greedy", "role0_random", "role0_stay")
    if any(name not in conditions for name in required):
        raise ValueError("Missing a required learned-policy or replacement-control condition")
    if conditions["learned_stochastic"].get("deterministic") is not False or \
            conditions["learned_stochastic"].get("role_controls") != [0, 0]:
        raise ValueError("Event selection requires two learned, stochastic policies")
    event_sum = np.zeros(len(EVENT_TYPES), dtype=np.float64)
    quality = {}
    for name in required:
        summaries = []
        for physical in (0, 1):
            item = conditions[name]["placements"][f"role0_player{physical}"]
            if item.get("role0_physical_player") != physical or item.get("episodes") != episodes:
                raise ValueError("Evaluation placement or episode accounting mismatch")
            if item.get("all_complete_episodes") is not True or item.get("all_finite") is not True:
                raise ValueError("Incomplete or nonfinite evaluation cannot enter the pool")
            returns = np.asarray(item["task_returns"], dtype=np.float64)
            if returns.shape != (episodes,) or not np.isfinite(returns).all() or (returns < 0).any():
                raise ValueError("Invalid evaluation episode returns")
            if not np.isclose(returns.mean(), item["task_return_mean"], rtol=1e-6, atol=1e-6):
                raise ValueError("Evaluation mean does not match its episode returns")
            if item["successful_episodes"] != int((returns >= 20).sum()):
                raise ValueError("Evaluation success count does not match returns")
            roles = item["roles"]
            if len(roles) != 2 or [role["logical_role"] for role in roles] != [0, 1]:
                raise ValueError("Evaluation must preserve logical role ownership")
            role_events = np.asarray([[role["event_counts_per_episode"][event] for event in EVENT_TYPES]
                                      for role in roles], dtype=np.float64)
            if not np.isfinite(role_events).all() or (role_events < 0).any():
                raise ValueError("Invalid event counts")
            if not np.isclose(role_events[:, -1].sum() * 20, returns.mean(), rtol=1e-6, atol=1e-6):
                raise ValueError("Delivery event counts disagree with shared task returns")
            if name == "learned_stochastic":
                # Official compute_metric adds the two w0 placement means.
                event_sum += role_events[0]
            summaries.append({"role0_physical_player": physical, "episodes": episodes,
                              "task_return_mean": float(returns.mean()),
                              "successful_episodes": int((returns >= 20).sum())})
        quality[name] = {"placements": summaries,
                         "task_return_mean": sum(item["task_return_mean"] for item in summaries) / 2,
                         "successful_episodes": sum(item["successful_episodes"] for item in summaries),
                         "episodes": 2 * episodes}
    quality["zero_task_return_with_training_partner"] = quality["learned_stochastic"]["task_return_mean"] == 0
    quality["stochastic_failures_observed"] = quality["learned_stochastic"]["successful_episodes"] < 2 * episodes
    return event_sum, quality


def _validate_candidate(entry, manifest):
    seed = entry["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Candidate seed must be a nonnegative integer")
    training = _project_path(entry["training_dir"])
    result = _read(training / "result.json")
    provenance = _read(training / "config.json")
    config = provenance["configuration"]
    steps = result.get("environment_steps", 0)
    if result.get("status") != "complete" or result.get("purpose") != "stage1_gpu_port_training" or \
            steps < manifest["target_environment_steps"] or steps != entry["environment_steps"]:
        raise ValueError(f"Seed {seed} has not completed the required formal training")
    if provenance.get("target_environment_steps") != steps or result.get("all_state_on_gpu") is not True or \
            result.get("checkpoint_roundtrip_equal") is not True:
        raise ValueError(f"Seed {seed} has an incomplete training validation record")
    if config.get("seed") != seed or config.get("implementation") != IMPLEMENTATION_VERSION or \
            config.get("hsp_source_commit") != HSP_SOURCE_COMMIT or config.get("layout") != "random3" or \
            config.get("horizon") != 400 or config.get("stage") != "stage1_one_biased_adaptive_pair":
        raise ValueError(f"Seed {seed} training provenance mismatch")
    paths = [_project_path(path) for path in entry["agent_paths"]]
    if len(paths) != 2 or len(result["agents"]) != 2:
        raise ValueError("Both independent S1 roles must be exported")
    hashes, metadata_hashes, metadata = [], [], []
    for role, path in enumerate(paths):
        exported = _read(str(path) + ".json")
        validation = result["agents"][role]
        if exported.get("format") != IMPLEMENTATION_VERSION + "-agent" or exported.get("role") != role or \
                exported.get("provenance") != provenance or exported.get("hidden_weights") != config["hidden_weights"][role] or \
                exported.get("agent_config") != config["agent"] or exported.get("observation_shape") != [5, 8, 26] or \
                exported.get("action_dim") != 6:
            raise ValueError("Export metadata does not match its completed training run")
        if validation.get("role") != role or _project_path(validation["path"]) != path or \
                validation.get("inference_roundtrip_equal") is not True or validation.get("value_scale_roundtrip_equal") is not True:
            raise ValueError("Independent model roundtrip was not verified")
        digest = _digest(path)
        if digest != exported["payload_sha256"]:
            raise ValueError("Export payload checksum mismatch")
        hashes.append(digest)
        metadata_hashes.append(_digest(str(path) + ".json"))
        metadata.append(exported)
    evaluation_path = _project_path(entry["evaluation_path"])
    evaluation = _read(evaluation_path)
    if len(evaluation["exports"]) != 2:
        raise ValueError("Evaluation did not identify both model exports")
    for role, evaluated in enumerate(evaluation["exports"]):
        if evaluated.get("role") != role or _project_path(evaluated["path"]) != paths[role] or \
                evaluated.get("payload_sha256") != hashes[role] or evaluated.get("provenance") != provenance or \
                evaluated.get("hidden_weights") != metadata[role]["hidden_weights"]:
            raise ValueError("Evaluation used a different model or training provenance")
    events, quality = _evaluation_events(evaluation,
        expected_episodes=manifest.get("evaluation_episodes_per_placement"), expected_seed=manifest.get("evaluation_seed"))
    record = dict(seed=seed, training_dir=str(training), environment_steps=steps,
                  evaluation_path=str(evaluation_path), evaluation_sha256=_digest(evaluation_path),
                  agent_paths=[str(path) for path in paths], agent_sha256=hashes, agent_metadata_sha256=metadata_hashes,
                  hidden_weights=config["hidden_weights"][0], role0_event_sum=events.tolist(), quality=quality)
    return record, {key: config[key] for key in COHORT_KEYS}


def select_population(manifest_path, output_dir, k=18):
    """Validate a completed cohort, then select biased role-0 model exports.

    No candidate is dropped for low task reward: biased objectives can produce
    valid specialized or unhelpful policies. Scores and failures remain visible
    in validated_candidates.json and selection is solely event-diversity based.
    """
    manifest_path, output_dir = _project_path(manifest_path), _project_path(output_dir)
    manifest = _read(manifest_path)
    if manifest.get("format") != "hsp-gpu-population-v1":
        raise ValueError("Unsupported population manifest")
    expected = manifest.get("expected_candidates", 36)
    if type(expected) is not int or expected < 1 or type(k) is not int or not 1 <= k <= expected:
        raise ValueError("Invalid candidate count or selection size")
    if type(manifest.get("target_environment_steps")) is not int or manifest["target_environment_steps"] < 10_000_000:
        raise ValueError("Formal population candidates require at least 10 million environment steps")
    entries = manifest.get("candidates", [])
    if len(entries) != expected or manifest.get("completed_count") != expected:
        raise ValueError("All expected candidates must finish before selection")
    if len({entry["seed"] for entry in entries}) != expected:
        raise ValueError("Duplicate candidate seed")
    validated, cohort = [], None
    for entry in sorted(entries, key=lambda item: item["seed"]):
        record, identity = _validate_candidate(entry, manifest)
        if cohort is not None and identity != cohort:
            raise ValueError("Candidates use inconsistent environment, network or PPO settings")
        cohort = identity
        validated.append(record)
    counts = np.asarray([item["role0_event_sum"] for item in validated])
    metric, denominator = normalize_events(counts)
    selection_seed = manifest.get("selection_seed", 0)
    selected, greedy_order = greedy_select([item["seed"] for item in validated], metric, k,
                                           selection_seed=selection_seed)
    # Report exact duplicates instead of claiming the greedy procedure removes all.
    groups = {}
    for item in validated:
        groups.setdefault(tuple(item["role0_event_sum"]), []).append(item["seed"])
    report = dict(format="hsp-gpu-population-selection-v1", source_commit=HSP_SOURCE_COMMIT,
                  manifest_path=str(manifest_path), manifest_sha256=_digest(manifest_path),
                  candidate_count=expected, selected_count=k, selected_seeds=selected,
                  greedy_order=greedy_order, selection_seed=selection_seed,
                  event_types=list(EVENT_TYPES), event_condition="learned_stochastic",
                  placement_aggregation="sum of two per-episode role-0 event means",
                  normalization="event / (candidate-column maximum + 0.001)",
                  normalization_denominator=denominator.tolist(), normalized_events=metric.tolist(),
                  greedy_rule="maximum sum of L1 distances to all already selected candidates",
                  tie_rule="first candidate in increasing seed order", score_accumulation="float32",
                  identical_event_groups=[seeds for seeds in groups.values() if len(seeds) > 1],
                  evaluation_seed=manifest.get("evaluation_seed"),
                  evaluation_episodes_per_placement=manifest.get("evaluation_episodes_per_placement"),
                  task_reward_filter_applied=False, cohort_configuration=cohort,
                  complete_original_hsp_mixed_pool=False,
                  limitations=["This contains selected biased HSP S1 policies only; the author's full S2 pool also uses 18 MEP checkpoints.",
                               "The first greedy index is explicitly seeded here; the author script leaves its NumPy RNG unseeded.",
                               "Event-diversity selection does not establish cooperation quality or unseen-partner generalization."])
    pool = dict(format="hsp-gpu-selected-biased-pool-v1", count=k, source_selection="selection.json",
                teammates=[dict(seed=item["seed"], role=0, model_path=item["agent_paths"][0],
                                metadata_path=item["agent_paths"][0] + ".json",
                                payload_sha256=item["agent_sha256"][0], metadata_sha256=item["agent_metadata_sha256"][0],
                                hidden_weights=item["hidden_weights"],
                                evaluation_path=item["evaluation_path"], quality=item["quality"])
                           for item in validated if item["seed"] in selected],
                includes_mep=False, complete_original_hsp_mixed_pool=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write(output_dir / "validated_candidates.json", dict(candidates=validated, cohort_configuration=cohort))
    _write(output_dir / "selection.json", report)
    _write(output_dir / "selected_pool.json", pool)
    return report
