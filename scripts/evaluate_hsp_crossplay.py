"""Resume-safe GPU-only crossplay of selected HSP role-0 policies and their role-1 partners.

The diagonal is checked against the original stochastic evaluation before any
off-diagonal cells run. One PairEvaluator is reused for the complete matrix.
Importing this module or using --check-inputs never initializes JAX or a game.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FORMAT = "hsp-gpu-crossplay-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def project_file(value):
    path = Path(value).resolve()
    if ROOT not in path.parents or not path.is_file():
        raise ValueError(f"Expected an existing project-local file: {path}")
    return path


def build_protocol(args):
    """Resolve both roles from provenance, with no accelerator imports."""
    pool_path, manifest_path = project_file(args.selected_pool), project_file(args.manifest)
    pool, manifest = read_json(pool_path), read_json(manifest_path)
    if pool.get("format") != "hsp-gpu-selected-biased-pool-v1":
        raise ValueError("Unsupported selected pool")
    if manifest.get("format") != "hsp-gpu-population-v1":
        raise ValueError("Unsupported population manifest")
    selection_path = project_file(pool_path.parent / pool["source_selection"])
    selection = read_json(selection_path)
    seeds = [item["seed"] for item in pool["teammates"]]
    if (len(seeds) != pool["count"] or len(set(seeds)) != len(seeds)
            or not seeds or seeds != selection["selected_seeds"]):
        raise ValueError("Selected pool membership/order mismatch")
    if (project_file(selection["manifest_path"]) != manifest_path
            or selection["manifest_sha256"] != sha256(manifest_path)):
        raise ValueError("Selection does not match the population manifest checksum")
    if args.seed != manifest["evaluation_seed"]:
        raise ValueError("Use the original evaluation seed for diagonal replay")
    candidates = {item["seed"]: item for item in manifest["candidates"]}
    if len(candidates) != len(manifest["candidates"]):
        raise ValueError("Duplicate population seed")
    inputs = {str(path): sha256(path) for path in (pool_path, manifest_path, selection_path)}
    models, baselines, architecture = {}, {}, None
    for selected in pool["teammates"]:
        seed = selected["seed"]
        candidate = candidates[seed]
        if candidate["status"] != "complete" or len(candidate["agent_paths"]) != 2:
            raise ValueError(f"Incomplete pair for seed {seed}")
        if selected["role"] != 0:
            raise ValueError("Rows must contain selected role-0 policies")
        pair = []
        for role, raw_path in enumerate(candidate["agent_paths"]):
            path = project_file(raw_path)
            metadata_path = project_file(str(path) + ".json")
            metadata = read_json(metadata_path)
            payload_hash, metadata_hash = sha256(path), sha256(metadata_path)
            configuration = metadata["provenance"]["configuration"]
            if (metadata["format"] != "hsp-gpu-s1-v1-agent" or metadata["role"] != role
                    or metadata["payload_sha256"] != payload_hash or configuration["seed"] != seed
                    or configuration["horizon"] != 400 or configuration["layout"] != "random3"):
                raise ValueError(f"Model provenance/role/checksum mismatch: {path}")
            signature = {key: metadata[key] for key in ("agent_config", "observation_shape", "action_dim")}
            if architecture is None:
                architecture = signature
            if signature != architecture:
                raise ValueError("One reusable evaluator requires identical model architectures")
            if role == 0 and (project_file(selected["model_path"]) != path
                              or project_file(selected["metadata_path"]) != metadata_path
                              or selected["payload_sha256"] != payload_hash
                              or selected["metadata_sha256"] != metadata_hash):
                raise ValueError(f"Selected role-0 export mismatch for seed {seed}")
            pair.append(dict(path=str(path), metadata_path=str(metadata_path), role=role,
                             seed=seed, payload_sha256=payload_hash, metadata_sha256=metadata_hash,
                             configuration_sha256=digest(configuration)))
            inputs[str(path)], inputs[str(metadata_path)] = payload_hash, metadata_hash
        if pair[0]["configuration_sha256"] != pair[1]["configuration_sha256"]:
            raise ValueError(f"Exports were not trained as one pair: seed {seed}")
        evaluation_path = project_file(candidate["evaluation_path"])
        if evaluation_path != project_file(selected["evaluation_path"]):
            raise ValueError("Selected evaluation differs from population evaluation")
        baseline = read_json(evaluation_path)
        if (baseline["seed"] != args.seed or baseline["horizon"] != 400
                or baseline["episodes_per_placement"] < args.episodes_per_placement):
            raise ValueError("Original evaluation cannot supply requested diagonal replay")
        for role, export in enumerate(baseline["exports"]):
            if (project_file(export["path"]) != Path(pair[role]["path"])
                    or export["payload_sha256"] != pair[role]["payload_sha256"] or export["role"] != role):
                raise ValueError("Original evaluation used different model exports")
        inputs[str(evaluation_path)] = sha256(evaluation_path)
        baselines[str(seed)] = {
            "path": str(evaluation_path), "sha256": inputs[str(evaluation_path)],
            "task_returns": {f"role0_player{flip}": baseline["conditions"]["learned_stochastic"]
                             ["placements"][f"role0_player{flip}"]["task_returns"][:args.episodes_per_placement]
                             for flip in (0, 1)},
        }
        models[str(seed)] = pair
    sources = sorted((ROOT / "hsp_gpu").glob("*.py")) + [
        Path(__file__).resolve(), ROOT / "scripts/gpu2_monitor.py",
        ROOT / "scripts/run_nest_experiment1.py", ROOT / "scripts/hsp-env.sh",
        ROOT / "requirements-hsp-gpu-env-lock.txt",
    ]
    return dict(format=FORMAT, selected_seeds=seeds, models=models, baselines=baselines,
                architecture=architecture, input_sha256=inputs,
                source_sha256={str(path): sha256(path) for path in sources},
                config=dict(seed=args.seed, episodes_per_placement=args.episodes_per_placement,
                            chunk_size=args.chunk_size, horizon=400, deterministic=False,
                            row_role=0, column_role=1, shared_reward_counted_once=True,
                            random_stream="fold_in(fold_in(PRNGKey(seed), placement), episode_id)",
                            expected_peak_mib=args.expected_peak_mib,
                            allocator_overhead_mib=args.allocator_overhead_mib))


def checked_cell(cell, protocol, row_seed, column_seed):
    """Fail closed on corrupt/incompatible saved cells before allowing resume."""
    payload = {key: value for key, value in cell.items() if key != "payload_sha256"}
    if cell.get("payload_sha256") != digest(payload):
        raise ValueError("Cell payload checksum mismatch")
    if (cell.get("protocol_sha256") != digest(protocol) or cell.get("row_seed") != row_seed
            or cell.get("column_seed") != column_seed or cell.get("format") != FORMAT):
        raise ValueError("Saved cell belongs to another protocol/pair")
    n, horizon = protocol["config"]["episodes_per_placement"], protocol["config"]["horizon"]
    combined = []
    for flip in (0, 1):
        name = f"role0_player{flip}"
        entry = cell["placements"][name]
        returns, raw = entry["task_returns"], entry["episode_data"]
        if (entry["episodes"] != n or len(returns) != n or entry["role0_physical_player"] != flip
                or not entry["all_finite"] or not entry["all_complete_episodes"]):
            raise ValueError("Incomplete or invalid evaluation cell")
        if raw["task_return"] != returns or any(len(value) != n for value in raw.values()):
            raise ValueError("Per-episode diagnostics are incomplete")
        for index, task_return in enumerate(returns):
            if (not math.isfinite(task_return) or task_return < 0
                    or not raw["complete_episode"][index] or not raw["finite"][index]
                    or sum(role[11] for role in raw["events"][index]) * 20 != task_return
                    or any(sum(role) != horizon for role in raw["action_counts"][index])):
                raise ValueError("Episode failed horizon/reward/delivery accounting")
        mean = sum(returns) / n
        success = sum(value >= 20 for value in returns) / n
        if not math.isclose(entry["task_return_mean"], mean, abs_tol=1e-5, rel_tol=1e-7):
            raise ValueError("Placement return summary disagrees with episodes")
        if not math.isclose(entry["delivery_success_rate"], success, abs_tol=1e-7):
            raise ValueError("Placement success summary disagrees with episodes")
        if row_seed == column_seed:
            original = protocol["baselines"][str(row_seed)]["task_returns"][name]
            if returns != original:
                raise ValueError(f"Diagonal seed {row_seed}, placement {flip} differs from original episodes")
        combined.extend(returns)
    if bool(cell["diagonal_replay_matches_original"]) != (row_seed == column_seed):
        raise ValueError("Incorrect diagonal replay flag")
    if (not math.isclose(cell["task_return_mean"], sum(combined) / len(combined), abs_tol=1e-5)
            or not math.isclose(cell["delivery_success_rate"],
                                sum(value >= 20 for value in combined) / len(combined), abs_tol=1e-7)):
        raise ValueError("Combined summary disagrees with episodes")
    return cell


def cell_path(run_dir, row, column):
    return run_dir / "cells" / f"r{row:03d}_c{column:03d}.json"


def collect_saved(run_dir, protocol):
    saved, seeds = {}, protocol["selected_seeds"]
    expected = {cell_path(run_dir, row, col) for row in seeds for col in seeds}
    unknown = set((run_dir / "cells").glob("*.json")) - expected
    if unknown:
        raise ValueError(f"Unexpected cells in output: {sorted(unknown)}")
    for row in seeds:
        for col in seeds:
            path = cell_path(run_dir, row, col)
            if path.exists():
                saved[row, col] = checked_cell(read_json(path), protocol, row, col)
    return saved


def update_progress(run_dir, protocol, saved, *, status, started, durations, current=None):
    count, total = len(saved), len(protocol["selected_seeds"]) ** 2
    # Exclude the first cell's compilation from steady-state ETA.
    steady = durations[1:] if len(durations) > 1 else durations
    seconds_per_cell = statistics.median(steady[-8:]) if steady else None
    value = dict(status=status, completed_cells=count, total_cells=total, current_cell=current,
                 completed_diagonals=sum(row == col for row, col in saved),
                 evaluated_episodes=count * 2 * protocol["config"]["episodes_per_placement"],
                 session_seconds=time.monotonic() - started, seconds_per_cell=seconds_per_cell,
                 estimated_remaining_seconds=None if seconds_per_cell is None else (total-count)*seconds_per_cell,
                 protocol_sha256=digest(protocol), updated_at=datetime.now(timezone.utc).isoformat())
    atomic_json(run_dir / "progress.json", value)
    print(json.dumps(value, allow_nan=False), flush=True)


def evaluate_cell(evaluator, parameters, protocol, row, col):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from hsp_gpu.evaluation import _compact_trace, _summarize
    started = time.monotonic()
    config = protocol["config"]
    episodes, chunk = config["episodes_per_placement"], config["chunk_size"]
    placements, first_failure, gpu_leaves = {}, None, 0
    for flip in (0, 1):
        blocks = []
        placement_key = jax.random.fold_in(jax.random.PRNGKey(config["seed"]), flip)
        for begin in range(0, episodes, chunk):
            ids = jnp.arange(begin, begin + chunk, dtype=jnp.uint32)
            keys = jax.vmap(lambda i: jax.random.fold_in(placement_key, i))(ids)
            data, trace = evaluator.batch(parameters, keys, jnp.full((chunk,), bool(flip)))
            jax.block_until_ready((data, trace))
            leaves = [value for value in jax.tree.leaves((data, trace)) if isinstance(value, jax.Array)]
            if not leaves or any(device.platform != "gpu" for leaf in leaves for device in leaf.devices()):
                raise AssertionError("Crossplay returned non-GPU arrays")
            gpu_leaves += len(leaves)
            remaining = min(chunk, episodes - begin)
            host = {key: np.asarray(value)[:remaining] for key, value in jax.device_get(data).items()}
            blocks.append(host)
            if first_failure is None:
                failures = np.flatnonzero(host["task_return"] == 0)
                if len(failures):
                    index = int(failures[0])
                    single_trace = jax.device_get(jax.tree.map(lambda value: value[index], trace))
                    first_failure = dict(role0_physical_player=flip, episode_index=begin+index,
                                         task_return=0.0, trace=_compact_trace(single_trace))
            del data, trace, leaves
        results = {key: np.concatenate([part[key] for part in blocks]) for key in blocks[0]}
        if not all(np.isfinite(value).all() for value in results.values()):
            raise AssertionError("Non-finite per-episode diagnostics")
        summary = _summarize(results)
        summary["role0_physical_player"] = flip
        summary["episode_data"] = {key: value.tolist() for key, value in results.items()}
        placements[f"role0_player{flip}"] = summary
    all_returns = [value for entry in placements.values() for value in entry["task_returns"]]
    cell = dict(format=FORMAT, protocol_sha256=digest(protocol), row_seed=row, column_seed=col,
                row_role=0, column_role=1, placements=placements,
                task_return_mean=sum(all_returns) / len(all_returns),
                delivery_success_rate=sum(value >= 20 for value in all_returns) / len(all_returns),
                diagonal_replay_matches_original=row == col, first_failed_episode=first_failure,
                all_arrays_on_gpu=True, gpu_array_leaves_checked=gpu_leaves,
                seconds=time.monotonic()-started)
    cell["payload_sha256"] = digest(cell)
    return checked_cell(cell, protocol, row, col)


def worker(args, protocol):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, device_state = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    with jax.default_device(jax.devices("gpu")[0]):
        import jax.numpy as jnp
        from flax import serialization
        from hsp_gpu.checkpoints import load_agent
        from hsp_gpu.evaluation import PairEvaluator
        from hsp_gpu.rewards import EVENT_NAMES
        started, durations = time.monotonic(), []
        saved = collect_saved(args.run_dir, protocol)
        update_progress(args.run_dir, protocol, saved, status="loading_models", started=started, durations=durations)
        seeds = protocol["selected_seeds"]
        # Initialize the architecture once. Other exports deserialize against
        # that same tree, avoiding 36 redundant random orthogonal initializers.
        first = protocol["models"][str(seeds[0])][0]
        agent, template, _ = load_agent(first["path"])
        parameters = {}
        for seed in seeds:
            for model in protocol["models"][str(seed)]:
                payload = Path(model["path"]).read_bytes()
                if hashlib.sha256(payload).hexdigest() != model["payload_sha256"]:
                    raise ValueError("Model changed after protocol validation")
                restored = serialization.from_bytes(template, payload)
                parameters[seed, model["role"]] = jax.tree.map(jnp.asarray, restored)
        evaluator = PairEvaluator((agent, agent))
        if evaluator.env.horizon != 400:
            raise ValueError("Unexpected game horizon")
        order = [(seed, seed) for seed in seeds] + [(row, col) for row in seeds for col in seeds if row != col]
        for row, col in order:
            if (row, col) in saved:
                continue
            update_progress(args.run_dir, protocol, saved, status="running", started=started,
                            durations=durations, current=[row, col])
            cell = evaluate_cell(evaluator, (parameters[row, 0], parameters[col, 1]), protocol, row, col)
            atomic_json(cell_path(args.run_dir, row, col), cell)
            saved[row, col] = cell
            durations.append(cell["seconds"])
            update_progress(args.run_dir, protocol, saved, status="running", started=started, durations=durations)
        matrices = {metric: [[saved[row, col][metric] for col in seeds] for row in seeds]
                    for metric in ("task_return_mean", "delivery_success_rate")}
        placements = {f"role0_player{flip}": {
            metric: [[saved[row, col]["placements"][f"role0_player{flip}"][metric]
                      for col in seeds] for row in seeds]
            for metric in ("task_return_mean", "delivery_success_rate")} for flip in (0, 1)}
        report = dict(format=FORMAT, status="complete", protocol_sha256=digest(protocol),
                      row_seeds=seeds, column_seeds=seeds, row_role=0, column_role=1,
                      matrices=matrices, placement_matrices=placements, config=protocol["config"],
                      event_order=list(EVENT_NAMES), total_cells=len(saved),
                      evaluated_episodes=len(saved)*2*args.episodes_per_placement,
                      evaluated_environment_steps=len(saved)*2*args.episodes_per_placement*400,
                      all_diagonals_match_original=True, shared_reward_counted_once=True,
                      all_arrays_on_gpu=True, physical_gpu=device_state,
                      cell_payload_sha256={cell_path(args.run_dir, row, col).name: cell["payload_sha256"]
                                           for (row, col), cell in saved.items()},
                      interpretation="Rows are selected biased teammates; columns are their co-trained role-1 partners. "
                                     "Off-diagonal returns diagnose transfer between these partners, not ego training or a causal strategy/execution partition.")
        atomic_json(args.run_dir / "crossplay.json", report)
        update_progress(args.run_dir, protocol, saved, status="complete", started=started, durations=durations)
        atomic_json(args.run_dir / "status.json", dict(status="complete", report=str(args.run_dir / "crossplay.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--selected-pool", type=Path, default=ROOT / "outputs/hsp_population_20261209/selected/selected_pool.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "outputs/hsp_population_20261209/manifest.json")
    parser.add_argument("--episodes-per-placement", type=int, default=16)
    parser.add_argument("--chunk-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--allocator-overhead-mib", type=int, choices=(768, 1024), default=768)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-inputs", action="store_true", help="Validate provenance and print protocol digest without JAX/GPU or output writes")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in args.run_dir.parents:
        parser.error("Run output must stay inside project outputs/")
    if not 1 <= args.episodes_per_placement <= 100 or not 1 <= args.chunk_size <= 4:
        parser.error("Use 1..100 episodes per placement and chunk size 1..4")
    if args.expected_peak_mib < args.allocator_overhead_mib + 256:
        parser.error("Peak memory must leave at least 256 MiB for the JAX pool")
    protocol = build_protocol(args)
    protocol_path = args.run_dir / "protocol.json"
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified", selected_seeds=protocol["selected_seeds"],
                              protocol_sha256=digest(protocol), input_files=len(protocol["input_sha256"]),
                              source_files=len(protocol["source_sha256"]))))
        return
    if args.worker or args.resume:
        if not protocol_path.is_file() or read_json(protocol_path) != protocol:
            raise ValueError("Resume/worker protocol changed: source, configuration, selection or models differ")
        collect_saved(args.run_dir, protocol)
    elif args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise ValueError("Use a fresh output directory, or --resume with an unchanged protocol")
    if not args.worker:
        from scripts.gpu2_monitor import run_monitored
        if not args.resume:
            atomic_json(protocol_path, protocol)
        command = [str(Path(__file__).resolve()), str(args.run_dir), "--worker",
                   "--selected-pool", str(args.selected_pool.resolve()), "--manifest", str(args.manifest.resolve())]
        for name in ("episodes_per_placement", "chunk_size", "seed", "expected_peak_mib", "allocator_overhead_mib"):
            command.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
        if args.resume:
            command.append("--resume")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        try:
            run_monitored(args.run_dir / "launches" / stamp, command, args.expected_peak_mib,
                          python=ROOT / "envs/hsp-gpu/bin/python")
        except BaseException as exc:
            atomic_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
            raise
        return
    try:
        worker(args, protocol)
    except BaseException as exc:
        atomic_json(args.run_dir / "status.json", dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        raise


if __name__ == "__main__":
    main()
