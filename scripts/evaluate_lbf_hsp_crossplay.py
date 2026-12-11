"""Evaluate selected LBF HSP candidates against all selected adaptive partners.

Source scripts/lbf-env.sh first. The public launcher checks artifacts and SSD
paths, then binds a monitored GPU 2 worker. --resume reuses only validated cells
from the identical frozen protocol. No model training occurs in this script.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lbf_gpu.crossplay import (FORMAT, build_crossplay_evaluator, cell_path, check_cell,
                              digest, make_cell, matrix_summary)
from scripts.run_lbf_hsp_population import (file_hash, local, queue_lock, read_json,
                                           validate_entry, write_json)


def make_protocol(args):
    if os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Source scripts/lbf-env.sh before launching cross-play")
    for name in ("TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "JAX_COMPILATION_CACHE_DIR", "PYTHONPYCACHEPREFIX"):
        if ROOT not in Path(os.environ.get(name, "")).resolve().parents:
            raise RuntimeError(f"{name} must stay inside the project")
    if not 0 <= args.seed < 2**32:
        raise ValueError("Evaluation seed must be a uint32 integer")
    population = args.population_dir
    frozen = read_json(population/"protocol.json")
    manifest = read_json(population/"manifest.json")
    selection = read_json(population/"selection.json")
    pool = read_json(population/"selected_pool.json")
    if (read_json(population/"status.json")["status"] != "complete"
            or manifest["completed_count"] != len(frozen["candidates"])
            or len(manifest["candidates"]) != len(frozen["candidates"])):
        raise ValueError("The source population must finish before cross-play")
    ids = selection["selected_ids"]
    if len(ids) != 18 or ids != sorted(set(ids)) or pool["candidates"] != selection["selected_pool"]:
        raise ValueError("Expected the verified 18-member selected population")
    indexed = {e["candidate_id"]:e for e in manifest["candidates"]}
    if len(indexed) != len(manifest["candidates"]):
        raise ValueError("Duplicate candidate IDs in population manifest")
    entries = pool["candidates"]
    if [e["candidate_id"] for e in entries] != ids or any(e != indexed[e["candidate_id"]] for e in entries):
        raise ValueError("Selected pool differs from the original population manifest")
    inputs = [population/name for name in ("protocol.json", "manifest.json", "selection.json", "selected_pool.json")]
    signature = None
    for entry in entries:
        validate_entry(entry, frozen)
        for path in entry["agent_paths"]:
            path = local(path)
            metadata_path = Path(str(path)+".json")
            meta = read_json(metadata_path)
            actual = {k:meta[k] for k in ("agent_config", "observation_dim", "critic_dim", "action_dim")}
            if signature is None:
                signature = actual
            if signature != actual:
                raise ValueError("All cross-play exports must share one architecture")
            inputs.extend((path, metadata_path))
        inputs.append(local(entry["evaluation_path"]))
    sources = [ROOT/path for path in (
        "lbf_gpu/crossplay.py", "lbf_gpu/evaluation.py", "lbf_gpu/inputs.py", "lbf_gpu/agents.py",
        "lbf_gpu/environment.py", "lbf_gpu/config.py", "lbf_gpu/checkpoints.py",
        "scripts/evaluate_lbf_hsp_crossplay.py", "scripts/run_lbf_hsp_population.py",
        "scripts/run_lbf_hsp.py", "scripts/gpu2_monitor.py", "scripts/run_nest_experiment1.py",
        "scripts/lbf-env.sh", "requirements-lbf-gpu.txt")]
    return dict(format=FORMAT, candidate_ids=ids, candidates=entries,
                population_dir=str(population.relative_to(ROOT)), environment=frozen["base_config"]["environment"],
                architecture=signature, evaluation_seed=args.seed, episodes_per_role=args.episodes_per_role,
                baseline_evaluation_seed=frozen["population_config"]["evaluation_seed"],
                baseline_episodes_per_role=frozen["population_config"]["evaluation_episodes_per_role"],
                expected_peak_mib=args.expected_peak_mib, action_mask_used=False,
                input_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in inputs},
                source_sha256={str(p.relative_to(ROOT)):file_hash(p) for p in sources},
                roles=dict(row="biased_teammate", column="adaptive_partner"),
                policy="frozen stochastic categorical policy; native task reward only")


def verify_files(protocol):
    for mapping in (protocol["input_sha256"], protocol["source_sha256"]):
        for path, value in mapping.items():
            if file_hash(local(path)) != value:
                raise ValueError(f"Frozen cross-play input/source changed: {path}")


def collect_cells(run_dir, protocol):
    ids, cells = protocol["candidate_ids"], {}
    expected = {cell_path(run_dir,i,j) for i in range(len(ids)) for j in range(len(ids))}
    if set((run_dir/"cells").glob("*.json")) - expected:
        raise ValueError("Unexpected saved cross-play cells")
    for i,row in enumerate(ids):
        for j,column in enumerate(ids):
            path = cell_path(run_dir,i,j)
            if path.exists():
                cells[row,column] = check_cell(read_json(path),protocol,row,column)
    return cells


def progress(run_dir, protocol, cells, *, state, started, current=None):
    status = dict(status=state, completed_cells=len(cells), total_cells=len(protocol["candidate_ids"])**2,
                  evaluated_episodes=len(cells)*2*protocol["episodes_per_role"], current_cell=current,
                  session_seconds=time.monotonic()-started, updated_at=datetime.now(timezone.utc).isoformat())
    write_json(run_dir/"status.json",status)
    print(json.dumps(status),flush=True)


def worker(args, protocol):
    from scripts.run_nest_experiment1 import initialize_gpu
    from scripts.run_lbf_hsp_population import gpu_check
    jax, device = initialize_gpu(allocator_overhead_mib=768)
    from lbf_gpu import LBFConfig, LBFEnvironment
    from lbf_gpu.checkpoints import load_agent, tree_digest
    verify_files(protocol)
    started = time.monotonic()
    saved = collect_cells(args.run_dir,protocol)
    with jax.default_device(jax.devices("gpu")[0]):
        models, agent = {}, None
        for entry in protocol["candidates"]:
            pair = []
            for path in entry["agent_paths"]:
                model, params, _ = load_agent(local(path))
                agent = model if agent is None else agent
                pair.append(params)
            models[entry["candidate_id"]] = tuple(pair)
        before = tree_digest(models)
        environment = LBFEnvironment(LBFConfig.from_dict(protocol["environment"]))
        evaluate = build_crossplay_evaluator(environment,agent,episodes_per_role=protocol["episodes_per_role"])
        baseline_evaluate = (evaluate if protocol["episodes_per_role"] == protocol["baseline_episodes_per_role"] else
                             build_crossplay_evaluator(environment,agent,episodes_per_role=protocol["baseline_episodes_per_role"]))
        replay = dict(format=FORMAT, protocol_sha256=digest(protocol),
                      seed=protocol["baseline_evaluation_seed"], matched_original_episodes={},
                      purpose="Replay every co-trained pair with its original seed before using the independent cross-play evaluation seed")
        for i,entry in enumerate(protocol["candidates"]):
            row = entry["candidate_id"]
            progress(args.run_dir,protocol,saved,state="evaluating",started=started,current=dict(row=row,column=None))
            gpu_check(args.expected_peak_mib)
            baseline = baseline_evaluate(models[row],protocol["baseline_evaluation_seed"])
            original = read_json(local(entry["evaluation_path"]))
            if baseline["conditions"]["trained_pair"]["episodes"] != original["conditions"]["trained_pair"]["episodes"]:
                raise AssertionError(f"Co-trained diagonal replay differs from original episodes: {row}")
            replay["matched_original_episodes"][row] = baseline["conditions"]["trained_pair"]["n_episodes"]
            write_json(args.run_dir/"diagonal_replay.json",replay)
            for j,column in enumerate(protocol["candidate_ids"]):
                if (row,column) in saved:
                    continue
                evaluation = evaluate((models[row][0],models[column][1]),protocol["evaluation_seed"])
                cell = make_cell(evaluation,protocol,row,column)
                write_json(cell_path(args.run_dir,i,j),cell)
                saved[row,column] = cell
            progress(args.run_dir,protocol,saved,state="evaluating",started=started,current=dict(row=row,column=None))
        if before != tree_digest(models):
            raise AssertionError("Frozen policy parameters changed during evaluation")
        verify_files(protocol)
        gpu_check(args.expected_peak_mib)
        result = matrix_summary(saved,protocol)
        result.update(all_numerical_arrays_on_gpu=True, frozen_parameters_unchanged=True,
                      diagonal_replay_matches_original=True, diagonal_replayed_pairs=len(replay["matched_original_episodes"]),
                      diagonal_replay_seed=protocol["baseline_evaluation_seed"],
                      wall_seconds=time.monotonic()-started, physical_gpu=2, gpu_uuid=device["uuid"])
        write_json(args.run_dir/"crossplay.json",result)
        progress(args.run_dir,protocol,saved,state="complete",started=started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path,help="New output directory inside project outputs/")
    parser.add_argument("--population-dir",type=Path,default=ROOT/"outputs/lbf_hsp_population_20261210_v2")
    parser.add_argument("--seed",type=int,default=20261214,help="Matched evaluation stream shared by all matrix cells")
    parser.add_argument("--episodes-per-role",type=int,default=64)
    parser.add_argument("--expected-peak-mib",type=int,choices=(1536,),default=1536)
    parser.add_argument("--resume",action="store_true",help="Resume only this exact frozen protocol")
    parser.add_argument("--dry-run",action="store_true",help="Validate sources and models without initializing CUDA")
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir,args.population_dir = local(args.run_dir),local(args.population_dir)
    if ROOT/"outputs" not in args.run_dir.parents or args.episodes_per_role < 1:
        parser.error("Use a project output directory and positive episodes-per-role")
    protocol = make_protocol(args)
    if args.dry_run:
        print(json.dumps(dict(candidates=len(protocol["candidate_ids"]),cells=len(protocol["candidate_ids"])**2,
                              episodes=len(protocol["candidate_ids"])**2*2*args.episodes_per_role,
                              protocol_sha256=digest(protocol),validated_models=2*len(protocol["candidate_ids"]))))
        return
    if args.worker:
        if read_json(args.run_dir/"protocol.json") != protocol:
            raise ValueError("Cross-play protocol changed after launch admission")
        try:
            worker(args,protocol)
        except BaseException as error:
            previous = read_json(args.run_dir/"status.json") if (args.run_dir/"status.json").exists() else {}
            write_json(args.run_dir/"status.json",dict(previous,status="failed",error=f"{type(error).__name__}: {error}"))
            raise
        return
    existed = args.run_dir.exists() and any(args.run_dir.iterdir())
    if existed and not args.resume:
        parser.error("Use --resume for existing cross-play outputs")
    if args.resume and not (args.run_dir/"protocol.json").exists():
        parser.error("No frozen cross-play protocol to resume")
    if shutil.disk_usage(ROOT).free < 1024**3:
        raise RuntimeError("Insufficient project SSD space")
    with queue_lock(args.run_dir):
        if existed and read_json(args.run_dir/"protocol.json") != protocol:
            raise ValueError("Cannot resume with different cross-play inputs or sources")
        if not existed:
            write_json(args.run_dir/"protocol.json",protocol)
            write_json(args.run_dir/"storage.json",dict(root=str(ROOT),free_bytes=shutil.disk_usage(ROOT).free,
                                                       tmp=os.environ["TMPDIR"],cache=os.environ["XDG_CACHE_HOME"]))
        saved = collect_cells(args.run_dir,protocol)
        if len(saved) == len(protocol["candidate_ids"])**2 and (args.run_dir/"crossplay.json").exists():
            expected = matrix_summary(saved,protocol)
            result = read_json(args.run_dir/"crossplay.json")
            if any(result.get(key) != value for key,value in expected.items()):
                raise ValueError("Completed cross-play summary differs from validated cells")
            print(json.dumps(dict(status="already_complete",cells=len(saved))))
            return
        from scripts.gpu2_monitor import run_monitored
        command = [str(Path(__file__).resolve()),str(args.run_dir),"--population-dir",str(args.population_dir),
                   "--seed",str(args.seed),"--episodes-per-role",str(args.episodes_per_role),
                   "--expected-peak-mib",str(args.expected_peak_mib),"--worker"]
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_monitored(args.run_dir/"launches"/stamp,command,args.expected_peak_mib,python=ROOT/"envs/jaxaht/bin/python")


if __name__ == "__main__":
    main()
