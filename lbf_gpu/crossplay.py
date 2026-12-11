"""Artifact contracts for frozen LBF HSP cross-play, independent of training.

Rows are biased policies; columns are the adaptive partners originally trained
with the corresponding row ID. GPU rollouts reuse the existing pair evaluator.
This module imports no ML framework until an evaluator is explicitly requested.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

FORMAT = "lbf-hsp-crossplay-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def summarize(records, num_food):
    if not records:
        raise ValueError("Cannot summarize missing episodes")
    n = len(records)
    return dict(n_episodes=n, successful_episodes=sum(r["completed"] for r in records),
                success_rate=sum(r["completed"] for r in records)/n,
                mean_team_return=sum(r["team_return"] for r in records)/n,
                mean_food_collected=sum(r["food_collected"] for r in records)/n,
                food_fraction=sum(r["food_collected"] for r in records)/(n*num_food),
                any_food_rate=sum(r["any_food"] for r in records)/n,
                collected_food_items=sum(r["food_collected"] for r in records),
                collection_events_with_both_load=sum(r["collection_events_with_both_load"] for r in records),
                invalid_actions=sum(r["invalid_actions"] for r in records))


def check_case(case, *, episodes_per_role, num_food, horizon, force_coop):
    records = case["episodes"]
    if case["n_episodes"] != 2*episodes_per_role or len(records) != 2*episodes_per_role:
        raise ValueError("Incomplete cross-play episode records")
    for index, record in enumerate(records):
        if (record["board_id"] != index % episodes_per_role
                or record["candidate_physical_agent"] != index//episodes_per_role
                or not 0 < record["episode_length"] <= horizon
                or type(record["food_collected"]) is not int
                or not 0 <= record["food_collected"] <= num_food
                or record["completed"] != (record["food_collected"] == num_food)
                or record["any_food"] != (record["food_collected"] > 0)
                or record["invalid_actions"] != 0
                or (force_coop and record["collection_events_with_both_load"] != record["food_collected"])):
            raise ValueError("Episode role, horizon or collection accounting failed")
        if (len(record["native_agent_returns"]) != 2
                or not all(math.isfinite(x) for x in [record["team_return"], *record["native_agent_returns"]])
                or not math.isclose(record["team_return"], sum(record["native_agent_returns"])/2,
                                    rel_tol=1e-5, abs_tol=1e-6)):
            raise ValueError("Task return must count mean native agent reward exactly once")
    for offset in range(episodes_per_role):
        for key in ("initial_agent_positions", "agent_levels", "food_positions", "food_levels"):
            if records[offset][key] != records[offset+episodes_per_role][key]:
                raise ValueError("Physical placements do not use matched initial boards")
    for name, expected in summarize(records, num_food).items():
        if not math.isfinite(case[name]) or not math.isclose(case[name], expected, rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError(f"Combined summary disagrees with episodes: {name}")
    for placement in (0, 1):
        raw = records[placement*episodes_per_role:(placement+1)*episodes_per_role]
        saved = case["per_placement"][str(placement)]
        for name, expected in summarize(raw, num_food).items():
            name = "episodes" if name == "n_episodes" else name
            if not math.isfinite(saved[name]) or not math.isclose(saved[name], expected, rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError(f"Placement summary disagrees with episodes: {name}")
    return case


def make_cell(evaluation, protocol, row_id, column_id):
    cell = dict(format=FORMAT, protocol_sha256=digest(protocol), row_candidate_id=row_id,
                column_adaptive_partner_id=column_id, seed=evaluation["seed"],
                all_numerical_arrays_on_gpu=evaluation["all_numerical_arrays_on_gpu"],
                case=evaluation["conditions"]["trained_pair"],
                trace=evaluation["trained_pair_trace"],
                is_cotrained_pair=row_id == column_id)
    cell["payload_sha256"] = digest(cell)
    return check_cell(cell, protocol, row_id, column_id)


def check_cell(cell, protocol, row_id, column_id):
    payload = {k:v for k,v in cell.items() if k != "payload_sha256"}
    if digest(payload) != cell.get("payload_sha256"):
        raise ValueError("Cross-play cell payload checksum mismatch")
    if (cell.get("format") != FORMAT or cell.get("protocol_sha256") != digest(protocol)
            or cell.get("row_candidate_id") != row_id or cell.get("column_adaptive_partner_id") != column_id
            or row_id not in protocol["candidate_ids"] or column_id not in protocol["candidate_ids"]
            or cell.get("seed") != protocol["evaluation_seed"]
            or cell.get("is_cotrained_pair") != (row_id == column_id)
            or cell.get("all_numerical_arrays_on_gpu") is not True):
        raise ValueError("Cross-play cell belongs to another protocol or pairing")
    env = protocol["environment"]
    check_case(cell["case"], episodes_per_role=protocol["episodes_per_role"],
               num_food=env["num_food"], horizon=env["horizon"], force_coop=env["force_coop"])
    return cell


def cell_path(run_dir, row_index, column_index):
    return Path(run_dir)/"cells"/f"r{row_index:03d}_c{column_index:03d}.json"


def build_crossplay_evaluator(env, agent, *, episodes_per_role=64):
    """Reuse one compiled, GPU-only stochastic evaluator across all pairs."""
    from .evaluation import build_evaluator
    return build_evaluator(env, agent, episodes_per_role=episodes_per_role, include_controls=False)


def matrix_summary(cells, protocol):
    ids = protocol["candidate_ids"]
    if len(cells) != len(ids)**2 or set(cells) != {(r,c) for r in ids for c in ids}:
        raise ValueError("Every matrix cell must finish; missing cells are not zero scores")
    matrices = {name:[[cells[r,c]["case"][name] for c in ids] for r in ids]
                for name in ("mean_team_return", "success_rate", "mean_food_collected")}
    summaries = {}
    for label, diagonal in (("diagonal", True), ("off_diagonal", False)):
        chosen = [cell for (r,c),cell in cells.items() if (r == c) == diagonal]
        if chosen:
            records = [e for cell in chosen for e in cell["case"]["episodes"]]
            summaries[label] = dict(cells=len(chosen), **summarize(records, protocol["environment"]["num_food"]))
    return dict(format=FORMAT, protocol_sha256=digest(protocol), row_candidate_ids=ids,
                column_adaptive_partner_ids=ids, matrices=matrices, summaries=summaries,
                evaluation_seed=protocol["evaluation_seed"], episodes_per_role=protocol["episodes_per_role"],
                evaluated_episodes=len(cells)*2*protocol["episodes_per_role"],
                axes="Rows: biased candidates; columns: their separately co-trained adaptive partners. Diagonal: co-trained pair.",
                task_reward="mean of native agent rewards, counted once; no hidden reward",
                matching="Same initial boards and sampling streams for every cell and both physical placements",
                independent_training_repeats_inferred=False,
                limitations="Pair compatibility on one fixed environment, stochastic evaluation and matched boards; not ego performance, convergence or proof of NEST motivations.",
                cell_artifacts=[dict(row_candidate_id=r,column_adaptive_partner_id=c,
                    path=str(Path("cells")/f"r{i:03d}_c{j:03d}.json"),payload_sha256=cells[r,c]["payload_sha256"])
                    for i,r in enumerate(ids) for j,c in enumerate(ids)])
