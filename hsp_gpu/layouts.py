"""Static, version-checked HSP layout data; no game engine or CLI imports."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HSP_COMMIT = "79be728dafaa6217cc15d285525bb4dc149bdeda"
HSP_ROOT = ROOT / "third_party/HSP"
LAYOUT_PATH = HSP_ROOT / "hsp/envs/overcooked/overcooked_ai_py/data/layouts/random3.layout"


def read_layout():
    """Read inert source data without importing HSP's CPU simulator."""
    commit = subprocess.check_output(["git", "-C", str(HSP_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if commit != HSP_COMMIT:
        raise RuntimeError(f"Unexpected HSP reference commit: {commit}")
    if subprocess.check_output(["git", "-C", str(HSP_ROOT), "diff", "HEAD", "--"], text=True):
        raise RuntimeError("HSP reference sources have tracked local edits")
    spec = ast.literal_eval(LAYOUT_PATH.read_text())
    rows = [row.strip() for row in spec["grid"].splitlines()]
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError("HSP layout is not rectangular")
    width, height = len(rows[0]), len(rows)
    layout = {name: [] for name in ("wall_idx", "agent_idx", "goal_idx", "plate_pile_idx", "onion_pile_idx", "pot_idx")}
    players = {}
    mapping = {"S": "goal_idx", "D": "plate_pile_idx", "O": "onion_pile_idx", "P": "pot_idx"}
    for y, row in enumerate(rows):
        for x, symbol in enumerate(row):
            index = y * width + x
            if symbol in "XSDOP":
                layout["wall_idx"].append(index)
            if symbol in mapping:
                layout[mapping[symbol]].append(index)
            if symbol in "12":
                if int(symbol) in players:
                    raise ValueError("Duplicate player start in HSP layout")
                players[int(symbol)] = index
            elif symbol not in " XSDOP":
                raise ValueError(f"Unsupported layout symbol: {symbol!r}")
    if set(players) != {1, 2}:
        raise ValueError("Expected exactly two numbered player starts")
    layout.update(height=height, width=width, agent_idx=[players[1], players[2]])
    if (spec["cook_time"], spec["num_items_for_soup"], spec["delivery_reward"]) != (20, 3, 20):
        raise ValueError("HSP task constants differ from this GPU adapter")
    return spec, rows, layout
