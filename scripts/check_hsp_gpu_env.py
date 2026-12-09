#!/usr/bin/env python3
"""Validate the GPU Overcooked foundation for a future HSP port, without training.

The author's HSP code supplies a static layout only. The executable environment
is unmodified JaxMARL, not the author's Python/NumPy Overcooked environment.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.gpu2_monitor import run_monitored
from scripts.run_nest_experiment1 import initialize_gpu

HSP_COMMIT = "79be728dafaa6217cc15d285525bb4dc149bdeda"
HSP_ROOT = ROOT / "third_party/HSP"
LAYOUT_PATH = HSP_ROOT / "hsp/envs/overcooked/overcooked_ai_py/data/layouts/random3.layout"


def read_layout():
    """Read inert layout data; do not import or execute the CPU game engine."""
    commit = subprocess.check_output(["git", "-C", str(HSP_ROOT), "rev-parse", "HEAD"], text=True).strip()
    if commit != HSP_COMMIT:
        raise RuntimeError(f"Unexpected HSP reference commit: {commit}")
    if subprocess.check_output(["git", "-C", str(HSP_ROOT), "diff", "HEAD", "--"], text=True):
        raise RuntimeError("HSP reference sources have tracked local edits")
    spec = ast.literal_eval(LAYOUT_PATH.read_text())
    rows = [row.strip() for row in spec["grid"].splitlines()]
    if len({len(row) for row in rows}) != 1:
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
                players[int(symbol)] = index
            elif symbol not in " XSDOP":
                raise ValueError(f"Unsupported layout symbol: {symbol!r}")
    if set(players) != {1, 2}:
        raise ValueError("Expected exactly two numbered player starts")
    layout.update(height=height, width=width, agent_idx=[players[1], players[2]])
    if (spec["cook_time"], spec["num_items_for_soup"], spec["delivery_reward"]) != (20, 3, 20):
        raise ValueError("HSP task constants differ from this GPU probe")
    return spec, rows, layout


def probe(run_dir, expected_peak):
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "probe.json").exists():
        raise ValueError("Choose a fresh output directory")
    (run_dir / "status.json").write_text(json.dumps({"status": "running", "purpose": "gpu_environment_check_not_hsp_training"}) + "\n")
    started = time.monotonic()
    jax, snapshot = initialize_gpu()
    import jax.numpy as jnp
    import numpy as np
    from flax.core import FrozenDict
    from jaxmarl.environments.overcooked import Overcooked
    from jaxmarl.environments.overcooked import overcooked as implementation
    from jaxmarl.environments.overcooked.common import DIR_TO_VEC, OBJECT_TO_INDEX, make_overcooked_map
    from jaxmarl.environments.overcooked.layouts import overcooked_layouts

    spec, rows, static_layout = read_layout()
    baseline = overcooked_layouts["counter_circuit"]
    for name in ("wall_idx", "goal_idx", "plate_pile_idx", "onion_pile_idx", "pot_idx"):
        if sorted(static_layout[name]) != sorted(np.asarray(jax.device_get(baseline[name])).tolist()):
            raise AssertionError(f"HSP and JaxMARL Counter Circuit terrain differ: {name}")
    if (static_layout["height"], static_layout["width"]) != (baseline["height"], baseline["width"]):
        raise AssertionError("Counter Circuit dimensions differ")
    if (implementation.POT_FULL_STATUS, implementation.MAX_ONIONS_IN_POT,
            implementation.DELIVERY_REWARD) != (20, 3, 20):
        raise AssertionError("GPU task constants differ from expected HSP layout constants")
    layout = FrozenDict({key: jnp.asarray(value, dtype=jnp.uint32) if isinstance(value, list) else value
                         for key, value in static_layout.items()})
    env = Overcooked(layout=layout, random_reset=False, max_steps=400)
    count, horizon = 8, 400

    @jax.jit
    def rollout(key):
        key, reset_key = jax.random.split(key)
        observations, state = jax.vmap(env.reset)(jax.random.split(reset_key, count))
        initial = state

        def step(carry, _):
            key, state = carry
            key, action_key, transition_key = jax.random.split(key, 3)
            actions = jax.random.randint(action_key, (count, 2), 0, 6)
            obs, next_state, reward, done, info = jax.vmap(env.step)(
                jax.random.split(transition_key, count), state,
                {name: actions[:, index] for index, name in enumerate(env.agents)})
            finite_obs = jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in obs.values()]))
            records = {"done": done["__all__"], "rewards": jnp.stack([reward[name] for name in env.agents], axis=-1),
                       "shaped_rewards": jnp.stack([info["shaped_reward"][name] for name in env.agents], axis=-1),
                       "finite_observations": finite_obs}
            return (key, next_state), records

        (_, final), records = jax.lax.scan(step, (key, state), None, length=horizon)
        return observations, initial, final, records

    @jax.jit
    def delivery_probe(key):
        key, reset_key = jax.random.split(key)
        _, state = env.reset(reset_key)
        goal = state.goal_pos[0]
        positions = state.agent_pos.at[0].set(goal - jnp.asarray([1, 0], dtype=state.agent_pos.dtype))
        directions = state.agent_dir_idx.at[0].set(2)  # east, facing the serving tile
        inventory = state.agent_inv.at[0].set(OBJECT_TO_INDEX["dish"])
        to_xy = lambda indices: jnp.stack([indices % env.width, indices // env.width], axis=-1)
        empty_objects = jnp.array([])
        maze = make_overcooked_map(state.wall_map, state.goal_pos, positions, directions,
                                  to_xy(layout["plate_pile_idx"]), to_xy(layout["onion_pile_idx"]),
                                  state.pot_pos, jnp.full((len(static_layout["pot_idx"]),), 23),
                                  empty_objects, empty_objects, empty_objects, pad_obs=True,
                                  num_agents=2, agent_view_size=env.agent_view_size)
        prepared = state.replace(agent_pos=positions, agent_dir_idx=directions,
                                 agent_dir=DIR_TO_VEC[directions], agent_inv=inventory, maze_map=maze)
        _, after, reward, done, _ = env.step(key, prepared,
                                            {"agent_0": jnp.int32(5), "agent_1": jnp.int32(4)})
        return prepared, after, reward, done

    rollout_result = rollout(jax.random.PRNGKey(7))
    delivery_result = delivery_probe(jax.random.PRNGKey(20261209))
    jax.block_until_ready((rollout_result, delivery_result))
    leaves = [leaf for leaf in jax.tree.leaves((rollout_result, delivery_result)) if isinstance(leaf, jax.Array)]
    if not leaves or any(any(device.platform != "gpu" for device in leaf.devices()) for leaf in leaves):
        raise AssertionError("Environment outputs include non-GPU arrays")
    array_devices = sorted({str(device) for leaf in leaves for device in leaf.devices()})
    observations, initial, final, records = jax.device_get(rollout_result)
    prepared, delivered, delivery_rewards, delivery_done = jax.device_get(delivery_result)
    if not records["finite_observations"].all() or not np.isfinite(records["rewards"]).all() or not np.isfinite(records["shaped_rewards"]).all():
        raise AssertionError("Nonfinite environment observation or reward")
    if records["done"][:-1].any() or not records["done"][-1].all():
        raise AssertionError("Unexpected episode termination")
    if not (np.asarray(final.time) == 0).all():
        raise AssertionError("400-step terminal transition did not automatically reset")
    expected_positions = np.array([[index % env.width, index // env.width] for index in static_layout["agent_idx"]])
    if not np.all(initial.agent_pos == expected_positions) or not np.all(initial.agent_inv == OBJECT_TO_INDEX["empty"]):
        raise AssertionError("Reset does not match the configured HSP player positions / empty inventory")
    pot_cells = initial.maze_map[..., 0] == OBJECT_TO_INDEX["pot"]
    if not pot_cells.any() or not np.all(initial.maze_map[..., 2][pot_cells] == 23):
        raise AssertionError("Reset contains a nonempty pot")
    if not all(float(value) == 20 for value in delivery_rewards.values()) or int(delivered.agent_inv[0]) != OBJECT_TO_INDEX["empty"] or bool(delivery_done["__all__"]):
        raise AssertionError("Prepared-soup delivery did not produce the expected shared task reward")
    report = {
        "status": "passed", "purpose": "gpu_environment_check_not_hsp_training",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "seconds_including_compile": time.monotonic() - started,
        "environment_implementation": "JaxMARL Overcooked (unmodified installed source)",
        "environment_source": str(Path(implementation.__file__).resolve()),
        "environment_source_sha256": hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest(),
        "hsp_reference_repository": "https://github.com/samjia2000/HSP", "hsp_reference_commit": HSP_COMMIT,
        "layout_file": str(LAYOUT_PATH), "layout_sha256": hashlib.sha256(LAYOUT_PATH.read_bytes()).hexdigest(),
        "layout_name_in_hsp": "random3", "layout_name_in_jaxmarl": "counter_circuit",
        "terrain_matches_jaxmarl_counter_circuit": True, "layout_rows": rows,
        "initial_player_positions_xy": expected_positions.tolist(), "initial_directions_by_episode": initial.agent_dir_idx.tolist(),
        "reset_protocol": "fixed HSP player positions, empty inventory and pots; JaxMARL random initial orientations retained",
        "known_reset_difference": "HSP standard starts face north; unmodified JaxMARL randomizes orientations even when random_reset=False.",
        "task_constants": {key: spec[key] for key in ("cook_time", "num_items_for_soup", "delivery_reward")},
        "python": sys.version.split()[0], "packages": {name: version(name) for name in ("jax", "jaxlib", "jaxmarl", "flax", "numpy")},
        "backend": jax.default_backend(), "jax_platforms": os.environ.get("JAX_PLATFORMS"),
        "physical_gpu": 2, "gpu_uuid": snapshot["uuid"], "array_devices": array_devices, "gpu_array_leaves_checked": len(leaves),
        "shared_budget_mib": int(os.environ["FASTAP_MONITORED_PROJECT_BUDGET_MIB"]), "expected_peak_mib": expected_peak,
        "preallocation": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "episodes": count, "horizon": horizon, "environment_steps": count * horizon,
        "all_observations_and_rewards_finite": True, "all_episodes_terminated_and_auto_reset": True,
        "observation_shapes": {key: list(value.shape) for key, value in observations.items()},
        "random_policy_team_returns": records["rewards"][:, :, 0].sum(axis=0).tolist(),
        "delivery_mechanics_probe": {"shared_reward_per_player": {key: float(value) for key, value in delivery_rewards.items()},
                                     "inventory_cleared": True, "note": "Prepared state with a held soup beside the serving tile; this is not learned cooking or a from-scratch success."},
        "hsp_algorithm_installed_or_trained": False, "hsp_environment_parity_verified": False,
        "limitations": ["Only static layout geometry, player numbering, task constants and GPU operation are checked.",
                        "Observation features, detailed shaping/events and complete transition equivalence with the HSP CPU environment remain unverified.",
                        "This does not implement HSP hidden rewards, policy generation, selection or adaptive ego training."],
    }
    (run_dir / "probe.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (run_dir / "status.json").write_text(json.dumps({"status": "complete", "purpose": report["purpose"]}) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if ROOT / "outputs" not in run_dir.parents:
        raise ValueError("All outputs must remain under project outputs/")
    if not args.worker:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        worker = [str(Path(__file__).resolve()), str(run_dir), "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
        run_monitored(run_dir / "launches" / stamp, worker, args.expected_peak_mib, python=ROOT / "envs/hsp-gpu/bin/python")
    else:
        try:
            probe(run_dir, args.expected_peak_mib)
        except BaseException as exc:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "status.json").write_text(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            raise


if __name__ == "__main__":
    main()
