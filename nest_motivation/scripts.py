"""JAX-compatible scripted teammates for the original Counter Circuit layout.

The four role labels describe programmed permissions, not empirical best-response
equivalence classes.  Every grid cell must pass a real environment rollout with
its hand-written cooperator before being used in a learning experiment.

Policies read the public simulator state, use no private learner state and have
no mutable Python memory.  Path tables are built once on the host from the fixed
layout; action selection and environment rollouts can then be JIT/vmap compiled.
"""

from collections import deque
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np


# Match jaxmarl.environments.overcooked.{common,overcooked}; retain plain Python
# constants so merely importing this module never initializes a GPU backend.
EMPTY, WALL, ONION, ONION_PILE = 1, 2, 3, 4
PLATE, PLATE_PILE, GOAL, POT, DISH = 5, 6, 7, 8, 9
UP, DOWN, RIGHT, LEFT, STAY, INTERACT = range(6)
DIRS = ((0, -1), (0, 1), (1, 0), (-1, 0))

ROLES = (
    ("S1", "隔台供应", "Counter supplier"),
    ("S2", "烹饪出餐", "Counter cook and server"),
    ("S3", "全流程", "Full-process teammate"),
    ("S4", "专职出餐", "Dedicated server"),
)
# V4 is the held-out execution combination for the downstream ego experiment.
STYLES = (
    {"counter_x": 2, "interaction_delay": 0, "yield_mode": "backoff"},
    {"counter_x": 3, "interaction_delay": 1, "yield_mode": "wait_then_backoff"},
    {"counter_x": 5, "interaction_delay": 2, "yield_mode": "backoff"},
    {"counter_x": 4, "interaction_delay": 4, "yield_mode": "wait_then_backoff"},
)
ROLE_EVENT_NAMES = (
    "onion_source_pickups", "counter_onion_pickups", "onion_pot_placements",
    "counter_onion_drops", "plate_pickups", "soup_pickups", "deliveries",
)


def grid_metadata():
    """Return JSON-serializable definitions in S1V1, ..., S4V4 row order."""
    cells = []
    for role, (name, zh, en) in enumerate(ROLES):
        for style, values in enumerate(STYLES):
            cells.append(
                {
                    "script_id": role * 4 + style,
                    "id": f"{name}V{style + 1}",
                    "strategy": name,
                    "style": f"V{style + 1}",
                    "strategy_zh": zh,
                    "strategy_en": en,
                    "handoff_position": [values["counter_x"], 2],
                    "interaction_delay": values["interaction_delay"],
                    "yield_mode": values["yield_mode"],
                    "ego_training_cell": role < 3 and style < 3,
                    "candidate_role_only": True,
                }
            )
    return cells


@lru_cache(maxsize=2)
def _path_tables(width, height, wall_tuple):
    """Shortest paths for each possible other-agent blocking location.

    The last blocking index means no blocked cell.  Impossible routes have
    distance 1000 and action STAY.  The tables include all cells so runtime
    indexing does not need a ragged floor-cell representation.
    """
    size = width * height
    walls = set(wall_tuple)
    floors = [p for p in range(size) if p not in walls]
    distances = np.full((size + 1, size, size), 1000, dtype=np.int16)
    moves = np.full((size + 1, size, size), STAY, dtype=np.int32)
    for blocked in range(size + 1):
        for source in floors:
            if source == blocked:
                continue
            distances[blocked, source, source] = 0
            queue = deque([source])
            while queue:
                current = queue.popleft()
                for action, (dx, dy) in enumerate(DIRS):
                    nx, ny = current % width + dx, current // width + dy
                    nxt = ny * width + nx
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    if nxt in walls or nxt == blocked:
                        continue
                    if distances[blocked, source, nxt] != 1000:
                        continue
                    distances[blocked, source, nxt] = distances[blocked, source, current] + 1
                    moves[blocked, source, nxt] = (
                        action if current == source else moves[blocked, source, current]
                    )
                    queue.append(nxt)
    return distances, moves


def _build_policies(env):
    width, height = int(env.width), int(env.height)
    walls = tuple(sorted(map(int, np.asarray(env.layout["wall_idx"]).tolist())))
    if (width, height) != (8, 5):
        raise ValueError("The controlled script grid is defined for Counter Circuit (8 x 5)")
    expected = {y * width + x for y in (0, 4) for x in range(width)}
    expected |= {y * width + x for y in range(1, 4) for x in (0, 7)}
    expected |= {2 * width + x for x in range(2, 6)}
    if set(walls) != expected:
        raise ValueError("Counter Circuit wall topology does not match the registered script grid")

    size = width * height
    distances_np, moves_np = _path_tables(width, height, walls)
    distances, moves = jnp.asarray(distances_np), jnp.asarray(moves_np)
    xy = np.stack((np.arange(size) % width, np.arange(size) // width), axis=-1)
    dirs = np.asarray(DIRS, dtype=np.int32)
    # An object reached by facing direction d is approached from object - DIR[d].
    approach_xy = xy[:, None, :] - dirs[None, :, :]
    approach_valid_np = (
        (approach_xy[..., 0] >= 0)
        & (approach_xy[..., 0] < width)
        & (approach_xy[..., 1] >= 0)
        & (approach_xy[..., 1] < height)
    )
    approach_idx_np = np.clip(approach_xy[..., 1] * width + approach_xy[..., 0], 0, size - 1)
    approach_valid_np &= ~np.isin(approach_idx_np, walls)
    approach_indices = jnp.asarray(approach_idx_np)
    approach_valid = jnp.asarray(approach_valid_np)
    direction_vectors = jnp.asarray(dirs)
    handoffs = jnp.asarray([2 * width + v["counter_x"] for v in STYLES])
    delays = jnp.asarray([v["interaction_delay"] for v in STYLES])
    wait_styles = jnp.asarray([v["yield_mode"].startswith("wait") for v in STYLES])
    center_mask = jnp.asarray([(p // width == 2 and 2 <= p % width <= 5) for p in range(size)])
    floor_mask = jnp.asarray([p not in walls for p in range(size)])
    all_objects = jnp.arange(size)

    def policy(state, script_id, agent_index=1, *, cooperator=False):
        script_id = jnp.asarray(script_id, dtype=jnp.int32)
        agent_index = jnp.asarray(agent_index, dtype=jnp.int32)
        role, style = script_id // 4, script_id % 4
        # Internal role 4 is a preparation-only cook, the complement of S4.
        if cooperator:
            role = jnp.take(jnp.asarray([1, 0, 2, 4]), role)
        pos = state.agent_pos[agent_index].astype(jnp.int32)
        other_pos = state.agent_pos[1 - agent_index].astype(jnp.int32)
        source = pos[1] * width + pos[0]
        blocked = other_pos[1] * width + other_pos[0]
        inventory = state.agent_inv[agent_index]
        other_inventory = state.agent_inv[1 - agent_index]
        padding = (state.maze_map.shape[0] - height) // 2
        board = state.maze_map[padding : padding + height, padding : padding + width]
        objects = board[..., 0].reshape(-1)
        status = board[..., 2].reshape(-1).astype(jnp.int32)
        pot_mask = objects == POT
        fillable = pot_mask & (status > 20)
        nonempty = pot_mask & (status < 23)
        ready = pot_mask & (status == 0)
        cooking = pot_mask & (status <= 20)
        handoff = handoffs[style]
        designated = all_objects == handoff
        empty_counter = center_mask & (objects == WALL)
        counter_onion = center_mask & (objects == ONION)
        other_holds_plate = other_inventory == PLATE
        can_claim_soup = jnp.sum(nonempty) > other_holds_plate.astype(jnp.int32)
        should_plate = can_claim_soup & (jnp.any(ready) | ~jnp.any(fillable))

        # Select a set of legal target objects. Costs break ties only; they do
        # not reward the learned partner and never change simulator dynamics.
        onion_targets = jnp.where(role == 1, counter_onion, objects == ONION_PILE)
        # For the full-process teammate, accept a supplied onion when available.
        onion_targets = jnp.where((role == 2) & jnp.any(counter_onion), counter_onion, onion_targets)
        get_plate = (objects == PLATE_PILE) | (center_mask & (objects == PLATE))
        empty_targets = jnp.where(should_plate, get_plate, onion_targets)
        empty_targets = jnp.where(role == 0, objects == ONION_PILE, empty_targets)
        empty_targets = jnp.where(role == 3, jnp.where(jnp.any(nonempty), get_plate, False), empty_targets)
        empty_targets = jnp.where(role == 4, jnp.where(jnp.any(fillable), objects == ONION_PILE, False), empty_targets)

        onion_drop = jnp.where(jnp.any(fillable), fillable, empty_counter)
        # S1 is strictly a supplier: it never interacts with pots.
        onion_drop = jnp.where(role == 0, empty_counter & designated, onion_drop)
        plate_target = jnp.where(jnp.any(ready), ready, cooking)
        targets = jnp.where(inventory == EMPTY, empty_targets, False)
        targets = jnp.where(inventory == ONION, onion_drop, targets)
        targets = jnp.where(inventory == PLATE, plate_target, targets)
        targets = jnp.where(inventory == DISH, objects == GOAL, targets)
        # Unexpected inventories (e.g. when inspecting a randomized state) do
        # not grant a role extra permissions: put the object on a counter.
        unsupported_inventory = (
            ((role == 0) & ((inventory == PLATE) | (inventory == DISH)))
            | ((role == 3) & (inventory == ONION))
            | ((role == 4) & ((inventory == PLATE) | (inventory == DISH)))
        )
        targets = jnp.where(unsupported_inventory, empty_counter, targets)

        # Supplier operates below the center, its complementary cook above it.
        # This is a route preference of the specified role, not a wall change.
        allowed_sides = approach_valid
        is_supplier_drop = (role == 0) & (inventory == ONION)
        is_cook_pickup = (role == 1) & (inventory == EMPTY) & ~should_plate
        allowed_sides = allowed_sides & jnp.where(
            is_supplier_drop & center_mask[:, None],
            jnp.arange(4)[None, :] == UP,
            True,
        )
        allowed_sides = allowed_sides & jnp.where(
            is_cook_pickup & center_mask[:, None],
            jnp.arange(4)[None, :] == DOWN,
            True,
        )

        base_cost = distances[blocked, source, approach_indices].astype(jnp.float32)
        # Favor finishing a partial pot before opening another one.
        pot_cost = jnp.where(fillable & (inventory == ONION), (status - 20) * 3.0, 0.0)
        # Designated handoff is preferred, but a cook can use another supplied
        # onion. Only the supplier's drop location is a hard style constraint.
        handoff_cost = jnp.where(counter_onion & ~designated, 2.0, 0.0)
        cost = base_cost + (pot_cost + handoff_cost)[:, None]
        cost = jnp.where(targets[:, None] & allowed_sides, cost, 10000.0)
        chosen = jnp.argmin(cost)
        object_id, face = chosen // 4, chosen % 4
        approach = approach_indices[object_id, face]
        feasible = jnp.min(cost) < 1000
        move = moves[blocked, source, approach]
        at_approach = source == approach
        facing = state.agent_dir_idx[agent_index] == face
        interaction = jnp.where(facing, INTERACT, face)
        action = jnp.where(at_approach, interaction, move)

        # Pacing pauses only successful interaction opportunities, preserving
        # navigation and role permissions. V4 combines an unseen cadence and
        # a held-out handoff position.
        pacing_pause = (state.step % (delays[style] + 1)) != 0
        action = jnp.where((action == INTERACT) & pacing_pause, STAY, action)

        # The wait style gives the other agent up to four steps before taking
        # the alternate route. An unbounded stateless wait would create an
        # artificial absorbing deadlock in this one-cell-wide loop.
        direct_move = moves[size, source, approach]
        next_direct = pos + direction_vectors[jnp.minimum(direct_move, 3)]
        direct_blocked = (direct_move < 4) & jnp.all(next_direct == other_pos)
        bounded_wait = wait_styles[style] & (state.step % 8 < 4) & direct_blocked & ~at_approach
        action = jnp.where(bounded_wait, STAY, action)

        # If both agents need the interaction square occupied by the other,
        # symmetric retreat makes them oscillate forever. Arbitrate right of
        # way by carried work (soup, plate, onion, empty), then agent index.
        # Exactly one agent retreats; the other waits for its square to clear.
        neighbor_xy = pos[None, :] + direction_vectors
        neighbor_ids = jnp.clip(neighbor_xy[:, 1] * width + neighbor_xy[:, 0], 0, size - 1)
        legal_neighbor = (
            (neighbor_xy[:, 0] >= 0) & (neighbor_xy[:, 0] < width)
            & (neighbor_xy[:, 1] >= 0) & (neighbor_xy[:, 1] < height)
            & floor_mask[neighbor_ids] & (neighbor_ids != blocked)
        )
        separation = jnp.sum(jnp.abs(neighbor_xy - other_pos[None, :]), axis=-1)
        retreat = jnp.argmax(jnp.where(legal_neighbor, separation, -100))
        adjacent = jnp.sum(jnp.abs(pos - other_pos)) == 1
        own_priority = jnp.where(inventory == DISH, 3, jnp.where(inventory == PLATE, 2, jnp.where(inventory == ONION, 1, 0)))
        other_priority = jnp.where(other_inventory == DISH, 3, jnp.where(other_inventory == PLATE, 2, jnp.where(other_inventory == ONION, 1, 0)))
        yields = (own_priority < other_priority) | ((own_priority == other_priority) & (agent_index == 1))
        idle = jnp.where(adjacent & jnp.any(legal_neighbor) & yields, retreat, STAY)
        return jnp.where(feasible, action, idle).astype(jnp.int32)

    def teammate(state, script_id, agent_index=1):
        return policy(state, script_id, agent_index, cooperator=False)

    def cooperator(state, script_id, agent_index=0):
        return policy(state, script_id, agent_index, cooperator=True)

    return teammate, cooperator


def build_script_policy(env):
    """Build ``action(state, script_id, agent_index=1)`` for 16 grid cells."""
    return _build_policies(env)[0]


def build_cooperator_policy(env):
    """Build the manual complementary partner used only for script validation."""
    return _build_policies(env)[1]


def build_validation_rollout(env):
    """Build a GPU-ready rollout returning sparse return and action counts.

    Call as ``jax.jit(jax.vmap(rollout))(keys, script_ids)`` after the project's
    monitored launcher has bound GPU 2. Keys randomize initial orientations;
    inventories, pots and positions use the environment's standard reset.
    """
    teammate, cooperator = _build_policies(env)

    def rollout(key, script_id):
        key, reset_key = jax.random.split(key)
        _, initial = env.reset(reset_key)

        def step(carry, _):
            rng, state, total_return, action_counts, event_counts = carry
            rng, step_key = jax.random.split(rng)
            a0 = cooperator(state, script_id, 0)
            a1 = teammate(state, script_id, 1)
            _, next_state, rewards, _, _ = env.step_env(
                step_key, state, {"agent_0": a0, "agent_1": a1}
            )
            counts = action_counts.at[0, a0].add(1).at[1, a1].add(1)
            before = state.agent_inv[1]
            after = next_state.agent_inv[1]
            front = state.agent_pos[1].astype(jnp.int32) + state.agent_dir[1].astype(jnp.int32)
            padding = (state.maze_map.shape[0] - env.height) // 2
            front_object = state.maze_map[front[1] + padding, front[0] + padding, 0]
            events = jnp.asarray([
                (before == EMPTY) & (after == ONION) & (front_object == ONION_PILE),
                (before == EMPTY) & (after == ONION) & (front_object == ONION),
                (before == ONION) & (after == EMPTY) & (front_object == POT),
                (before == ONION) & (after == EMPTY) & (front_object == WALL),
                (before == EMPTY) & (after == PLATE),
                (before == PLATE) & (after == DISH),
                (before == DISH) & (after == EMPTY) & (front_object == GOAL),
            ], dtype=jnp.int32) * (a1 == INTERACT)
            return (
                rng, next_state, total_return + rewards["agent_0"], counts,
                event_counts + events,
            ), None

        (_, final_state, score, counts, events), _ = jax.lax.scan(
            step,
            (
                key, initial, jnp.float32(0), jnp.zeros((2, 6), dtype=jnp.int32),
                jnp.zeros(len(ROLE_EVENT_NAMES), dtype=jnp.int32),
            ),
            xs=None,
            length=env.max_steps,
        )
        return {
            "return": score, "action_counts": counts, "role_event_counts": events,
            "final_state": final_state,
        }

    return rollout
