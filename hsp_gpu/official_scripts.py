"""GPU ports of four pinned HSP script state machines, not learned policies.

Source: HSP commit 79be728, script_agent/{script_agent,script_period,utils}.py.
The BFS queue, neighbor ordering, persistent goals, period transitions and
stuck-action override follow those functions. Production randomness uses JAX,
not Python/NumPy's bit stream. ``act_with_draws`` couples uniform random choices
to the CPU source during offline action-parity tests without host callbacks.
"""
from __future__ import annotations

from functools import partial
import hashlib
from pathlib import Path

from flax import struct
import jax
import jax.numpy as jnp

from .layouts import HSP_COMMIT, HSP_ROOT, read_layout


SCRIPT_NAMES = ("place_onion_in_pot", "deliver_soup", "place_onion_and_deliver_soup",
                "random3_only_onion_to_middle")
ROOT = Path(__file__).resolve().parents[1]


def adapter_sources():
    paths = [Path(__file__), *(HSP_ROOT / "hsp/envs/overcooked/script_agent" / name
                              for name in ("script_agent.py", "script_period.py", "utils.py"))]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


@struct.dataclass
class ScriptCarry:
    period: jax.Array  # 0=onion-to-pot, 1=soup-delivery, 2=onion-to-middle
    stage: jax.Array   # onion 0=pickup/1=put; soup 0=dish/1=pot/2=deliver
    put_goal: jax.Array
    object_goal: jax.Array
    random_goal: jax.Array
    last_position: jax.Array
    stuck_count: jax.Array


class GPUOfficialScript:
    """Single-episode carry API: ``reset(state, seat, key)`` and ``act(...)``.

    Each call returns ``(action_id, next_carry, diagnostics)``. State and seat
    use physical player ordering. Batch with ``jax.vmap``; no object mutation
    or CPU navigation occurs in the compiled policy.
    """
    action_dim = 6
    reference_commit = HSP_COMMIT

    def __init__(self, script_name):
        if script_name not in SCRIPT_NAMES:
            raise ValueError(f"Unsupported official script: {script_name}")
        if jax.default_backend() != "gpu":
            raise RuntimeError("Official script policies must execute on monitored GPU")
        _, rows, _ = read_layout()
        self.script_name = script_name
        self.rows = tuple(rows)
        self.height, self.width = len(rows), len(rows[0])
        self.size = self.height * self.width
        self.observation_shape = (self.height, self.width, 26)
        self.floor = jnp.asarray([c in " 12" for row in rows for c in row])
        self.terrain = {c: jnp.asarray([value == c for row in rows for value in row])
                        for c in "XPODS"}
        self.moves = jnp.asarray(((0, -1), (0, 1), (1, 0), (-1, 0)), jnp.int32)
        self.middle_positions = jnp.asarray([y == 2 and 2 <= x < 6
                                             for y in range(self.height) for x in range(self.width)])
        self.middle_movement = jnp.asarray([y >= 2 for y in range(self.height) for x in range(self.width)])

    def _period(self, value):
        if self.script_name == "place_onion_and_deliver_soup":
            return jnp.int32(value >= .5)
        return jnp.int32({"place_onion_in_pot": 0, "deliver_soup": 1,
                          "random3_only_onion_to_middle": 2}[self.script_name])

    @partial(jax.jit, static_argnums=(0,))
    def reset_with_draw(self, state, physical_player, draw):
        return ScriptCarry(self._period(draw), jnp.int32(0), jnp.int32(-1), jnp.int32(-1),
                           jnp.int32(-1), state.agent_pos[physical_player].astype(jnp.int32), jnp.int32(0))

    def reset(self, state, physical_player, key):
        return self.reset_with_draw(state, physical_player, jax.random.uniform(key))

    def _map(self, state):
        padding = (state.maze_map.shape[0] - self.height) // 2
        return state.maze_map[padding:padding + self.height, padding:padding + self.width].reshape((self.size, 3))

    def _bfs(self, state, physical_player, move_mask):
        """Exact FIFO BFS with N,S,E,W expansion, including terminal terrain."""
        start_xy = state.agent_pos[physical_player].astype(jnp.int32)
        other_xy = state.agent_pos[1 - physical_player].astype(jnp.int32)
        start = start_xy[1] * self.width + start_xy[0]
        other = other_xy[1] * self.width + other_xy[0]
        distance = jnp.full((self.size,), -1, jnp.int32).at[start].set(0)
        first_action = jnp.full((self.size,), -1, jnp.int32)
        queue = jnp.full((self.size,), -1, jnp.int32).at[0].set(start)

        def expand(carry):
            head, tail, queue, distance, first_action = carry
            current = queue[head]
            xy = jnp.asarray((current % self.width, current // self.width))

            def visit(direction, inner):
                tail, queue, distance, first_action = inner
                target_xy = xy + self.moves[direction]
                x, y = target_xy
                inside = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
                target = jnp.clip(y * self.width + x, 0, self.size - 1)
                valid = inside & (distance[target] == -1) & (target != other) & move_mask[target]
                distance = distance.at[target].set(jnp.where(valid, distance[current] + 1, distance[target]))
                first = jnp.where(current == start, direction, first_action[current])
                first_action = first_action.at[target].set(jnp.where(valid, first, first_action[target]))
                enqueue = valid & self.floor[target]
                queue = jax.lax.cond(enqueue, lambda q: q.at[tail].set(target), lambda q: q, queue)
                return tail + enqueue.astype(jnp.int32), queue, distance, first_action

            tail, queue, distance, first_action = jax.lax.fori_loop(
                0, 4, visit, (tail, queue, distance, first_action))
            return head + 1, tail, queue, distance, first_action

        _, _, _, distance, first_action = jax.lax.while_loop(
            lambda c: c[0] < c[1], expand, (jnp.int32(0), jnp.int32(1), queue, distance, first_action))
        return distance, first_action

    def _valid(self, state, physical_player, terrain_mask, kind):
        maze = self._map(state)
        object_id, pot_status = maze[:, 0], maze[:, 2]
        held = state.agent_inv[physical_player]
        # Codes mirror compute_valid_map: onion, dish, soup/cooking_soup,
        # empty/unfull_soup, and can_put. The caller already unions soup kinds.
        onion = self.terrain["O"] | (self.terrain["X"] & (object_id == 3))
        dish = self.terrain["D"] | (self.terrain["X"] & (object_id == 5))
        soup = (self.terrain["P"] & (pot_status <= 20)) | (self.terrain["X"] & (object_id == 9))
        free_pot = self.terrain["P"] & (pot_status > 20)
        can_put = ((self.terrain["X"] & (object_id == 2) & (held != 1)) |
                   (free_pot & (held == 3)) | (self.terrain["S"] & (held == 9)))
        options = jnp.stack((onion, dish, soup, free_pot, can_put))
        return options[kind] & terrain_mask

    def _choose(self, mask, draw):
        count = jnp.sum(mask.astype(jnp.int32))
        rank = jnp.minimum(jnp.floor(draw * jnp.maximum(count, 1)).astype(jnp.int32), count - 1)
        selected = jnp.argmax(mask & (jnp.cumsum(mask.astype(jnp.int32)) > rank))
        return selected.astype(jnp.int32), count > 0

    def _navigate(self, state, physical_player, goal, valid, terrain_mask, move_mask,
                  random_goal, random_move, draws, cursor):
        distance, first_action = self._bfs(state, physical_player, move_mask)
        reachable = distance != -1
        safe_goal = jnp.maximum(goal, 0)
        keep = (goal >= 0) & reachable[safe_goal] & (random_move | valid[safe_goal])
        candidates = valid & reachable
        floor_candidates = self.floor & reachable & move_mask
        candidates = jnp.where(random_move | ~jnp.any(candidates), floor_candidates, candidates)
        # The official interact() has a second fallback without move_mask.
        candidates = jnp.where((~jnp.any(candidates)) & ~random_move, self.floor & reachable, candidates)
        chosen, candidates_exist = self._choose(candidates, draws[jnp.minimum(cursor, 3)])
        nearest = jnp.argmin(jnp.where(candidates, distance, self.size + 1)).astype(jnp.int32)
        chosen = jnp.where(random_goal, chosen, nearest)
        next_goal = jnp.where(keep, goal, chosen)
        cursor += ((~keep) & random_goal).astype(jnp.int32)
        position = state.agent_pos[physical_player].astype(jnp.int32)
        forward = position + self.moves[state.agent_dir_idx[physical_player]]
        forward_id = forward[1] * self.width + forward[0]
        interacts = (~random_move) & (forward_id == next_goal) & terrain_mask[next_goal] & valid[next_goal]
        # Source draws a direction even when a nontrivial path later overwrites it.
        initial_direction = jnp.minimum((draws[jnp.minimum(cursor, 3)] * 4).astype(jnp.int32), 3)
        cursor += (~interacts).astype(jnp.int32)
        action = jnp.where(first_action[next_goal] >= 0, first_action[next_goal], initial_direction)
        action = jnp.where(interacts, 5, action).astype(jnp.int32)
        navigation_valid = (candidates_exist | keep) & (~random_move | (distance[next_goal] <= 10))
        return action, next_goal, cursor, navigation_valid

    @partial(jax.jit, static_argnums=(0,))
    def act_with_draws(self, state, carry, physical_player, draws):
        if draws.shape != (4,):
            raise ValueError("Provide four uniform draws for coupled source-policy parity")
        seat = jnp.asarray(physical_player, jnp.int32)
        held = state.agent_inv[seat]
        all_moves = jnp.ones((self.size,), jnp.bool_)
        cursor = jnp.int32(0)
        period, stage = carry.period, carry.stage
        reset_period = jnp.bool_(False)
        if self.script_name == "place_onion_and_deliver_soup":
            distance, _ = self._bfs(state, seat, all_moves)
            reachable = distance != -1
            free_pot = jnp.any(self._valid(state, seat, self.terrain["P"], 3) & reachable)
            cooking_pot = jnp.any(self._valid(state, seat, self.terrain["P"], 2) & reachable)
            switch_soup = (period == 0) & ~free_pot
            period = jnp.where(switch_soup, 1, period)
            switch_onion = (period == 1) & (held != 9) & ~cooking_pot
            period = jnp.where(switch_onion, 0, period)
            reset_period = switch_soup | switch_onion
            stage = jnp.where(reset_period, 0, stage)
        finished = (held == 1) & jnp.where(period == 1, stage == 2, stage == 1)
        selected_period = self._period(draws[0])
        period = jnp.where(finished, selected_period, period)
        cursor += finished.astype(jnp.int32)  # np.random.choice, also for singleton periods
        stage = jnp.where(finished, 0, stage)
        reset_period |= finished
        put_goal = jnp.where(reset_period, -1, carry.put_goal)
        object_goal = jnp.where(reset_period, -1, carry.object_goal)
        random_goal = jnp.where(reset_period, -1, carry.random_goal)

        transition = (((period != 1) & (stage == 0) & (held == 3)) |
                      ((period == 1) & (stage < 2) & (held == 9)) |
                      ((period == 1) & (stage == 0) & (held == 5)))
        next_stage = jnp.where(period != 1, 1, jnp.where(held == 9, 2, 1))
        stage = jnp.where(transition, next_stage, stage)
        put_goal = jnp.where(transition, -1, put_goal)
        object_goal = jnp.where(transition, -1, object_goal)
        random_goal = jnp.where(transition, -1, random_goal)

        pickup = stage == 0
        wrong_held = pickup & (held != 1)
        pickup_empty = pickup & (held == 1)
        move_randomly = (~pickup) & (held == 1)
        all_terrain = self.terrain["X"] | self.terrain["O"] | self.terrain["P"] | self.terrain["D"] | self.terrain["S"]
        pickup_onion = jnp.where(period == 2, self.terrain["O"], self.terrain["O"] | self.terrain["X"])
        pickup_terrain = jnp.where(period == 1, all_terrain, pickup_onion)
        put_terrain = jnp.where(period == 2, self.terrain["X"],
                               jnp.where((period == 1) & (stage == 2), self.terrain["S"], self.terrain["P"]))
        terrain = jnp.where(pickup_empty, pickup_terrain, jnp.where(wrong_held, all_terrain, put_terrain))
        kind = jnp.where(pickup_empty, jnp.where(period == 1, 1, 0),
                         jnp.where((period == 1) & (stage == 1), 2, 4))
        valid = self._valid(state, seat, terrain, kind)
        middle_put = (period == 2) & (stage == 1)
        valid &= jnp.where(middle_put, self.middle_positions, all_moves)
        move_mask = jnp.where(middle_put, self.middle_movement, all_moves)
        chosen_goal = jnp.where(pickup_empty, object_goal, jnp.where(move_randomly, random_goal, put_goal))
        # Delivery uses nearest goal; all other configured periods use uniform targets.
        use_random_goal = ~((period == 1) & (stage == 2) & ~move_randomly)
        action, goal, cursor, navigation_valid = self._navigate(
            state, seat, chosen_goal, valid, terrain, move_mask, use_random_goal,
            move_randomly, draws, cursor)
        object_goal = jnp.where(pickup_empty, goal, object_goal)
        random_goal = jnp.where(move_randomly, goal, random_goal)
        put_goal = jnp.where(~pickup_empty & ~move_randomly, goal, put_goal)
        position = state.agent_pos[seat].astype(jnp.int32)
        stationary = jnp.all(position == carry.last_position)
        stuck = jnp.where(stationary, carry.stuck_count + 1, 0)
        override = stationary & (stuck >= 3)
        override_action = jnp.minimum((draws[jnp.minimum(cursor, 3)] * 4).astype(jnp.int32), 3)
        action = jnp.where(override, override_action, action)
        cursor += override.astype(jnp.int32)
        last_position = jnp.where(stationary, carry.last_position, position)
        following = ScriptCarry(period, stage, put_goal, object_goal, random_goal, last_position, stuck)
        diagnostics = dict(random_draws_consumed=cursor, navigation_valid=navigation_valid,
                           random_tape_valid=(cursor <= 4) & jnp.all((draws >= 0) & (draws < 1)),
                           period=period, stage=stage, stuck_override=override)
        return action.astype(jnp.int32), following, diagnostics

    def act(self, state, carry, physical_player, key):
        return self.act_with_draws(state, carry, physical_player, jax.random.uniform(key, (4,)))
