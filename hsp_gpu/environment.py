"""GPU Counter Circuit adapter with the author's HSP S1 event definitions.

The game transition engine is JaxMARL. This adapter fixes initial orientation,
extracts interaction events in physical-player order, and computes HSP shaping
from those events. It does not claim complete CPU/JAX transition equivalence.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from jaxmarl.environments.overcooked import Overcooked
from jaxmarl.environments.overcooked.common import DIR_TO_VEC, OBJECT_TO_INDEX

from .layouts import read_layout
from .rewards import dense_rewards


class HSPEnvironment:
    """Two-player environment, independent of hidden weights and neural agents."""

    action_dim = 6
    num_agents = 2

    def __init__(self, horizon=400):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        spec, rows, layout = read_layout()
        self.horizon = horizon
        self.layout_rows = tuple(rows)
        self.obs_shape = (layout["height"], layout["width"], 26)
        self.layout = FrozenDict({name: jnp.asarray(value, dtype=jnp.uint32)
                                  if isinstance(value, list) else value
                                  for name, value in layout.items()})
        self.base = Overcooked(layout=self.layout, random_reset=False, max_steps=horizon)
        self._counter_mask = jnp.asarray([[symbol == "X" for symbol in row] for row in rows])
        self.protocol = {
            "layout": "random3", "horizon": horizon, "random_start": False,
            "initial_orientation": "north", "task_constants": {
                key: spec[key] for key in ("cook_time", "num_items_for_soup", "delivery_reward")},
            "engine": "JaxMARL Overcooked 0.0.7",
            "full_transition_parity_verified": False,
        }

    def _obs(self, state):
        obs = self.base.get_obs(state)
        return jnp.stack([obs[name] for name in self.base.agents]).astype(jnp.float32)

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        _, state = self.base.reset(key)
        directions = jnp.zeros((2,), dtype=jnp.int32)
        padding = (state.maze_map.shape[0] - state.wall_map.shape[0]) // 2
        maze_map = state.maze_map.at[state.agent_pos[:, 1] + padding,
                                     state.agent_pos[:, 0] + padding, 2].set(0)
        state = state.replace(agent_dir_idx=directions, agent_dir=DIR_TO_VEC[directions], maze_map=maze_map)
        return self._obs(state), state

    def _interaction_features(self, state, actions):
        """Reconstruct events using sequential interactions, before auto-reset.

        HSP takes its nonempty-pot count once before either player interacts.
        Held plates and counter objects, however, include player 0's changes
        when player 1 acts. This matters for same-step handoffs and plate pickup.
        Only object-channel plate IDs are counted, never color-channel values.
        """
        padding = (state.maze_map.shape[0] - state.wall_map.shape[0]) // 2
        forward = state.agent_pos.astype(jnp.int32) + state.agent_dir
        maze_map, inventory = state.maze_map, state.agent_inv
        pot_status = maze_map[state.pot_pos[:, 1] + padding, state.pot_pos[:, 0] + padding, 2]
        nearly_ready_count = jnp.sum(pot_status != 23)
        empty, onion, plate, soup = [OBJECT_TO_INDEX[name] for name in ("empty", "onion", "plate", "dish")]
        rows = []
        for player in range(2):
            x, y = forward[player]
            target = maze_map[y + padding, x + padding, 0]
            held = inventory[player]
            interacts = actions[player] == 5
            candidate_map, candidate_inventory, _, _ = self.base.process_interact(
                maze_map, state.wall_map, forward, inventory, player)
            current_inventory = jnp.where(interacts, candidate_inventory, held)
            pickup = interacts & (held == empty)
            drop = interacts & (current_inventory == empty)
            counter = self._counter_mask[y, x]
            dispenser_plate = target == OBJECT_TO_INDEX["plate_pile"]
            # Count before this player's pickup; prior player's changes are kept.
            held_plates = jnp.sum(inventory == plate)
            counter_objects = maze_map[padding:padding + self.base.height,
                                       padding:padding + self.base.width, 0]
            counter_has_plate = jnp.any(self._counter_mask & (counter_objects == plate))
            useful_plate = pickup & dispenser_plate & (current_inventory == plate) & \
                (nearly_ready_count > held_plates) & ~counter_has_plate
            row = jnp.stack((
                counter & drop & (held == onion),
                counter & drop & (held == plate),
                counter & drop & (held == soup),
                counter & pickup & (current_inventory == onion),
                (target == OBJECT_TO_INDEX["onion_pile"]) & pickup & (current_inventory == onion),
                counter & pickup & (current_inventory == plate),
                dispenser_plate & pickup & (current_inventory == plate),
                counter & pickup & (current_inventory == soup),
                useful_plate,
                (target == OBJECT_TO_INDEX["pot"]) & interacts & (held == plate) & (current_inventory == soup),
                (target == OBJECT_TO_INDEX["pot"]) & drop & (held == onion),
                (target == OBJECT_TO_INDEX["goal"]) & drop & (held == soup),
                actions[player] == 4,
            )).astype(jnp.float32)
            rows.append(row)
            maze_map = jnp.where(interacts, candidate_map, maze_map)
            inventory = inventory.at[player].set(current_inventory)
        return jnp.stack(rows)

    @partial(jax.jit, static_argnums=(0,))
    def step(self, key, state, actions):
        actions = jnp.asarray(actions, dtype=jnp.int32)
        transition_key, reset_key = jax.random.split(key)
        features = self._interaction_features(state, actions)
        _, next_state, rewards, dones, _ = self.base.step_env(
            transition_key, state, {name: actions[index] for index, name in enumerate(self.base.agents)})
        done = dones["__all__"]
        terminal_obs = self._obs(next_state)
        obs, following = jax.lax.cond(done, lambda _: self.reset(reset_key),
                                     lambda _: (terminal_obs, next_state), operand=None)
        info = {"features": features, "dense_reward": dense_rewards(features)}
        return obs, following, rewards["agent_0"], done, info
