"""Host-side canonicalization for an explicitly authorized offline parity audit.

This module is never used by training. CPU reference execution is confined to
the replay command; the production environment remains on GPU. Native 20- and
26-channel observations differ; semantic projection is an audit transformation,
not a replacement of the inputs used by existing models.
"""
from __future__ import annotations


DIRECTIONS = ((0, -1), (0, 1), (1, 0), (-1, 0))
OBJECT_IDS = {1: None, 3: "onion", 5: "dish", 9: "soup"}
EVENT_NAMES = ("put_onion_on_X", "put_dish_on_X", "put_soup_on_X",
               "pickup_onion_from_X", "pickup_onion_from_O", "pickup_dish_from_X",
               "pickup_dish_from_D", "pickup_soup_from_X", "USEFUL_DISH_PICKUP",
               "SOUP_PICKUP", "PLACEMENT_IN_POT", "delivery", "stay")


def validate_actions(values):
    if not isinstance(values, list) or not values:
        raise ValueError("Action trace must be a nonempty list of physical-player action pairs")
    for row in values:
        if not isinstance(row, list) or len(row) != 2 or any(type(x) is not int or not 0 <= x < 6 for x in row):
            raise ValueError("Each joint action must contain two integer action IDs in 0..5")
    return values


def canonical_cpu(state):
    def obj(value):
        if value is None:
            return None
        return dict(name=value.name, state=list(value.state) if value.state is not None else None)
    return dict(time=int(state.timestep),
                players=[dict(position=list(p.position), orientation=list(p.orientation),
                              held=obj(p.held_object)) for p in state.players],
                objects=[dict(position=list(position), **obj(value))
                         for position, value in sorted(state.objects.items())])


def canonical_gpu(state, rows):
    """Accept a device_get state; inspect no hidden policy/training information."""
    import numpy as np
    positions, inventory, directions = map(np.asarray, (state.agent_pos, state.agent_inv, state.agent_dir_idx))
    maze = np.asarray(state.maze_map)
    padding = (maze.shape[0] - len(rows)) // 2
    objects = []
    def obj(index):
        if int(index) not in OBJECT_IDS:
            raise ValueError(f"Unsupported held/counter object ID: {index}")
        name = OBJECT_IDS[int(index)]
        return None if name is None else dict(name=name, state=["onion", 3, 20] if name == "soup" else None)
    for y, row in enumerate(rows):
        for x, terrain in enumerate(row):
            kind, _, timer = (int(z) for z in maze[y + padding, x + padding])
            if terrain == "P" and timer < 23:
                objects.append(dict(position=[x, y], name="soup",
                                    state=["onion", min(3, 23 - timer), max(0, 20 - timer)]))
            elif terrain == "X" and kind in (3, 5, 9):
                objects.append(dict(position=[x, y], **obj(kind)))
    return dict(time=int(state.time),
                players=[dict(position=[int(x) for x in positions[i]],
                              orientation=list(DIRECTIONS[int(directions[i])]), held=obj(inventory[i]))
                         for i in range(2)],
                objects=sorted(objects, key=lambda x: x["position"]))


def project_gpu_observation_to_cpu(observations, rows):
    """Audit-only 26-channel HWC -> 20-channel WHC semantic projection.

    The CPU counter-location channel remains one for occupied counters, while
    native JaxMARL's wall channel does not. Cooking clocks count in opposite
    directions. These corrections are intentional and never fed to training.
    This semantic projection preserves objects represented by the GPU input.
    It deliberately does not reproduce the pinned CPU all_objects_by_type
    dict.update behavior that hides unowned objects of a held object's type.
    """
    import numpy as np
    source = np.asarray(observations)
    expected = (2, len(rows), len(rows[0]), 26)
    if source.shape != expected:
        raise ValueError(f"Expected GPU observations {expected}, got {source.shape}")
    target = np.zeros((*source.shape[:-1], 20), dtype=source.dtype)
    target[..., :10] = source[..., :10]
    target[..., 10] = source[..., 10]
    target[..., 11] = np.asarray([[c == "X" for c in row] for row in rows])
    target[..., 12] = source[..., 12]
    target[..., 13] = source[..., 14]
    target[..., 14] = source[..., 15]
    pot = source[..., 10]
    target[..., 15] = source[..., 16] + source[..., 18] * pot
    # Native channel 16 can be three just before cooking starts (status=20),
    # while channel 18 becomes three only after the countdown begins.
    target[..., 16] = (source[..., 18] == 3) * (20 - source[..., 20]) * pot
    target[..., 17] = source[..., 21] * (1 - pot)
    target[..., 18] = source[..., 22]
    target[..., 19] = source[..., 23]
    return target.transpose((0, 2, 1, 3))


def observation_differences(projected, reference, *, limit=24):
    """Describe observation differences separately from transition failures."""
    import numpy as np
    projected, reference = np.asarray(projected), np.asarray(reference)
    if projected.shape != reference.shape:
        return dict(shape_mismatch=True, projected_shape=list(projected.shape),
                    reference_shape=list(reference.shape), differing_elements=None, examples=[])
    locations = np.argwhere(projected != reference)
    names = ("primary_player", "other_player", "primary_north", "primary_south", "primary_east",
             "primary_west", "other_north", "other_south", "other_east", "other_west",
             "pot_location", "counter_location", "onion_dispenser", "dish_dispenser", "serving_location",
             "onions_in_pot", "elapsed_cooking_time", "soup_location", "dish_location", "onion_location")
    examples = []
    for location in locations[:limit]:
        role, x, y, channel = [int(v) for v in location]
        index = tuple(location)
        examples.append(dict(observation_player=role, x=x, y=y, channel=channel, feature=names[channel],
                             projected_gpu_value=float(projected[index]), cpu_reference_value=float(reference[index])))
    return dict(shape_mismatch=False, differing_elements=len(locations), examples=examples)


def cpu_features(infos, actions):
    return [[int(infos["shaped_info_by_agent"][i].get(name, 0)) if name != "stay"
             else int(actions[i] == 4) for name in EVENT_NAMES] for i in range(2)]
