"""GPU-only functional evaluation of independent HSP policy exports.

No trainer or optimizer is imported. Scores are the shared environment reward
counted once. Role-specific event counts describe a biased partner's function;
neither absence of personal deliveries nor stationary actions alone imply an
invalid partner. Fixed-layout greedy episodes are repeated diagnostics, not
independent evidence of generalization.
"""
from __future__ import annotations

from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from .rewards import EVENT_NAMES


ACTION_NAMES = ("north", "south", "east", "west", "stay", "interact")
LEARNED, RANDOM, STAY = 0, 1, 2


class PairEvaluator:
    """Reusable compiled evaluator; inject two inference agents and a GPU game."""

    def __init__(self, agents, environment=None):
        if jax.default_backend() != "gpu":
            raise RuntimeError("HSP evaluation requires GPU")
        if environment is None:
            from .environment import HSPEnvironment
            environment = HSPEnvironment()
        if len(agents) != 2:
            raise ValueError("Expected two independently parameterized agents")
        self.agents, self.env = tuple(agents), environment
        for agent in self.agents:
            if tuple(agent.observation_shape) != tuple(self.env.obs_shape) or agent.action_dim != 6:
                raise ValueError("Policy observation/action shape does not match Overcooked")
        self._batch = jax.jit(jax.vmap(self._episode, in_axes=(None, 0, 0, None, None)))

    def _episode(self, parameters, key, role_flip, controls, deterministic):
        key, reset_key = jax.random.split(key)
        observations, state = self.env.reset(reset_key)
        order = jnp.stack([role_flip.astype(jnp.int32), 1-role_flip.astype(jnp.int32)])

        def step(carry, _):
            observations, state, key, stay_run, max_stay, stationary_run, max_stationary = carry
            key, key0, key1, environment_key = jax.random.split(key, 4)
            role_observations = observations[order]
            chosen, finite = [], jnp.bool_(True)
            for role, rng in enumerate((key0, key1)):
                logits = self.agents[role].policy(parameters[role], role_observations[role])
                if logits.shape != (6,):
                    raise ValueError("Independent policy must produce six action logits")
                sample_key, random_key = jax.random.split(rng)
                sampled = jax.random.categorical(sample_key, logits).astype(jnp.int32)
                learned = jnp.where(deterministic, jnp.argmax(logits).astype(jnp.int32), sampled)
                random_action = jax.random.randint(random_key, (), 0, 6)
                action = jnp.where(controls[role] == RANDOM, random_action,
                                   jnp.where(controls[role] == STAY, jnp.int32(4), learned))
                chosen.append(action)
                finite = finite & jnp.all(jnp.isfinite(logits))
            actions = jnp.stack(chosen)
            before_positions = state.agent_pos[order]
            before_inventory = state.agent_inv[order]
            following_obs, following_state, reward, done, info = self.env.step(
                environment_key, state, actions[order])
            features = info["features"][order]
            # The adapter resets on the terminal transition. Do not count its
            # teleport to initial positions as movement, blocking or immobility.
            moved = jnp.any(following_state.agent_pos[order] != before_positions, axis=-1) & ~done
            blocked_move = (actions < 4) & ~moved & ~done
            stay_run = jnp.where(actions == 4, stay_run + 1, 0)
            max_stay = jnp.maximum(max_stay, stay_run)
            stationary_run = jnp.where(~moved & ~done, stationary_run + 1, 0)
            max_stationary = jnp.maximum(max_stationary, stationary_run)
            finite = finite & jnp.all(jnp.isfinite(following_obs)) & jnp.isfinite(reward) & jnp.all(jnp.isfinite(features))
            trace = dict(task_reward=reward, features=features, actions=actions,
                         positions=before_positions, inventory=before_inventory,
                         moved=moved, blocked_move=blocked_move, done=done, finite=finite)
            return (following_obs, following_state, key, stay_run, max_stay,
                    stationary_run, max_stationary), trace

        zero = jnp.zeros((2,), jnp.int32)
        final, trace = jax.lax.scan(step, (observations, state, key, zero, zero, zero, zero),
                                    None, length=self.env.horizon)
        result = dict(task_return=trace["task_reward"].sum(),
                      events=trace["features"].sum(axis=0),
                      action_counts=jax.nn.one_hot(trace["actions"], 6).sum(axis=0),
                      movement_count=trace["moved"].sum(axis=0),
                      blocked_move_count=trace["blocked_move"].sum(axis=0),
                      max_stay_run=final[4], max_stationary_run=final[6],
                      complete_episode=(trace["done"].sum() == 1) & trace["done"][-1],
                      finite=trace["finite"].all())
        return result, trace

    def batch(self, parameters, keys, role_flips, controls=(LEARNED, LEARNED), deterministic=False):
        if jax.default_backend() != "gpu":
            raise RuntimeError("HSP evaluation must run through the monitored GPU 2 launcher")
        if len(parameters) != 2 or len(controls) != 2 or any(int(x) not in (LEARNED, RANDOM, STAY) for x in controls):
            raise ValueError("Expected two parameter trees and valid controls")
        return self._batch(tuple(parameters), keys, role_flips,
                           jnp.asarray(controls, jnp.int32), jnp.asarray(deterministic))


def _summarize(results):
    returns = results["task_return"]
    summary = dict(episodes=int(len(returns)), task_return_mean=float(returns.mean()),
                   task_return_std=float(returns.std()), task_returns=returns.tolist(),
                   delivery_success_rate=float((returns >= 20).mean()),
                   successful_episodes=int((returns >= 20).sum()),
                   soups_per_episode_mean=float((returns / 20).mean()),
                   all_complete_episodes=bool(results["complete_episode"].all()),
                   all_finite=bool(results["finite"].all()), roles=[])
    for role in range(2):
        actions = results["action_counts"][:, role].sum(axis=0)
        summary["roles"].append(dict(
            logical_role=role,
            event_counts_per_episode=dict(zip(EVENT_NAMES, results["events"][:, role].mean(axis=0).tolist())),
            action_fraction=dict(zip(ACTION_NAMES, (actions / actions.sum()).tolist())),
            movement_count_per_episode=float(results["movement_count"][:, role].mean()),
            blocked_move_count_per_episode=float(results["blocked_move_count"][:, role].mean()),
            longest_stay_run_max=int(results["max_stay_run"][:, role].max()),
            longest_stationary_run_max=int(results["max_stationary_run"][:, role].max()),
        ))
    return summary


def _compact_trace(trace):
    event_indices = np.argwhere(trace["features"] != 0)
    return dict(positions_before=trace["positions"].tolist(), inventory_before=trace["inventory"].tolist(),
                actions=trace["actions"].tolist(), task_rewards=trace["task_reward"].tolist(),
                events=[dict(step=int(t), role=int(r), event=EVENT_NAMES[int(e)],
                             count=float(trace["features"][t, r, e])) for t, r, e in event_indices])


def evaluate_policies(agents, parameters, *, seed=0, episodes_per_placement=8,
                      chunk_size=4, include_controls=True, include_trajectories=True, environment=None):
    """Evaluate in-memory inference parameters, with no training dependency.

    Conditions and physical-role placements remain separate in the report.
    Random/STAY ablations replace role 0 to test its contribution to role 1's
    task success. Every condition uses the same seed stream for reproducibility.
    """
    if isinstance(episodes_per_placement, bool) or not isinstance(episodes_per_placement, int) or episodes_per_placement < 1:
        raise ValueError("episodes_per_placement must be a positive integer")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    evaluator = PairEvaluator(agents, environment)
    if jax.default_backend() != "gpu":
        raise RuntimeError("HSP evaluation requires GPU")
    started = time.monotonic()
    conditions = [("learned_stochastic", (LEARNED, LEARNED), False),
                  ("learned_greedy", (LEARNED, LEARNED), True)]
    if include_controls:
        conditions += [("role0_random", (RANDOM, LEARNED), False),
                       ("role0_stay", (STAY, LEARNED), False)]
    # Keep one compiled batch size even if the final batch contains padding.
    chunk_size = min(chunk_size, episodes_per_placement)
    report = dict(seed=int(seed), horizon=evaluator.env.horizon,
                  episodes_per_placement=episodes_per_placement, conditions={},
                  shared_reward_counted_once=True, event_order=list(EVENT_NAMES),
                  movement_excludes_terminal_reset=True, gpu_array_leaves_checked=0,
                  all_arrays_on_gpu=True, generalization_verified=False,
                  interpretation=[
                      "The two learned policies were trained together; this tests their pair, not unseen-partner generalization.",
                      "Role 0 can be a biased specialist. Absence of personal deliveries or stationary actions alone does not imply invalidity.",
                      "Greedy episodes in a fixed deterministic layout are repeated diagnostics, not independent trials.",
                      "Movement/blocking excludes the terminal step because the game adapter auto-resets.",
                  ])
    for name, controls, deterministic in conditions:
        entry = dict(deterministic=deterministic, role_controls=list(controls), placements={})
        for flip in (False, True):
            placement_key = jax.random.fold_in(jax.random.PRNGKey(seed), int(flip))
            blocks, example, failed_example = [], None, None
            for begin in range(0, episodes_per_placement, chunk_size):
                episode_ids = jnp.arange(begin, begin + chunk_size, dtype=jnp.uint32)
                keys = jax.vmap(lambda i: jax.random.fold_in(placement_key, i))(episode_ids)
                data, trace = evaluator.batch(parameters, keys, jnp.full((chunk_size,), flip), controls, deterministic)
                jax.block_until_ready((data, trace))
                leaves = [x for x in jax.tree.leaves((data, trace)) if isinstance(x, jax.Array)]
                if not leaves or any(device.platform != "gpu" for leaf in leaves for device in leaf.devices()):
                    raise AssertionError("Evaluation returned non-GPU arrays")
                report["gpu_array_leaves_checked"] += len(leaves)
                remaining = min(chunk_size, episodes_per_placement - begin)
                host = jax.device_get(data)
                blocks.append({key: np.asarray(value)[:remaining] for key, value in host.items()})
                host_trace = None
                if include_trajectories and example is None:
                    host_trace = jax.device_get(trace)
                    example = _compact_trace(jax.tree.map(lambda x: np.asarray(x[0]), host_trace))
                if name.startswith("learned_") and failed_example is None:
                    failures = np.flatnonzero(np.asarray(host["task_return"])[:remaining] == 0)
                    if len(failures):
                        local_index = int(failures[0])
                        failed_example = dict(episode_index=begin + local_index, task_return=0.0)
                        if include_trajectories:
                            if host_trace is None:
                                host_trace = jax.device_get(trace)
                            failed_example["trace"] = _compact_trace(jax.tree.map(
                                lambda x: np.asarray(x[local_index]), host_trace))
            results = {key: np.concatenate([part[key] for part in blocks]) for key in blocks[0]}
            summary = _summarize(results)
            if not summary["all_complete_episodes"] or not summary["all_finite"]:
                raise AssertionError("Evaluation episode failed finite/horizon checks")
            # Event delivery totals are another independent accounting channel.
            np.testing.assert_allclose(results["events"][:, :, 11].sum(axis=1) * 20,
                                       results["task_return"], rtol=0, atol=0)
            summary["role0_physical_player"] = int(flip)
            if name.startswith("learned_"):
                summary["first_failed_episode"] = failed_example
            if example is not None:
                summary["example_episode"] = example
            entry["placements"][f"role0_player{int(flip)}"] = summary
        report["conditions"][name] = entry
    report["seconds"] = time.monotonic() - started
    report["evaluated_episodes"] = len(conditions) * 2 * episodes_per_placement
    report["evaluated_environment_steps"] = report["evaluated_episodes"] * evaluator.env.horizon
    return report


def evaluate_pair(export_paths, *, seed=0, episodes_per_placement=8, chunk_size=4,
                  include_controls=True, include_trajectories=True):
    """Load two model exports independently and return a JSON-serializable report."""
    from .checkpoints import load_agent
    if jax.default_backend() != "gpu":
        raise RuntimeError("HSP evaluation requires GPU")
    if len(export_paths) != 2:
        raise ValueError("Provide role_0 and role_1 export paths in role order")
    loaded = [load_agent(Path(path)) for path in export_paths]
    for role, (_, _, metadata) in enumerate(loaded):
        if metadata["role"] != role:
            raise ValueError("Export role does not match its place in the pair")
    report = evaluate_policies([item[0] for item in loaded], [item[1] for item in loaded],
                               seed=seed, episodes_per_placement=episodes_per_placement,
                               chunk_size=chunk_size, include_controls=include_controls,
                               include_trajectories=include_trajectories)
    report["exports"] = [dict(path=str(Path(path).resolve()), role=role,
                              hidden_weights=loaded[role][2]["hidden_weights"],
                              payload_sha256=loaded[role][2]["payload_sha256"],
                              provenance=loaded[role][2]["provenance"])
                         for role, path in enumerate(export_paths)]
    return report
