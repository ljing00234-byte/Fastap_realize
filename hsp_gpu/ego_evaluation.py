"""GPU-only evaluation of recurrent ego against its frozen training partners.

Logical role 0 is the selected biased teammate; logical role 1 is ego. Neither
critic, optimizer nor trainer is used. Recurrent actor carry starts at zero in
every episode and is advanced at every environment step. These measurements
test training-partner performance, not held-out partner generalization.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from .evaluation import _compact_trace, _summarize
from .rewards import EVENT_NAMES


class RecurrentEgoEvaluator:
    def __init__(self, ego_agent, partner_agent, environment=None):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Ego evaluation requires monitored GPU execution")
        if environment is None:
            from .environment import HSPEnvironment
            environment = HSPEnvironment()
        self.ego, self.partner, self.env = ego_agent, partner_agent, environment
        for agent in (ego_agent, partner_agent):
            if tuple(agent.observation_shape) != tuple(self.env.obs_shape) or agent.action_dim != 6:
                raise ValueError("Agent does not match the game observation/action shape")
        self._batch = jax.jit(jax.vmap(self._episode, in_axes=(None, None, 0, 0)))

    def _episode(self, ego_actor, partner_actor, key, role_flip):
        key, reset_key = jax.random.split(key)
        observations, state = self.env.reset(reset_key)
        order = jnp.stack([role_flip.astype(jnp.int32), 1 - role_flip.astype(jnp.int32)])
        ego_h = self.ego.initial_carry(())[0]

        def step(carry, _):
            observations, state, key, ego_h, stay_run, max_stay, stationary_run, max_stationary = carry
            key, partner_key, ego_key, environment_key = jax.random.split(key, 4)
            role_observations = observations[order]
            partner_logits = self.partner.policy({"actor": partner_actor}, role_observations[0])
            ego_logits, next_h = self.ego.policy({"actor": ego_actor}, role_observations[1], ego_h,
                                                 jnp.float32(1))
            if partner_logits.shape != (6,) or ego_logits.shape != (6,):
                raise ValueError("Both actors must produce six action logits")
            actions = jnp.stack((jax.random.categorical(partner_key, partner_logits),
                                 jax.random.categorical(ego_key, ego_logits))).astype(jnp.int32)
            before_positions, before_inventory = state.agent_pos[order], state.agent_inv[order]
            following_obs, following_state, reward, done, info = self.env.step(
                environment_key, state, actions[order])
            features = info["features"][order]
            moved = jnp.any(following_state.agent_pos[order] != before_positions, axis=-1) & ~done
            blocked_move = (actions < 4) & ~moved & ~done
            stay_run = jnp.where(actions == 4, stay_run + 1, 0)
            max_stay = jnp.maximum(max_stay, stay_run)
            stationary_run = jnp.where(~moved & ~done, stationary_run + 1, 0)
            max_stationary = jnp.maximum(max_stationary, stationary_run)
            finite = (jnp.all(jnp.isfinite(partner_logits)) & jnp.all(jnp.isfinite(ego_logits)) &
                      jnp.all(jnp.isfinite(next_h)) & jnp.all(jnp.isfinite(following_obs)) &
                      jnp.isfinite(reward) & jnp.all(jnp.isfinite(features)))
            next_h = jnp.where(done, jnp.zeros_like(next_h), next_h)
            trace = dict(task_reward=reward, features=features, actions=actions,
                         positions=before_positions, inventory=before_inventory,
                         moved=moved, blocked_move=blocked_move, done=done, finite=finite)
            return (following_obs, following_state, key, next_h, stay_run, max_stay,
                    stationary_run, max_stationary), trace

        zero = jnp.zeros((2,), jnp.int32)
        final, trace = jax.lax.scan(step, (observations, state, key, ego_h, zero, zero, zero, zero),
                                    None, length=self.env.horizon)
        result = dict(task_return=trace["task_reward"].sum(), events=trace["features"].sum(axis=0),
                      action_counts=jax.nn.one_hot(trace["actions"], 6).sum(axis=0),
                      movement_count=trace["moved"].sum(axis=0),
                      blocked_move_count=trace["blocked_move"].sum(axis=0),
                      max_stay_run=final[5], max_stationary_run=final[7],
                      complete_episode=(trace["done"].sum() == 1) & trace["done"][-1],
                      finite=trace["finite"].all())
        return result, trace

    def batch(self, ego_actor, partner_actor, keys, role_flips):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Ego evaluation requires GPU")
        return self._batch(ego_actor, partner_actor, keys, role_flips)


def evaluate_ego(ego_agent, ego_params, partner_agent, partner_actor_params, partner_seeds,
                 *, seed=10001, episodes_per_placement=32, chunk_size=4, evaluator=None):
    """Evaluate a recurrent ego with a stacked actor-only frozen partner tree.

    ``partner_actor_params`` leaves have leading dimension K. The same
    fold_in(fold_in(PRNGKey(seed), placement), episode_id) keys are used for
    every partner and future checkpoint evaluation. Shared policy/RNG reuse
    does not create independent training-seed replications.
    """
    if type(episodes_per_placement) is not int or episodes_per_placement < 1:
        raise ValueError("episodes_per_placement must be a positive integer")
    if type(chunk_size) is not int or not 1 <= chunk_size <= 4:
        raise ValueError("chunk_size must be 1..4 to preserve the evaluation memory budget")
    partner_seeds = [int(value) for value in partner_seeds]
    if not partner_seeds or len(set(partner_seeds)) != len(partner_seeds):
        raise ValueError("Provide unique partner seeds in pool order")
    leaves = jax.tree.leaves(partner_actor_params)
    if not leaves or any(value.shape[0] != len(partner_seeds) for value in leaves):
        raise ValueError("Partner actor tree must be stacked in partner_seeds order")
    if evaluator is None:
        evaluator = RecurrentEgoEvaluator(ego_agent, partner_agent)
    elif evaluator.ego is not ego_agent or evaluator.partner is not partner_agent:
        raise ValueError("A reusable evaluator must own these exact agent instances")
    started = time.monotonic()
    chunk_size = min(chunk_size, episodes_per_placement)
    report = dict(format="hsp-gpu-recurrent-ego-evaluation-v1", seed=int(seed),
                  horizon=evaluator.env.horizon, episodes_per_placement=episodes_per_placement,
                  partner_seeds=partner_seeds, partners=[], logical_roles={"0": "frozen_partner", "1": "ego"},
                  deterministic=False, event_order=list(EVENT_NAMES),
                  shared_reward_counted_once=True, actor_only_inference=True,
                  recurrent_carry_reset_each_episode=True, movement_excludes_terminal_reset=True,
                  gpu_array_leaves_checked=0, all_arrays_on_gpu=True,
                  generalization_verified=False,
                  interpretation="Training-partner evaluation of a recurrent ego. This is not a held-out partner "
                                 "generalization test, a verified best response, or proof of convergence.")
    all_returns = []
    for index, partner_seed in enumerate(partner_seeds):
        actor = jax.tree.map(lambda value: value[index], partner_actor_params)
        partner_report = dict(seed=partner_seed, placements={})
        partner_returns = []
        for flip in (False, True):
            placement_key = jax.random.fold_in(jax.random.PRNGKey(seed), int(flip))
            blocks, first_failure = [], None
            for begin in range(0, episodes_per_placement, chunk_size):
                episode_ids = jnp.arange(begin, begin + chunk_size, dtype=jnp.uint32)
                keys = jax.vmap(lambda i: jax.random.fold_in(placement_key, i))(episode_ids)
                data, trace = evaluator.batch(ego_params["actor"], actor, keys,
                                             jnp.full((chunk_size,), flip))
                jax.block_until_ready((data, trace))
                arrays = [value for value in jax.tree.leaves((data, trace)) if isinstance(value, jax.Array)]
                if not arrays or any(device.platform != "gpu" for value in arrays for device in value.devices()):
                    raise AssertionError("Evaluation returned non-GPU arrays")
                report["gpu_array_leaves_checked"] += len(arrays)
                count = min(chunk_size, episodes_per_placement - begin)
                host = {name: np.asarray(value)[:count] for name, value in jax.device_get(data).items()}
                blocks.append(host)
                if first_failure is None:
                    failures = np.flatnonzero(host["task_return"] == 0)
                    if failures.size:
                        local = int(failures[0])
                        selected_trace = jax.device_get(jax.tree.map(lambda value: value[local], trace))
                        first_failure = dict(episode_index=begin + local, task_return=0.0,
                                             trace=_compact_trace(selected_trace))
            results = {name: np.concatenate([part[name] for part in blocks]) for name in blocks[0]}
            if not all(np.isfinite(value).all() for value in results.values()):
                raise AssertionError("Nonfinite ego evaluation diagnostics")
            summary = _summarize(results)
            if not summary["all_complete_episodes"] or not summary["all_finite"]:
                raise AssertionError("Ego evaluation failed completion/finite checks")
            np.testing.assert_array_equal(results["events"][:, :, 11].sum(axis=1) * 20,
                                          results["task_return"])
            np.testing.assert_array_equal(results["action_counts"].sum(axis=-1),
                                          np.full((episodes_per_placement, 2), evaluator.env.horizon))
            summary.update(role0_physical_player=int(flip), ego_physical_player=1 - int(flip),
                           first_failed_episode=first_failure)
            partner_report["placements"][f"role0_player{int(flip)}"] = summary
            partner_returns.extend(summary["task_returns"])
        partner_report.update(task_return_mean=float(np.mean(partner_returns)),
                              delivery_success_rate=float(np.mean(np.asarray(partner_returns) >= 20)),
                              successful_episodes=int((np.asarray(partner_returns) >= 20).sum()),
                              episodes=len(partner_returns))
        report["partners"].append(partner_report)
        all_returns.extend(partner_returns)
    report.update(seconds=time.monotonic() - started, evaluated_episodes=len(all_returns),
                  evaluated_environment_steps=len(all_returns) * evaluator.env.horizon,
                  task_return_mean=float(np.mean(all_returns)),
                  successful_episodes=int((np.asarray(all_returns) >= 20).sum()),
                  delivery_success_rate=float(np.mean(np.asarray(all_returns) >= 20)))
    return report
