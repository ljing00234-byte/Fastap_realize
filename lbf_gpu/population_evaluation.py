"""Frozen cooperation evaluation plus role-owned collection-side statistics.

Quality checks reuse the existing five-condition evaluator unchanged. A second
GPU pass records side events with the same reset/action keys as trained_pair;
per-episode task outcomes must match before event features are accepted for
population selection. The event pass does not shape rewards or update policies.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from .evaluation import build_evaluator
from .inputs import policy_inputs, role_order
from .population_rewards import EVENT_NAMES, collection_side_features


def build_population_evaluator(env, agent, *, episodes_per_role=64):
    """Return ``evaluate((biased_params, adaptive_params), seed=20261213)``.

The four selection features are successful collection events attributed to
logical role 0, counted by the side from which that role performed LOAD.
The two placement means are summed, matching the existing HSP population
feature aggregation convention. A zero feature vector is retained and flagged
by the normal quality results, never silently discarded.
"""
    quality_evaluate = build_evaluator(env, agent, episodes_per_role=episodes_per_role,
                                       include_controls=True)
    batch_size = 2 * episodes_per_role
    flips = jnp.repeat(jnp.arange(2, dtype=jnp.int32), episodes_per_role).astype(jnp.bool_)

    @jax.jit
    def event_rollout(parameters, key):
        # These keys, batch ordering and split order deliberately match
        # evaluation.build_evaluator's trained_pair kernel.
        reset_key = jax.random.fold_in(key, 0)
        reset_keys = jax.random.split(reset_key, episodes_per_role)
        reset_keys = jnp.concatenate((reset_keys, reset_keys), axis=0)
        observations, states = jax.vmap(env.reset)(reset_keys)
        sampling_key = jax.random.fold_in(key, 1)

        def step(carry, _):
            states, observations, key = carry
            key, actor0_key, actor1_key, transition_key = jax.random.split(key, 4)
            role_obs, _, _ = policy_inputs(observations, flips, horizon=env.horizon,
                                           grid_size=env.config.grid_size)
            actions = []
            finite_policy = jnp.ones((batch_size,), dtype=jnp.bool_)
            for role, actor_key in enumerate((actor0_key, actor1_key)):
                logits = agent.policy(parameters[role], role_obs[:, role], available_actions=None)
                finite_policy = finite_policy & jnp.all(jnp.isfinite(logits), axis=-1)
                actions.append(jax.random.categorical(actor_key, logits).astype(jnp.int32))
            physical_actions = role_order(jnp.stack(actions, axis=1), flips)
            result = jax.vmap(env.step)(jax.random.split(transition_key, batch_size),
                                        states, physical_actions)
            physical_events = jax.vmap(collection_side_features)(states, result.state, physical_actions)
            logical_events = role_order(physical_events, flips)
            records = dict(events=logical_events, newly_eaten=result.info["newly_eaten"],
                           reward=result.team_reward, terminated=result.terminated,
                           truncated=result.truncated, invalid=result.info["invalid_actions"],
                           finite=finite_policy & jnp.isfinite(result.team_reward) &
                                  jnp.all(jnp.isfinite(logical_events), axis=(-2, -1)))
            return (result.state, result.observation, key), records

        (final, _, _), records = jax.lax.scan(step, (states, observations, sampling_key),
                                             None, length=env.horizon)
        return dict(events=records["events"].sum(axis=0),
                    # Preserve the same per-time reward records until host-side
                    # sum, avoiding a different reduction order from quality.
                    rewards=records["reward"],
                    food_counts=records["newly_eaten"].sum(axis=(0, 2)),
                    terminated=records["terminated"][-1], truncated=records["truncated"][-1],
                    final_food_counts=final.food_items.eaten.sum(axis=-1),
                    invalid=records["invalid"].any(), finite=records["finite"].all())

    def evaluate(parameters, seed=20261213):
        output = quality_evaluate(parameters, seed=seed)
        started = time.monotonic()
        device_events = event_rollout(parameters, jax.random.PRNGKey(seed))
        jax.block_until_ready(device_events)
        if any(any(device.platform != "gpu" for device in leaf.devices())
               for leaf in jax.tree.leaves(device_events)):
            raise AssertionError("Population event-pass arrays left the GPU")
        records = jax.device_get(device_events)
        if not bool(records["finite"]) or bool(records["invalid"]):
            raise AssertionError("Nonfinite event-pass output or invalid action")
        if not np.all(records["terminated"] | records["truncated"]):
            raise AssertionError("Population event-pass episodes did not end at the horizon")
        if np.any(records["events"] < 0) or not np.allclose(records["events"], np.rint(records["events"]), rtol=0, atol=0):
            raise AssertionError("Collection events must be nonnegative integer counts")
        quality = output["conditions"]["trained_pair"]["episodes"]
        np.testing.assert_array_equal(records["food_counts"], [episode["food_collected"] for episode in quality])
        np.testing.assert_array_equal(records["food_counts"], records["final_food_counts"])
        np.testing.assert_array_equal(records["terminated"], [episode["completed"] for episode in quality])
        np.testing.assert_allclose(records["rewards"].sum(axis=0),
                                   [episode["team_return"] for episode in quality], rtol=1e-6, atol=1e-7)
        role0_means = {str(placement): records["events"][
            placement*episodes_per_role:(placement+1)*episodes_per_role, 0].mean(axis=0)
            for placement in (0, 1)}
        output["events"] = dict(
            event_names=list(EVENT_NAMES),
            role0_per_placement_means={placement: values.tolist() for placement, values in role0_means.items()},
            selection_vector=(role0_means["0"] + role0_means["1"]).tolist(),
            total_events_by_role_and_side=records["events"].sum(axis=0).astype(np.int64).tolist(),
            episodes_per_placement=episodes_per_role,
            per_episode_role_event_counts=records["events"].astype(np.int64).tolist(),
            all_arrays_on_gpu=True, eventpass_matches_quality=True,
            selection_feature_definition="sum of two physical-placement means for logical role 0",
            attribution="side of each agent during its successful LOAD; not ownership of the pair score",
            seconds_including_first_compile=time.monotonic()-started)
        return output

    return evaluate
