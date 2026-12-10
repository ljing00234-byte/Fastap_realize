"""Frozen-policy cooperation checks, independent of training and hidden rewards.

Each policy pair is evaluated on the same initial boards in both physical role
placements. Replacing a policy changes the control condition, not the task or
the reset distribution. All game transitions and action sampling remain on GPU;
only the completed episode records and selected trace are converted to JSON.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from .inputs import policy_inputs, role_order


CONDITIONS = ("trained_pair", "candidate_with_noop", "candidate_with_random",
              "adaptive_with_noop", "adaptive_with_random")


def _summary(records, num_food):
    count = len(records)
    return dict(episodes=count,
                mean_food_collected=float(np.mean([r["food_collected"] for r in records])),
                food_fraction=float(np.mean([r["food_collected"] / num_food for r in records])),
                success_rate=float(np.mean([r["completed"] for r in records])),
                any_food_rate=float(np.mean([r["any_food"] for r in records])),
                mean_team_return=float(np.mean([r["team_return"] for r in records])),
                successful_episodes=sum(r["completed"] for r in records),
                collected_food_items=sum(r["food_collected"] for r in records),
                collection_events_with_both_load=sum(r["collection_events_with_both_load"] for r in records),
                invalid_actions=sum(r["invalid_actions"] for r in records))


def build_evaluator(env, agent, *, episodes_per_role=64, include_controls=True):
    """Build a reusable GPU evaluator; its result callable is ``(params, seed)``.

    ``params`` is ``(biased_parameters, adaptive_parameters)``. The supplied agent
    needs only ``policy(params, observations, available_actions=...)``; it has no
    dependency on this module. Evaluation does not update parameters and never
    uses hidden or dense reward. Reusing the callable avoids repeated tracing.
    """
    if type(episodes_per_role) is not int or episodes_per_role < 1:
        raise ValueError("episodes_per_role must be a positive integer")
    if env.num_agents != 2:
        raise ValueError("The HSP pair evaluator requires exactly two agents")
    if jax.default_backend() != "gpu":
        raise RuntimeError("Use the monitored GPU launcher; CPU evaluation is disabled")
    batch_size = 2 * episodes_per_role
    placements = jnp.repeat(jnp.arange(2, dtype=jnp.int32), episodes_per_role)
    flips = placements.astype(jnp.bool_)

    @jax.jit
    def rollout(parameters, key, condition):
        reset_key = jax.random.fold_in(key, 0)
        # The two placements also share their board IDs. They are matched trials,
        # not independent training seeds or independent partner populations.
        reset_keys = jax.random.split(reset_key, episodes_per_role)
        reset_keys = jnp.concatenate((reset_keys, reset_keys), axis=0)
        observations, states = jax.vmap(env.reset)(reset_keys)
        initial = states
        sampling_key = jax.random.fold_in(key, 1)

        def step(carry, _):
            states, observations, key = carry
            key, actor0_key, actor1_key, transition_key = jax.random.split(key, 4)
            role_obs, _, _ = policy_inputs(observations, flips, horizon=env.horizon,
                                           grid_size=env.config.grid_size)
            actions = []
            policy_finite = jnp.ones((batch_size,), dtype=jnp.bool_)
            for role, actor_key in enumerate((actor0_key, actor1_key)):
                # Match the official HSP sampling convention: boundary/collision
                # moves remain available and the native game resolves them.
                logits = agent.policy(parameters[role], role_obs[:, role], available_actions=None)
                policy_finite = policy_finite & jnp.all(jnp.isfinite(logits), axis=-1)
                learned = jax.random.categorical(actor_key, logits).astype(jnp.int32)
                random = jax.random.randint(actor_key, (batch_size,), 0, 6, dtype=jnp.int32)
                noop_condition, random_condition = ((3, 4) if role == 0 else (1, 2))
                actions.append(jnp.where(condition == noop_condition, 0,
                                        jnp.where(condition == random_condition, random, learned)))
            role_actions = jnp.stack(actions, axis=1)
            physical_actions = role_order(role_actions, flips)
            result = jax.vmap(env.step)(jax.random.split(transition_key, batch_size),
                                        states, physical_actions)
            records = dict(team_reward=result.team_reward, agent_rewards=result.agent_rewards,
                           newly_eaten=result.info["newly_eaten"], terminated=result.terminated,
                           truncated=result.truncated, invalid_actions=result.info["invalid_actions"],
                           positions=result.state.agents.position, eaten=result.state.food_items.eaten,
                           actions=physical_actions, step_count=result.state.step_count,
                           finite=policy_finite & jnp.isfinite(result.team_reward) &
                                  jnp.all(jnp.isfinite(result.agent_rewards), axis=-1) &
                                  jnp.all(jnp.isfinite(result.observation.agents_view), axis=(-2, -1)))
            return (result.state, result.observation, key), records

        (final, _, _), records = jax.lax.scan(step, (states, observations, sampling_key),
                                             None, length=env.horizon)
        return initial, final, records

    def evaluate(parameters, seed=20261211):
        if len(parameters) != 2:
            raise ValueError("Supply separate biased and adaptive policy parameters")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        output = dict(format="lbf-hsp-pair-evaluation-v1", seed=seed,
                      episodes_per_role=episodes_per_role, episodes_per_condition=batch_size,
                      conditions={}, task_config=env.config.to_dict(),
                      evaluation_policy="stochastic categorical over all six actions; frozen parameters",
                      action_mask_used=False,
                      reward="native task reward only; no hidden reward or dense shaping",
                      matching="same initial boards and random streams across conditions and role placements",
                      independent_training_repeats_inferred=False,
                      scope="pair cooperation and replacement controls; no convergence or unseen-partner generalization claim")
        for condition in range(len(CONDITIONS) if include_controls else 1):
            started = time.monotonic()
            device_output = rollout(parameters, jax.random.PRNGKey(seed), jnp.int32(condition))
            jax.block_until_ready(device_output)
            arrays = jax.tree.leaves(device_output)
            if any(any(d.platform != "gpu" for d in x.devices()) for x in arrays):
                raise AssertionError("Evaluation arrays left the GPU")
            initial, final, records = jax.device_get(device_output)
            if not records["finite"].all() or records["invalid_actions"].any():
                raise AssertionError("Nonfinite evaluation output or out-of-range action")
            counts = np.sum(records["newly_eaten"], axis=(0, 2))
            np.testing.assert_array_equal(counts, final.food_items.eaten.sum(axis=-1))
            np.testing.assert_array_equal(records["terminated"][-1], final.food_items.eaten.all(axis=-1))
            if not (records["terminated"][-1] | records["truncated"][-1]).all():
                raise AssertionError("Every frozen evaluation episode must end by the horizon")
            # One event per collected food, including simultaneous collections.
            both_load = (records["actions"] == 5).all(axis=-1)
            cooperative_events = np.sum(records["newly_eaten"] * both_load[..., None], axis=(0, 2))
            team_returns = records["team_reward"].sum(axis=0)
            agent_returns = records["agent_rewards"].sum(axis=0)
            episode_records = []
            for index in range(batch_size):
                episode_records.append(dict(board_id=index % episodes_per_role,
                    candidate_physical_agent=index // episodes_per_role,
                    initial_agent_positions=initial.agents.position[index].tolist(),
                    agent_levels=initial.agents.level[index].tolist(),
                    food_positions=initial.food_items.position[index].tolist(),
                    food_levels=initial.food_items.level[index].tolist(),
                    team_return=float(team_returns[index]), native_agent_returns=agent_returns[index].tolist(),
                    food_collected=int(counts[index]), completed=bool(records["terminated"][-1, index]),
                    any_food=bool(counts[index] > 0), episode_length=int(final.step_count[index]),
                    collection_events_with_both_load=int(cooperative_events[index]),
                    invalid_actions=int(records["invalid_actions"][:, index].sum())))
            case = _summary(episode_records, env.config.num_food)
            case.update(per_placement={str(position): _summary(
                episode_records[position * episodes_per_role:(position + 1) * episodes_per_role],
                env.config.num_food) for position in (0, 1)}, episodes=episode_records,
                evaluation_seconds_including_first_compile=time.monotonic() - started)
            # Preserve a distinct sample count because 'episodes' contains records.
            case["n_episodes"] = batch_size
            output["conditions"][CONDITIONS[condition]] = case
            if condition == 0:
                completed = np.flatnonzero(records["terminated"][-1])
                selected = int(completed[0]) if len(completed) else 0
                length = int(final.step_count[selected])
                trace = dict(selection="first successful episode; otherwise first episode",
                    board_id=selected % episodes_per_role,
                    candidate_physical_agent=selected // episodes_per_role,
                    completed=bool(records["terminated"][-1, selected]),
                    grid_size=env.config.grid_size, action_names=list(env.action_names),
                    agent_levels=initial.agents.level[selected].tolist(),
                    food_positions=initial.food_items.position[selected].tolist(),
                    food_levels=initial.food_items.level[selected].tolist(),
                    initial_agent_positions=initial.agents.position[selected].tolist(),
                    initial_food_eaten=initial.food_items.eaten[selected].tolist(),
                    steps=[dict(step=step + 1, actions=records["actions"][step, selected].tolist(),
                        agent_positions=records["positions"][step, selected].tolist(),
                        food_eaten=records["eaten"][step, selected].tolist(),
                        newly_eaten=records["newly_eaten"][step, selected].tolist(),
                        team_reward=float(records["team_reward"][step, selected]),
                        native_agent_rewards=records["agent_rewards"][step, selected].tolist(),
                        terminated=bool(records["terminated"][step, selected]),
                        truncated=bool(records["truncated"][step, selected])) for step in range(length)])
                output["trained_pair_trace"] = trace
        output["all_numerical_arrays_on_gpu"] = True
        return output

    return evaluate


def evaluate_pair(env, agent, parameters, *, seed=20261211, episodes_per_role=64,
                  include_controls=True):
    """Convenience wrapper; use build_evaluator for repeated checkpoint checks."""
    return build_evaluator(env, agent, episodes_per_role=episodes_per_role,
                           include_controls=include_controls)(parameters, seed)
