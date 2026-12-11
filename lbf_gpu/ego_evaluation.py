"""GPU frozen recurrent-ego evaluation on exactly one LBF episode per board.

Logical role 0 is a frozen biased partner; role 1 is ego. No critic, training
state, hidden utility or auto-reset is used. Both placements share reset boards.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from .evaluation import _summary
from .inputs import role_order


def build_ego_evaluator(env, ego_agent, partner_agent, *, episodes_per_role=64):
    """Return reusable ``evaluate(ego_params, partner_params, seed)`` callable.

    Parameter dictionaries may contain only the actor. A single compiled
    rollout is reused for all partner models with a matching architecture.
    This callable does not classify partners as selected or unselected; that
    provenance belongs to the population orchestration layer.
    """
    if type(episodes_per_role) is not int or episodes_per_role < 1:
        raise ValueError("episodes_per_role must be a positive integer")
    if jax.default_backend() != "gpu":
        raise RuntimeError("LBF recurrent evaluation requires monitored GPU execution")
    if (env.num_agents != 2 or ego_agent.observation_dim != env.obs_shape[0]
            or partner_agent.observation_dim != env.obs_shape[0]
            or ego_agent.action_dim != env.action_dim or partner_agent.action_dim != env.action_dim):
        raise ValueError("Ego, partner and game interfaces must match")
    size = 2 * episodes_per_role
    flips = jnp.repeat(jnp.arange(2), episodes_per_role).astype(jnp.bool_)

    @jax.jit
    def rollout(ego_actor, partner_actor, key):
        keys = jax.random.split(jax.random.fold_in(key, 0), episodes_per_role)
        keys = jnp.concatenate((keys, keys), axis=0)
        observations, states = jax.vmap(env.reset)(keys)
        initial = states
        actor_h = ego_agent.initial_carry((size,))[0]
        masks = jnp.zeros((size,), jnp.float32)

        def step(carry, _):
            states, observations, key, actor_h, masks = carry
            key, partner_key, ego_key, transition_key = jax.random.split(key, 4)
            views = role_order(observations.agents_view, flips)
            partner_logits = partner_agent.policy({"actor": partner_actor}, views[:, 0])
            ego_logits, next_h = ego_agent.policy({"actor": ego_actor}, views[:, 1], actor_h, masks)
            role_actions = jnp.stack((jax.random.categorical(partner_key, partner_logits),
                                      jax.random.categorical(ego_key, ego_logits)), axis=1).astype(jnp.int32)
            actions = role_order(role_actions, flips)
            result = jax.vmap(env.step)(jax.random.split(transition_key, size), states, actions)
            finite = (jnp.all(jnp.isfinite(partner_logits), axis=-1)
                      & jnp.all(jnp.isfinite(ego_logits), axis=-1)
                      & jnp.all(jnp.isfinite(next_h), axis=-1)
                      & jnp.isfinite(result.team_reward)
                      & jnp.all(jnp.isfinite(result.observation.agents_view), axis=(-2, -1)))
            records = dict(team_reward=result.team_reward, agent_rewards=result.agent_rewards,
                           newly_eaten=result.info["newly_eaten"], terminated=result.terminated,
                           truncated=result.truncated, invalid_actions=result.info["invalid_actions"],
                           positions=result.state.agents.position, eaten=result.state.food_items.eaten,
                           actions=actions, step_count=result.state.step_count, finite=finite)
            # Absorbing game states never reset to a second episode. Carry is
            # cleared after termination and cannot leak into another board.
            next_h = jnp.where(result.done[:, None], 0., next_h)
            return (result.state, result.observation, key, next_h,
                    (~result.done).astype(jnp.float32)), records

        (final, _, _, _, _), records = jax.lax.scan(step,
            (states, observations, jax.random.fold_in(key, 1), actor_h, masks),
            None, length=env.horizon)
        return initial, final, records

    def evaluate(ego_params, partner_params, seed=20261215):
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Evaluation seed must be a uint32 integer")
        started = time.monotonic()
        result = rollout(ego_params["actor"], partner_params["actor"], jax.random.PRNGKey(seed))
        jax.block_until_ready(result)
        leaves = jax.tree.leaves(result)
        if not leaves or any(device.platform != "gpu" for leaf in leaves for device in leaf.devices()):
            raise AssertionError("Recurrent ego evaluation arrays left the GPU")
        initial, final, records = jax.device_get(result)
        if not records["finite"].all() or records["invalid_actions"].any():
            raise AssertionError("Nonfinite evaluation or out-of-range actions")
        collected = records["newly_eaten"].sum(axis=(0, 2))
        np.testing.assert_array_equal(collected, final.food_items.eaten.sum(axis=-1))
        complete = final.food_items.eaten.all(axis=-1)
        np.testing.assert_array_equal(complete, records["terminated"][-1])
        if not (records["terminated"][-1] | records["truncated"][-1]).all():
            raise AssertionError("Each evaluation board must terminate or reach its horizon")
        both_load = (records["actions"] == 5).all(axis=-1)
        cooperative = (records["newly_eaten"] * both_load[..., None]).sum(axis=(0, 2))
        team_returns = records["team_reward"].sum(axis=0)
        agent_returns = records["agent_rewards"].sum(axis=0)
        episodes = [dict(board_id=i % episodes_per_role, partner_physical_agent=i // episodes_per_role,
                         ego_physical_agent=1-i // episodes_per_role,
                         initial_agent_positions=initial.agents.position[i].tolist(),
                         agent_levels=initial.agents.level[i].tolist(),
                         food_positions=initial.food_items.position[i].tolist(),
                         food_levels=initial.food_items.level[i].tolist(),
                         team_return=float(team_returns[i]), native_agent_returns=agent_returns[i].tolist(),
                         food_collected=int(collected[i]), completed=bool(complete[i]),
                         any_food=bool(collected[i] > 0), episode_length=int(final.step_count[i]),
                         collection_events_with_both_load=int(cooperative[i]),
                         invalid_actions=int(records["invalid_actions"][:, i].sum())) for i in range(size)]
        summary = _summary(episodes, env.config.num_food)
        summary["n_episodes"] = size
        per_placement = {str(p): _summary(episodes[p*episodes_per_role:(p+1)*episodes_per_role],
                                          env.config.num_food) for p in (0, 1)}
        failures = np.flatnonzero(~complete)
        trace = None
        if failures.size:
            i = int(failures[0])
            trace = dict(episode_index=i, board_id=i % episodes_per_role,
                         partner_physical_agent=i // episodes_per_role,
                         steps=[dict(step=t+1, actions=records["actions"][t, i].tolist(),
                                     positions=records["positions"][t, i].tolist(),
                                     newly_eaten=records["newly_eaten"][t, i].tolist(),
                                     team_reward=float(records["team_reward"][t, i]))
                                for t in range(int(final.step_count[i]))])
        return dict(format="lbf-hsp-recurrent-ego-evaluation-v1", seed=seed,
                    episodes_per_role=episodes_per_role, summary=summary,
                    per_placement=per_placement, episodes=episodes, first_incomplete_trace=trace,
                    task_config=env.config.to_dict(), all_arrays_on_gpu=True,
                    logical_roles={"0": "frozen_biased_partner", "1": "ego"},
                    actor_only_inference=True, recurrent_carry_reset_each_episode=True,
                    evaluation_policy="stochastic categorical; all six actions available",
                    reward="native task reward only; no hidden reward or dense shaping",
                    matching="same initial boards across partners and physical placements",
                    independent_training_repeats_inferred=False,
                    seconds_including_first_compile=time.monotonic()-started)

    return evaluate
