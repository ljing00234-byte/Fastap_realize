"""GPU-only recurrent-ego evaluation against verified official-script ports."""
from __future__ import annotations

from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from .ego_evaluation import RecurrentEgoEvaluator
from .evaluation import _summarize, _compact_trace
from .evaluation_protocol import validate_artifacts
from .official_scripts import GPUOfficialScript
from .layouts import HSP_COMMIT
from .rewards import EVENT_NAMES


ROOT = Path(__file__).resolve().parents[1]


class ScriptEgoEvaluator(RecurrentEgoEvaluator):
    """Same batched episode interface as RecurrentEgoEvaluator, with script carry.

    ``partner_actor`` is None. The script sees the physical game state as in the
    author implementation; the ego actor receives only its existing observation.
    This class can be used in diagnostics; final reporting goes through the
    evidence-gated ``evaluate_ego_against_scripts`` function below.
    """
    def __init__(self, ego_agent, script_agent, environment=None):
        super().__init__(ego_agent, script_agent, environment)

    def _episode(self, ego_actor, partner_actor, key, role_flip):
        del partner_actor
        key, reset_key, script_key = jax.random.split(key, 3)
        observations, state = self.env.reset(reset_key)
        seat = role_flip.astype(jnp.int32)
        order = jnp.stack((seat, 1 - seat))
        ego_h = self.ego.initial_carry(())[0]
        script_h = self.partner.reset(state, seat, script_key)
        zero = jnp.zeros((2,), jnp.int32)

        def step(carry, _):
            observations, state, key, ego_h, script_h, stay_run, max_stay, stationary, max_stationary = carry
            key, script_key, ego_key, environment_key = jax.random.split(key, 4)
            script_action, next_script_h, diagnostic = self.partner.act(state, script_h, seat, script_key)
            logits, next_h = self.ego.policy({"actor": ego_actor}, observations[1 - seat], ego_h, jnp.float32(1))
            ego_action = jax.random.categorical(ego_key, logits).astype(jnp.int32)
            actions = jnp.stack((script_action, ego_action))
            positions, inventory = state.agent_pos[order], state.agent_inv[order]
            next_obs, next_state, reward, done, info = self.env.step(environment_key, state, actions[order])
            features = info["features"][order]
            moved = jnp.any(next_state.agent_pos[order] != positions, axis=-1) & ~done
            blocked = (actions < 4) & ~moved & ~done
            stay_run = jnp.where(actions == 4, stay_run + 1, 0)
            max_stay = jnp.maximum(max_stay, stay_run)
            stationary = jnp.where(~moved & ~done, stationary + 1, 0)
            max_stationary = jnp.maximum(max_stationary, stationary)
            finite = (jnp.all(jnp.isfinite(logits)) & jnp.all(jnp.isfinite(next_h)) &
                      jnp.all(jnp.isfinite(next_obs)) & jnp.isfinite(reward) &
                      jnp.all(jnp.isfinite(features)) & diagnostic["navigation_valid"] & diagnostic["random_tape_valid"])
            next_h = jnp.where(done, jnp.zeros_like(next_h), next_h)
            trace = dict(task_reward=reward, features=features, actions=actions, positions=positions,
                         inventory=inventory, moved=moved, blocked_move=blocked, done=done, finite=finite)
            return (next_obs, next_state, key, next_h, next_script_h, stay_run, max_stay,
                    stationary, max_stationary), trace

        final, trace = jax.lax.scan(step, (observations, state, key, ego_h, script_h, zero, zero, zero, zero),
                                    None, length=self.env.horizon)
        data = dict(task_return=trace["task_reward"].sum(), events=trace["features"].sum(axis=0),
                    action_counts=jax.nn.one_hot(trace["actions"], 6).sum(axis=0),
                    movement_count=trace["moved"].sum(axis=0), blocked_move_count=trace["blocked_move"].sum(axis=0),
                    max_stay_run=final[6], max_stationary_run=final[8],
                    complete_episode=(trace["done"].sum() == 1) & trace["done"][-1],
                    finite=trace["finite"].all())
        return data, trace


def evaluate_ego_against_scripts(ego_agent, ego_params, script_names, parity_reports, *,
                                 seed=30001, episodes_per_placement=100, chunk_size=4):
    """Report both physical ego seats; final use requires source-matched parity.

    ``parity_reports`` maps each script name to the corresponding JSON emitted
    by check_overcooked_script_parity.py. Script construction alone is not
    sufficient evidence of a valid official-method port.
    """
    names = list(script_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide nonempty, unique official script names")
    if type(episodes_per_placement) is not int or episodes_per_placement < 100:
        raise ValueError("Final script evaluation requires >=100 episodes per partner and seat")
    if type(chunk_size) is not int or not 1 <= chunk_size <= 4:
        raise ValueError("Script evaluation chunk_size must be 1..4")
    entries = [dict(partner_id=f"script:{name}", kind="official_script", script_name=name,
                    reference_commit=HSP_COMMIT, gpu_adapter_verified=True,
                    adapter_parity_report=str(parity_reports[name])) for name in names]
    validate_artifacts(entries, ROOT)
    if jax.default_backend() != "gpu":
        raise RuntimeError("Script/ego evaluation must execute on monitored GPU")
    started = time.monotonic()
    result = dict(format="overcooked-script-ego-evaluation-v1", seed=seed, horizon=400,
                  episodes_per_placement=episodes_per_placement, partners=[],
                  logical_roles={"0": "official_script_partner", "1": "ego"},
                  event_order=list(EVENT_NAMES), actor_only_inference=True,
                  shared_reward_counted_once=True, all_arrays_on_gpu=True,
                  script_adapter_parity_reports={name: str(parity_reports[name]) for name in names},
                  script_rng="JAX uniform choices, distribution port; not identical Python/NumPy seeds",
                  generalization_scope="Named source-verified script partners; not all possible human behaviors.")
    all_returns = []
    for name in names:
        evaluator = ScriptEgoEvaluator(ego_agent, GPUOfficialScript(name))
        partner_report = dict(partner_id=f"script:{name}", script_name=name, placements={})
        own_returns = []
        for seat in (0, 1):
            placement_key = jax.random.fold_in(jax.random.PRNGKey(seed), seat)
            blocks, failure = [], None
            for begin in range(0, episodes_per_placement, chunk_size):
                keys = jax.vmap(lambda i: jax.random.fold_in(placement_key, i))(
                    jnp.arange(begin, begin + chunk_size, dtype=jnp.uint32))
                data, trace = evaluator.batch(ego_params["actor"], None, keys, jnp.full((chunk_size,), bool(seat)))
                jax.block_until_ready((data, trace))
                arrays = [x for x in jax.tree.leaves((data, trace)) if isinstance(x, jax.Array)]
                if not arrays or any(d.platform != "gpu" for x in arrays for d in x.devices()):
                    raise AssertionError("Script evaluation returned non-GPU arrays")
                count = min(chunk_size, episodes_per_placement - begin)
                host = {k: np.asarray(v)[:count] for k, v in jax.device_get(data).items()}
                blocks.append(host)
                if failure is None:
                    failed = np.flatnonzero(host["task_return"] == 0)
                    if failed.size:
                        local = int(failed[0])
                        failure = dict(episode_index=begin + local, task_return=0.0,
                                       trace=_compact_trace(jax.device_get(jax.tree.map(lambda x: x[local], trace))))
            values = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            summary = _summarize(values)
            if not summary["all_finite"] or not summary["all_complete_episodes"]:
                raise AssertionError("Script evaluation failed finite/action/episode checks")
            np.testing.assert_array_equal(values["events"][:, :, 11].sum(axis=1) * 20, values["task_return"])
            np.testing.assert_array_equal(values["action_counts"].sum(axis=-1),
                                          np.full((episodes_per_placement, 2), evaluator.env.horizon))
            summary.update(role0_physical_player=seat, ego_physical_player=1 - seat,
                           first_failed_episode=failure)
            partner_report["placements"][f"role0_player{seat}"] = summary
            own_returns.extend(summary["task_returns"])
        partner_report.update(task_return_mean=float(np.mean(own_returns)), episodes=len(own_returns),
                              successful_episodes=int((np.asarray(own_returns) >= 20).sum()),
                              delivery_success_rate=float(np.mean(np.asarray(own_returns) >= 20)))
        result["partners"].append(partner_report)
        all_returns.extend(own_returns)
    result.update(seconds=time.monotonic() - started, evaluated_episodes=len(all_returns),
                  evaluated_environment_steps=len(all_returns) * 400,
                  task_return_mean=float(np.mean(all_returns)),
                  successful_episodes=int((np.asarray(all_returns) >= 20).sum()),
                  delivery_success_rate=float(np.mean(np.asarray(all_returns) >= 20)))
    return result
