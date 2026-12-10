"""Isolated deferred recurrent-critic rollout prototype; never production code.

The actor and environment keep their sequential execution and random keys.
Only critic CNN inference moves to a [time * env] batch. Its original GRU and
value head still advance in time order, with the original reset masks. Returned
PPO hidden states are the carry BEFORE applying each transition's mask.

Use ``trainer_class()`` like ``FrozenPoolEgoTrainer``. It also supplies the
benchmark's ``_collect_rollout_audit`` entry point. This file imports no JAX at
module import, changes no global functions, and does not launch any work.

Batched CNN execution changes floating-point ordering and may increase memory.
Mathematical equivalence is not a claim of GPU bitwise equivalence, matching
learning trajectories, or a speedup; those require paired GPU measurements.
"""
from __future__ import annotations

import ast
import hashlib
import inspect

from scripts.hsp_ego_speed_variants import transform_rollout


def _deferred_critic_values(self, critic_params, observations, initial_h, masks):
    """Return final GRU carry, normalized values, and pre-mask hidden states."""
    import jax
    if observations.ndim != 5 or initial_h.ndim != 2:
        raise ValueError("Critic input must be [time, env, H, W, C] with [env, hidden] carry")
    if tuple(masks.shape) != tuple(observations.shape[:2]):
        raise ValueError("Critic reset masks must match [time, env]")
    if observations.shape[1] != initial_h.shape[0]:
        raise ValueError("Critic batch size differs from recurrent carry")
    module = self.agent.critic
    features = module.apply({"params": critic_params}, observations, method=module.encode)

    def step(hidden, inputs):
        feature, mask = inputs
        values, next_hidden = module.apply({"params": critic_params}, feature, hidden, mask,
                                          method=module.from_features)
        return next_hidden, (values[..., 0], hidden)

    final_hidden, (values, before_mask_hidden) = jax.lax.scan(step, initial_h, (features, masks))
    return final_hidden, values, before_mask_hidden


def transform_deferred_rollout(source, *, audit=False):
    """Keep the existing rollout structure and replace only critic execution."""
    tree = transform_rollout(source, audit=audit)
    function = tree.body[0]
    step = next(node for node in function.body if isinstance(node, ast.FunctionDef) and node.name == "step")
    act_nodes = [node for node in step.body if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "self.agent.act"]
    expected_act = ("self.agent.act(state.train_state.parameters(), observations[:, 1], critic_obs, "
                    "actor_h, critic_h, ego_act_key, masks)")
    if (len(act_nodes) != 1 or ast.unparse(act_nodes[0].value) != expected_act
            or ast.unparse(act_nodes[0].targets[0]) != "(output, next_actor_h, next_critic_h)"):
        raise ValueError("Production recurrent act call changed; review the deferred prototype")
    actor_only = ast.parse("""
logits, next_actor_h = self.agent.policy(
    state.train_state.parameters(), observations[:, 1], actor_h, masks)
sampled = jax.random.categorical(ego_act_key, logits, axis=-1).astype(jnp.int32)
ego_actions = jnp.where(False, jnp.argmax(logits, axis=-1).astype(jnp.int32), sampled)
output = ActionOutput(ego_actions, categorical_log_prob(logits, ego_actions),
                      jnp.zeros_like(ego_actions, dtype=jnp.float32), categorical_entropy(logits))
# Placeholder critic data is replaced after the observation trajectory exists.
next_critic_h = critic_h
""").body
    index = step.body.index(act_nodes[0])
    step.body[index:index + 1] = actor_only
    # Insert after the scan's final carry unpack, before constructing following
    # or computing the terminal bootstrap. Audit unpacking may precede it.
    carry_unpack = [node for node in function.body if isinstance(node, ast.Assign)
                    and ast.unparse(node.value) == "carry"]
    if len(carry_unpack) != 1 or "critic_h" not in ast.unparse(carry_unpack[0].targets[0]):
        raise ValueError("Production final rollout carry changed")
    deferred = ast.parse("""
critic_h, normalized_values, before_mask_hidden = self._deferred_critic_values(
    state.train_state.critic_params, trajectory.critic_observations,
    state.critic_hidden, trajectory.masks)
trajectory = trajectory.replace(
    normalized_values=normalized_values,
    values=self._raw_values(normalized_values, state.train_state.value_norm),
    critic_hidden=before_mask_hidden)
""").body
    index = function.body.index(carry_unpack[0]) + 1
    function.body[index:index] = deferred
    ast.fix_missing_locations(tree)
    return tree


def trainer_class():
    """Build an independent subclass; original source must still match guards."""
    from hsp_gpu import ego_training
    from hsp_gpu.agents import ActionOutput
    base = ego_training.FrozenPoolEgoTrainer
    source = inspect.getsource(base._collect_rollout)
    methods = {"_deferred_critic_values": _deferred_critic_values,
               "benchmark_rollout_source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    for audit in (False, True):
        namespace = dict(ego_training.__dict__, ActionOutput=ActionOutput)
        tree = transform_deferred_rollout(source, audit=audit)
        exec(compile(tree, f"<ego-deferred-recurrent-critic:audit={audit}>", "exec"), namespace)
        methods["_collect_rollout_audit" if audit else "_collect_rollout"] = namespace["_collect_rollout"]
    return type("DeferredRecurrentCriticEgoTrainer", (base,), methods)
