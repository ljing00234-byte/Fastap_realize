"""Private execution variants; production sources and global JAX stay untouched."""
from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap

VARIANTS = ("baseline", "rollout_unroll1", "rollout_unroll4", "rollout_unroll8",
            "cached_partner_gather", "cached_partner_gather_unroll1",
            "cached_partner_gather_unroll4", "gru-unroll2", "gru-input-batch", "deferred-critic")


def transform_rollout(source, *, unroll=None, cached=False, audit=False):
    """Transform only the known rollout scan; refuse stale source structure.

    The cached gather handles arbitrary partial episode terminations. Assignment
    sampling and RNG calls are unchanged, including on nonterminal transitions.
    Audit output materializes joint actions, physical observations and step RNG.
    """
    tree = ast.parse(textwrap.dedent(source))
    function = tree.body[0]
    step = next(node for node in function.body if isinstance(node, ast.FunctionDef) and node.name == "step")
    scan_assignments = [node for node in function.body if isinstance(node, ast.Assign)
                        and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "jax.lax.scan"]
    if len(scan_assignments) != 1:
        raise ValueError("Expected exactly one top-level rollout scan")
    scan_assignment = scan_assignments[0]
    scan = scan_assignment.value
    unroll_keyword = [item for item in scan.keywords if item.arg == "unroll"]
    if len(unroll_keyword) != 1 or ast.literal_eval(unroll_keyword[0].value) != 2:
        raise ValueError("Expected the frozen production rollout unroll=2")
    if unroll is not None:
        unroll_keyword[0].value = ast.Constant(unroll)
    if cached:
        gathers = [node for node in step.body if isinstance(node, ast.Assign)
                   and ast.unparse(node.targets[0]) == "selected_actors"]
        if len(gathers) != 1 or ast.unparse(gathers[0].value) != (
                "jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf[partners]), state.partner_actor_params)"):
            raise ValueError("Production partner gather changed")
        gather = gathers[0]
        step.body.remove(gather)
        if not (isinstance(step.body[0], ast.Assign) and ast.unparse(step.body[0].value) == "carry"):
            raise ValueError("Unexpected rollout carry unpack")
        step.body[0].targets[0].elts.append(ast.Name(id="selected_actors", ctx=ast.Store()))
        assignments = [node for node in step.body if isinstance(node, ast.Assign)
                       and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "episode_assignments"]
        if len(assignments) != 1:
            raise ValueError("Expected exactly one episode assignment call")
        refresh = ast.parse("selected_actors = jax.lax.cond(jnp.any(done), "
                            "lambda _: jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf[partners]), state.partner_actor_params), "
                            "lambda _: selected_actors, operand=None)").body[0]
        step.body.insert(step.body.index(assignments[0]) + 1, refresh)
        returns = [node for node in step.body if isinstance(node, ast.Return)]
        if len(returns) != 1:
            raise ValueError("Unexpected rollout step return")
        returns[0].value.elts[0].elts.append(ast.Name(id="selected_actors", ctx=ast.Load()))
        initial = ast.parse("selected_actors = jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf[state.partner_indices]), state.partner_actor_params)").body[0]
        function.body.insert(function.body.index(scan_assignment), initial)
        scan.args[1].elts.append(ast.Name(id="selected_actors", ctx=ast.Load()))
        unpack = function.body[function.body.index(scan_assignment) + 1]
        if not isinstance(unpack, ast.Assign) or ast.unparse(unpack.value) != "carry":
            raise ValueError("Unexpected final carry unpack")
        unpack.targets[0].elts.append(ast.Name(id="selected_actors", ctx=ast.Store()))
    if audit:
        transitions = [node for node in step.body if isinstance(node, ast.Assign)
                       and ast.unparse(node.targets[0]) == "transition"]
        if len(transitions) != 1:
            raise ValueError("Unexpected transition construction")
        transitions[0].value = ast.Tuple(elts=[transitions[0].value] + [ast.Name(id=name, ctx=ast.Load())
                                           for name in ("actions", "physical_obs", "key", "env_key")], ctx=ast.Load())
        unpack = ast.parse("trajectory, joint_actions, physical_observations, step_rng, environment_rng = trajectory").body[0]
        function.body.insert(function.body.index(scan_assignment) + 1, unpack)
        returns = [node for node in function.body if isinstance(node, ast.Return)]
        if len(returns) != 1 or not isinstance(returns[0].value, ast.Tuple):
            raise ValueError("Unexpected rollout return")
        returns[0].value.elts.append(ast.parse("dict(joint_actions=joint_actions, physical_observations=physical_observations, step_rng=step_rng, environment_rng=environment_rng)", mode="eval").body)
    ast.fix_missing_locations(tree)
    return tree


def trainer_class(variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant == "deferred-critic":
        from scripts.hsp_ego_deferred_critic import trainer_class as deferred_class
        return deferred_class()
    from hsp_gpu import ego_training
    base = ego_training.FrozenPoolEgoTrainer
    source = inspect.getsource(base._collect_rollout)
    unroll = int(variant.rsplit("unroll", 1)[1]) if "_unroll" in variant else None
    cached = variant.startswith("cached_partner_gather")
    methods = {}
    for audit in (False, True):
        namespace = dict(ego_training.__dict__)
        tree = transform_rollout(source, unroll=unroll, cached=cached, audit=audit)
        exec(compile(tree, f"<ego-benchmark:{variant}:audit={audit}>", "exec"), namespace)
        methods["_collect_rollout_audit" if audit else "_collect_rollout"] = namespace["_collect_rollout"]
    methods["benchmark_rollout_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    return type("BenchmarkFrozenPoolEgoTrainer", (base,), methods)
