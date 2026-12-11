"""Compare GPU official-script ports to source using coupled random choices.

Only this offline audit runs the CPU reference. It never trains, and compiled
GPU policies never call CPU navigation or callbacks. Equal integer seeds across
Python and JAX are not claimed to produce equal random bit streams.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.layouts import HSP_ROOT, HSP_COMMIT, read_layout
from hsp_gpu.overcooked_parity import canonical_cpu, canonical_gpu

NAMES = ("place_onion_in_pot", "deliver_soup", "place_onion_and_deliver_soup", "random3_only_onion_to_middle")


@contextmanager
def coupled_choices(draws):
    """Inject uniform choices into the unmodified author code during an audit."""
    import numpy as np
    import random
    numpy_choice, python_choice = np.random.choice, random.choice
    cursor = [0]

    def take():
        if cursor[0] >= len(draws):
            raise RuntimeError("Reference consumed more random draws than the GPU policy supports")
        value = float(draws[cursor[0]])
        cursor[0] += 1
        return value

    def choose(sequence):
        if not len(sequence):
            raise IndexError("Cannot choose from an empty sequence")
        return sequence[min(int(take() * len(sequence)), len(sequence) - 1)]

    def choose_numpy(a, size=None, replace=True, p=None):
        if size is not None:
            raise RuntimeError("Unexpected vector random draw in source script")
        sequence = list(range(a)) if isinstance(a, int) else a
        if p is None:
            return choose(sequence)
        value = take()
        return sequence[min(int(np.searchsorted(np.cumsum(p), value, side="right")), len(sequence) - 1)]

    np.random.choice, random.choice = choose_numpy, choose
    try:
        yield cursor
    finally:
        np.random.choice, random.choice = numpy_choice, python_choice


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args):
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    import jax.numpy as jnp
    import numpy as np
    import random
    from hsp_gpu.environment import HSPEnvironment
    from hsp_gpu.official_scripts import GPUOfficialScript, adapter_sources
    sys.path.insert(0, str(HSP_ROOT))
    from hsp.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, BASE_REW_SHAPING_PARAMS
    from hsp.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    from hsp.envs.overcooked.script_agent.script_agent import SCRIPT_AGENTS
    np.random.seed(args.seed)
    random.seed(args.seed)
    env = HSPEnvironment(horizon=400)
    mdp = OvercookedGridworld.from_layout_name("random3", rew_shaping_params=BASE_REW_SHAPING_PARAMS)
    reports = []
    for name in args.scripts:
        adapter = GPUOfficialScript(name)
        report = dict(reference_commit=HSP_COMMIT, script_name=name, adapter_source_sha256=adapter_sources(),
                      rng_contract="same conditional uniform choices; JAX and Python RNG streams differ",
                      gpu=gpu, cpu_reference_only_for_offline_parity=True, seats=[], action_parity_verified=False)
        for seat in (0, 1):
            policy = SCRIPT_AGENTS[name]()
            other = SCRIPT_AGENTS["place_onion_and_deliver_soup"]()
            rng = jax.random.fold_in(jax.random.PRNGKey(args.seed), seat)
            cpu = mdp.get_standard_start_state()
            rng, reset_key, draw_key = jax.random.split(rng, 3)
            _, gpu_state = env.reset(reset_key)
            initial_draw = jax.random.uniform(draw_key)
            carry = adapter.reset_with_draw(gpu_state, seat, initial_draw)
            with coupled_choices([float(initial_draw)]):
                policy.reset(mdp, cpu, seat)
            other.reset(mdp, cpu, 1 - seat)
            steps, error, used_draws = 0, None, 0
            branches = set()
            for step in range(args.steps):
                rng, draw_key, transition_key = jax.random.split(rng, 3)
                draws = jax.random.uniform(draw_key, (4,))
                host_draws = np.asarray(draws)
                action, following, diagnostics = adapter.act_with_draws(gpu_state, carry, seat, draws)
                jax.block_until_ready((action, following, diagnostics))
                diagnostics = jax.device_get(diagnostics)
                with coupled_choices(host_draws) as cursor:
                    reference_action = Action.ACTION_TO_INDEX[policy.step(mdp, cpu, seat)]
                steps += 1
                if (int(action) != reference_action or int(diagnostics["random_draws_consumed"]) != cursor[0]
                        or not bool(diagnostics["navigation_valid"]) or not bool(diagnostics["random_tape_valid"])):
                    error = dict(step=step, gpu_action=int(action), reference_action=reference_action,
                                 gpu_random_draws=int(diagnostics["random_draws_consumed"]), reference_random_draws=cursor[0],
                                 reference_state=canonical_cpu(cpu), gpu_carry={field: np.asarray(getattr(carry, field)).tolist()
                                        for field in carry.__dataclass_fields__})
                    break
                used_draws += cursor[0]
                branches.add((int(diagnostics["period"]), int(diagnostics["stage"]), bool(diagnostics["stuck_override"])))
                other_action = Action.ACTION_TO_INDEX[other.step(mdp, cpu, 1 - seat)]
                joint = [0, 0]
                joint[seat], joint[1 - seat] = int(action), other_action
                cpu, info = mdp.get_state_transition(cpu, [Action.INDEX_TO_ACTION[a] for a in joint])
                _, gpu_state, reward, done, gpu_info = env.step(transition_key, gpu_state, jnp.asarray(joint, jnp.int32))
                jax.block_until_ready((gpu_state, reward, done, gpu_info))
                if bool(done):
                    cpu = mdp.get_standard_start_state()
                if (canonical_cpu(cpu) != canonical_gpu(jax.device_get(gpu_state), env.layout_rows) or
                        float(reward) != sum(info["sparse_reward_by_agent"]) or
                        not np.array_equal(np.asarray(gpu_info["dense_reward"]), info["shaped_reward_by_agent"])):
                    error = dict(step=step, cause="reference_and_gpu_game_transition_differ",
                                 cpu=canonical_cpu(cpu), gpu=canonical_gpu(jax.device_get(gpu_state), env.layout_rows))
                    break
                carry = following
                if bool(done):
                    rng, draw_key = jax.random.split(rng)
                    draw = jax.random.uniform(draw_key)
                    carry = adapter.reset_with_draw(gpu_state, seat, draw)
                    with coupled_choices([float(draw)]):
                        policy.reset(mdp, cpu, seat)
                    other.reset(mdp, cpu, 1 - seat)
            report["seats"].append(dict(physical_player=seat, tested_steps=steps, requested_steps=args.steps,
                                       first_mismatch=error, random_draws_compared=used_draws,
                                       visited_period_stage_stuck_branches=[list(x) for x in sorted(branches)]))
        report["action_parity_verified"] = all(x["first_mismatch"] is None and x["tested_steps"] == args.steps
                                                 for x in report["seats"])
        report["scope"] = "Sampled complete-episode action replay with coupled uniform choices; not exhaustive state coverage."
        write_json(args.output / f"{name}.json", report)
        reports.append(report)
        print(json.dumps(dict(script=name, action_parity_verified=report["action_parity_verified"],
                              seats=[{k: x[k] for k in ("physical_player", "tested_steps", "first_mismatch")}
                                     for x in report["seats"]])), flush=True)
    write_json(args.output / "summary.json", dict(reference_commit=HSP_COMMIT, scripts=[
        dict(script_name=r["script_name"], action_parity_verified=r["action_parity_verified"]) for r in reports]))
    if not all(x["action_parity_verified"] for x in reports):
        raise RuntimeError("One or more script adapters failed action/transition parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scripts", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seed", type=int, default=18001)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.relative_to(ROOT / "outputs")
    if args.output == ROOT / "outputs" or args.steps < 400 or args.steps % 400:
        parser.error("Use a dedicated output directory and a positive multiple of 400 steps")
    read_layout()
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified_no_simulation", reference_commit=HSP_COMMIT,
                              scripts=args.scripts, action_parity_verified=False)))
        return
    if args.worker:
        run(args)
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a fresh output directory")
    from scripts.gpu2_monitor import run_monitored
    command = [str(Path(__file__).resolve()), str(args.output), "--steps", str(args.steps), "--seed", str(args.seed),
               "--expected-peak-mib", str(args.expected_peak_mib), "--scripts", *args.scripts, "--worker"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_monitored(args.output / "launches" / stamp, command, args.expected_peak_mib,
                  python=ROOT / "envs/hsp-gpu/bin/python")


if __name__ == "__main__":
    main()
