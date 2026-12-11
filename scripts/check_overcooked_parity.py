"""Monitored offline CPU-reference/GPU replay; never trains a policy.

Use --check-inputs for a host-only readiness check. A real replay is the sole
exception where the author CPU game runs, as expressly requested for parity.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu.layouts import HSP_COMMIT, HSP_ROOT, read_layout
from hsp_gpu.overcooked_parity import (EVENT_NAMES, canonical_cpu, canonical_gpu, cpu_features,
                                     observation_differences, project_gpu_observation_to_cpu, validate_actions)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sources():
    files = [ROOT / "hsp_gpu/environment.py", ROOT / "hsp_gpu/overcooked_parity.py",
             ROOT / "hsp_gpu/rewards.py", ROOT / "hsp_gpu/layouts.py", Path(__file__),
             HSP_ROOT / "hsp/envs/overcooked/overcooked_ai_py/mdp/overcooked_mdp.py",
             HSP_ROOT / "hsp/envs/overcooked/overcooked_ai_py/mdp/actions.py",
             HSP_ROOT / "hsp/envs/overcooked/overcooked_ai_py/data/layouts/random3.layout",
             HSP_ROOT / "hsp/envs/overcooked/script_agent/script_agent.py",
             HSP_ROOT / "hsp/envs/overcooked/script_agent/script_period.py",
             HSP_ROOT / "hsp/envs/overcooked/script_agent/utils.py"]
    installed = sorted((ROOT / "envs/hsp-gpu/lib").glob("python*/site-packages/jaxmarl/environments/overcooked/overcooked.py"))
    if len(installed) != 1:
        raise ValueError("Expected exactly one project-local JaxMARL reference installation")
    files += [installed[0], installed[0].with_name("common.py")]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def run_replay(args):
    # Admission and GPU initialization occur before the CPU reference is loaded.
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=768)
    import jax.numpy as jnp
    import numpy as np
    import random
    from hsp_gpu.environment import HSPEnvironment
    sys.path.insert(0, str(HSP_ROOT))
    from hsp.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, BASE_REW_SHAPING_PARAMS
    from hsp.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    from hsp.envs.overcooked.script_agent.script_agent import SCRIPT_AGENTS

    np.random.seed(args.seed)
    random.seed(args.seed)
    env = HSPEnvironment(horizon=400)
    mdp = OvercookedGridworld.from_layout_name("random3", rew_shaping_params=BASE_REW_SHAPING_PARAMS)
    cpu = mdp.get_standard_start_state()
    key = jax.random.PRNGKey(args.seed)
    obs, gpu_state = env.reset(key)
    scripted = None
    actions = validate_actions(json.loads(args.actions.read_text())) if args.actions else None
    if actions is None:
        names = args.script_pair.split(",")
        if len(names) != 2 or any(name not in SCRIPT_AGENTS for name in names):
            raise ValueError("Provide two official script names separated by a comma")
        scripted = [SCRIPT_AGENTS[name]() for name in names]
        for i, agent in enumerate(scripted):
            agent.reset(mdp, cpu, i)

    @jax.jit
    def one_step(rng, state, joint_action):
        transition_key, _ = jax.random.split(rng)
        _, terminal_state, base_rewards, dones, _ = env.base.step_env(
            transition_key, state, {name: joint_action[i] for i, name in enumerate(env.base.agents)})
        next_obs, following, reward, done, info = env.step(rng, state, joint_action)
        terminal_obs = env._obs(terminal_state)
        return following, next_obs, terminal_state, terminal_obs, reward, done, info, base_rewards["agent_0"], dones["__all__"]

    checks, transition_mismatch, observation_mismatch = 0, None, None
    observation_mismatch_steps = 0
    saved_actions, coverage = [], {name: 0 for name in EVENT_NAMES}
    initial_cpu = canonical_cpu(cpu)
    initial_gpu = canonical_gpu(jax.device_get(gpu_state), env.layout_rows)
    if initial_cpu != initial_gpu:
        transition_mismatch = dict(step=0, fields=["initial_state"], cpu=initial_cpu, gpu=initial_gpu)
    steps = min(args.steps, len(actions)) if actions is not None else args.steps
    for index in range(steps):
        if transition_mismatch is not None:
            break
        joint = actions[index] if actions is not None else [Action.ACTION_TO_INDEX[a.step(mdp, cpu, i)]
                                                          for i, a in enumerate(scripted)]
        saved_actions.append(joint)
        cpu_next, infos = mdp.get_state_transition(cpu, [Action.INDEX_TO_ACTION[a] for a in joint])
        key, step_key = jax.random.split(key)
        result = one_step(step_key, gpu_state, jnp.asarray(joint, dtype=jnp.int32))
        jax.block_until_ready(result)
        gpu_state, obs, terminal_state, terminal_obs, reward, done, info, base_reward, base_done = result
        host_terminal, host_obs, host_info = jax.device_get((terminal_state, terminal_obs, info))
        cpu_state = canonical_cpu(cpu_next)
        gpu_canonical = canonical_gpu(host_terminal, env.layout_rows)
        fields = []
        if cpu_state != gpu_canonical:
            fields.append("state")
        if float(reward) != sum(infos["sparse_reward_by_agent"]) or float(reward) != float(base_reward):
            fields.append("native_task_reward")
        if not np.array_equal(host_info["dense_reward"], infos["shaped_reward_by_agent"]):
            fields.append("dense_reward_by_physical_player")
        features = cpu_features(infos, joint)
        if not np.array_equal(host_info["features"], features):
            fields.append("event_features_by_physical_player")
        cpu_observations = np.stack(mdp.lossless_state_encoding(cpu_next))
        mapped = project_gpu_observation_to_cpu(host_obs, env.layout_rows)
        if not np.array_equal(mapped, cpu_observations):
            observation_mismatch_steps += 1
            if observation_mismatch is None:
                observation_mismatch = dict(step=index + 1, actions=joint, fields=["audit_projected_observation"],
                    differences=observation_differences(mapped, cpu_observations), cpu=cpu_state, gpu=gpu_canonical)
        if bool(done) != (cpu_next.timestep >= env.horizon) or bool(done) != bool(base_done):
            fields.append("terminal_flag")
        checks += 1
        for role in features:
            for name, count in zip(coverage, role, strict=True):
                coverage[name] += count
        if fields:
            transition_mismatch = dict(step=index + 1, actions=joint, fields=fields, cpu=cpu_state, gpu=gpu_canonical,
                                       cpu_reward=infos, gpu_reward=float(reward),
                                       gpu_info={k: v.tolist() for k, v in host_info.items()})
        cpu = mdp.get_standard_start_state() if bool(done) else cpu_next
        if bool(done) and scripted:
            for i, agent in enumerate(scripted):
                agent.reset(mdp, cpu, i)
    write_json(args.output / "actions.json", saved_actions)
    result = dict(format="overcooked-cpu-gpu-parity-v1", reference_commit=HSP_COMMIT,
                  cpu_reference_used_only_for_offline_replay=True, gpu=gpu,
                  source_sha256=sources(), seed=args.seed, replay_steps=checks, requested_replay_steps=steps,
                  action_source="provided_physical_player_trace" if actions is not None else args.script_pair,
                  sampled_transition_reward_parity_passed=transition_mismatch is None and checks == steps,
                  audit_projected_observation_passed=observation_mismatch is None and checks == steps,
                  projected_observation_mismatch_steps=observation_mismatch_steps,
                  native_observation_equivalent=False,
                  native_observation_difference={"cpu": "20 channels (W,H,C), elapsed pot cooking time",
                                                 "gpu": "26 channels (H,W,C), countdown cooking time and urgency",
                       "cpu_object_aggregation": "Pinned all_objects_by_type uses dict.update: held objects replace, "
                                                 "rather than append to, unowned objects of the same type.",
                       "source": "third_party/HSP/hsp/envs/overcooked/overcooked_ai_py/mdp/overcooked_mdp.py:223"},
                  full_transition_parity_verified=False,
                  first_transition_reward_mismatch=transition_mismatch,
                  first_projected_observation_mismatch=observation_mismatch,
                  first_mismatch=min((m for m in (transition_mismatch, observation_mismatch) if m is not None),
                                     key=lambda m: m["step"], default=None), observed_events=coverage,
                  missing_event_coverage=[name for name, value in coverage.items() if value == 0],
                  interpretation="Finite replay evidence only. Observation mismatches are reported separately and do "
                                 "not stop transition/reward replay. Projection equality is not native-input equality.")
    write_json(args.output / "parity.json", result)
    print(json.dumps({key: result[key] for key in ("replay_steps", "sampled_transition_reward_parity_passed",
                                                  "audit_projected_observation_passed", "projected_observation_mismatch_steps",
                                                  "native_observation_equivalent", "missing_event_coverage")}), flush=True)
    if transition_mismatch is not None:
        raise RuntimeError(f"Transition/reward parity mismatch at step {transition_mismatch['step']}: "
                           f"{transition_mismatch['fields']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actions", type=Path, help="JSON list of joint actions in physical player order")
    parser.add_argument("--script-pair", default="place_onion_and_deliver_soup,place_onion_and_deliver_soup")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17001)
    parser.add_argument("--expected-peak-mib", type=int, default=1536)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.relative_to(ROOT / "outputs")
    if args.output == ROOT / "outputs" or args.steps < 1 or args.expected_peak_mib < 1024:
        parser.error("Use a dedicated output directory, positive steps and >=1024MiB peak")
    if args.actions:
        args.actions = args.actions.resolve()
        args.actions.relative_to(ROOT)
        validate_actions(json.loads(args.actions.read_text()))
    read_layout()
    if args.check_inputs:
        print(json.dumps(dict(status="inputs_verified_no_simulation", reference_commit=HSP_COMMIT,
                              source_files=len(sources()), native_observation_equivalent=False,
                              cpu_native_channels=20, gpu_native_channels=26)))
        return
    if args.worker:
        run_replay(args)
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use a fresh output directory")
    from scripts.gpu2_monitor import run_monitored
    command = [str(Path(__file__).resolve()), str(args.output), "--steps", str(args.steps),
               "--seed", str(args.seed), "--script-pair", args.script_pair,
               "--expected-peak-mib", str(args.expected_peak_mib), "--worker"]
    if args.actions:
        command += ["--actions", str(args.actions)]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_monitored(args.output / "launches" / stamp, command, args.expected_peak_mib,
                  python=ROOT / "envs/hsp-gpu/bin/python")


if __name__ == "__main__":
    main()
