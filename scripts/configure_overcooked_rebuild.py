"""Create explicit, reproducible Overcooked protocols; never launch training."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/overcooked_rebuild"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def ego_config(base, *, method, seed, fallback=False):
    result = deepcopy(base)
    result.update(seed=seed, budget_rounding="floor_full_rollouts",
                  final_eval_episodes_per_placement=100, evaluation_seed=30001,
                  checkpoint_interval=75 if fallback else 16,
                  monitoring={"rolling_window_updates": 94 if fallback else 20},
                  validation={"interval_updates": 75 if fallback else 16,
                              "episodes_per_placement": 8, "seed": 20001, "chunk_size": 4},
                  execution={"gradient_accumulation_chunks": 32,
                             "compact_rollout_observations": True,
                             "deterministic_kernels": True})
    result["ppo"].update(num_envs=64 if fallback else 300, update_epochs=5 if fallback else 15)
    result["differences_from_upstream"] = [
        "GPU port: native 26-channel observations differ from official old Overcooked 20-channel encoding; full transition parity remains unverified.",
        "Execution uses gradient accumulation within one PPO minibatch; clipping and Adam run once after averaging the complete batch gradients.",
        "Lossless uint8 rollout storage with critic ID planes reconstructed inside optimizer microbatches; numerical parity must pass GPU checks before production.",
        "Execution enables deterministic XLA kernels and an explicitly ordered convolution weight gradient; original convolution forward, network parameters and PPO objective are retained. Compare a matched 8-environment rerun before attributing differences against the historical run solely to rollout size.",
        "Categorical log-probability uses equivalent one-hot selection instead of gather to avoid a measured singleton-recurrent-batch backward error on the installed GPU backend; retain the same log-softmax and PPO loss.",
        "Validation and final evaluation use separate fixed seeds; these are not independent training seeds.",
    ]
    if method == "biased18":
        result["scope"] = "18 reused biased policies; rollout-size diagnostic, not complete HSP S2."
        result["differences_from_upstream"].append("Diagnostic retains 18 biased policies and omits MEP checkpoints.")
    else:
        result.update(stage="ego_on_frozen_overcooked_population", partner_count=36,
                      selected_pool=f"outputs/overcooked_rebuild/pools/{method}36.json",
                      scope=f"{method.upper()} S2 GPU port with 36 frozen partners; three ego seeds are configured separately.")
    if fallback:
        result["differences_from_upstream"].append(
            "Authorized memory fallback: 64 environments and 5 PPO epochs; two scientific settings differ, so this is not the 300-environment single-factor test.")
    return result


def matched_control_config(base):
    """Historical rollout size with the same revised numerical implementation."""
    result = ego_config(base, method="biased18", seed=1)
    result["ppo"]["num_envs"] = 8
    result["checkpoint_interval"] = 600
    result["validation"]["interval_updates"] = 600
    result["monitoring"]["rolling_window_updates"] = 750
    result["scope"] = "Matched implementation control at 8 environments; does not reuse the historical failed ego."
    return result


def build():
    base = json.loads((ROOT / "configs/hsp_ego_counter_circuit_biased18.json").read_text())
    files = []
    for method in ("biased18", "hsp", "mep", "fcp"):
        for seed in ((1,) if method == "biased18" else (1, 2, 3)):
            for fallback in (False, True):
                name = f"ego_{method}_{'64_fallback' if fallback else '300'}_seed{seed}.json"
                dump(OUT / name, ego_config(base, method=method, seed=seed, fallback=fallback))
                files.append(str((OUT / name).relative_to(ROOT)))
    control = OUT / "ego_biased18_8_matched_seed1.json"
    dump(control, matched_control_config(base))
    plan = {
        "format": "overcooked-rebuild-v1", "layout": "random3", "environment": "existing_gpu_port",
        "upstream_commit": "79be728dafaa6217cc15d285525bb4dc149bdeda",
        "original_ego_config": "configs/hsp_ego_counter_circuit_biased18.json",
        "reused_biased_pool": base["selected_pool"], "ego_configs": files,
        "scientific_target_steps": 100_000_000, "shaping_horizon": 100_000_000,
        "step_accounting": "joint environment transitions; truncate to full rollout updates as in released S2",
        "diagnostic": {
            "preferred_config": "configs/overcooked_rebuild/ego_biased18_300_seed1.json",
            "fallback_config": "configs/overcooked_rebuild/ego_biased18_64_fallback_seed1.json",
            "requested_steps": 20_000_000, "preferred_updates": 166, "preferred_actual_steps": 19_920_000,
            "fallback_updates": 781, "fallback_actual_steps": 19_993_600,
            "shaping_horizon_unchanged": True,
            "provisional_success_rate_target": 0.70,
            "success_definition": "at least one soup delivery within 400 steps",
            "target_interpretation": "Operational target for frozen training-partner evaluation, not a matched comparison with another partner-specific model and not proof of causation.",
            "stability_requirement": "Inspect per-partner/seat validation trajectories and late decline before approving full training; reaching 70% once is insufficient.",
            "automatic_promotion": False,
            "matched_control_config": str(control.relative_to(ROOT)),
            "matched_control_updates": 6225,
            "matched_control_actual_steps": 19_920_000,
            "matched_control_automatic_launch": False,
            "causal_interpretation": "The historical 8-environment run used the earlier convolution backward execution. A matched 8-environment rerun is required before attributing a difference solely to rollout size.",
            "promotion_reason": "A single-seed diagnostic or a two-setting fallback cannot establish the cause; inspect validation, numerical and observation-sensitivity evidence first."
        },
        "populations": {
            "mep": {"members": 12, "steps_per_member": 10_000_000, "num_envs": 100, "population_entropy_coefficient": 0.01,
                    "total_joint_environment_steps": 120_000_000, "checkpoints": ["init", "mid", "final"]},
            "fcp": {"members": 12, "steps_per_member": 10_000_000, "num_envs": 100,
                    "total_joint_environment_steps": 120_000_000, "checkpoints": ["init", "mid", "final"]},
            "hsp_pool": "18 reused biased + MEP members 1..6 x three checkpoints",
            "mep_pool": "MEP members 1..12 x three checkpoints",
            "fcp_pool": "self-play members 1..12 x three checkpoints",
            "mep_init_rule": "First upstream population save: member 1 after one update, other members at zero updates; untrained snapshots have no measured training return.",
            "fcp_init_rule": "Earliest saved post-update checkpoint for each independently trained self-play member.",
            "mid_rule": "locate half the final return in the complete training-return history, then choose the nearest checkpoint saved on the released candidate cadence; never use test partners for selection"
        },
        "formal_ego": {"methods": ["hsp", "mep", "fcp"], "seeds": [1, 2, 3],
                       "preferred_updates": 833, "preferred_actual_steps": 99_960_000,
                       "fallback_updates": 3906, "fallback_actual_steps": 99_993_600,
                       "same_execution_mode_across_methods": True},
        "evaluation": {"heldout_sp_members": 6, "heldout_seeds": [11001, 11002, 11003, 11004, 11005, 11006],
                       "heldout_checkpoint": "final", "heldout_sp_steps_per_member": 10_000_000,
                       "official_script_partners": "Require GPU adapters and parity checks before enabling; never substitute new heuristics silently.",
                       "episodes_per_partner_per_ego_seat": 100, "report_seats_separately": True,
                       "best_response_steps_per_partner": 10_000_000,
                       "best_response_interpretation": "trained response reference, not proven optimal; verify learning and report zero/invalid denominators",
                       "retain_training_partner_evaluation": True,
                       "validation_seed": 20001, "final_evaluation_seed": 30001},
        "parity": {"required_before_published_score_comparison": True,
                   "native_observations_equivalent": False,
                   "reason": "26-channel HWC GPU observations versus official old 20-channel WHC observations"},
        "gpu": {"physical_index": 2, "reuse_existing_shared_budget": True,
                "all_workers_monitored": True, "stop_other_jobs": False},
    }
    dump(OUT / "experiment.json", plan)
    print(json.dumps({"configs": len(files), "plan": str(OUT / "experiment.json")}))


if __name__ == "__main__":
    build()
