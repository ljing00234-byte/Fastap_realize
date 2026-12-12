"""Host-only configuration and provenance checks for LBF FCP ego training."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "lbf-fcp-ego-rnn-v1"


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(path):
    path = Path(path)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    path.relative_to(ROOT)
    return path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_configuration(cfg):
    if (cfg.get("implementation") != FORMAT or cfg.get("stage") != "ego_on_frozen_lbf_fcp36"
            or cfg.get("seed") not in (1, 2, 3) or type(cfg.get("seed")) is not int
            or cfg.get("partner_count") != 36 or cfg.get("partner_sampling") != "uniform_per_episode"
            or cfg.get("partner_action_selection") != "stochastic" or cfg.get("ego_policy_id") != -1):
        raise ValueError("Expected one configured seed of the frozen FCP36 LBF ego protocol")
    expected_env = dict(grid_size=7, num_agents=2, num_food=3, fov=7, max_agent_level=2,
                        force_coop=True, horizon=100, normalize_reward=True, penalty=0., team_reward_reduction="mean")
    if cfg.get("environment") != expected_env:
        raise ValueError("Retain the validated 7x7 two-agent forced-cooperation LBF environment")
    ppo = cfg["ppo"]
    if (tuple(ppo.get(k) for k in ("num_envs", "rollout_length", "update_epochs", "num_minibatches")) != (300, 400, 15, 1)
            or ppo.get("learning_rate") != .0005 or ppo.get("critic_learning_rate") != .0005
            or ppo.get("entropy_coefficient") != .01 or ppo.get("random_roles") is not True
            or cfg.get("total_environment_steps") != 100_000_000 or cfg.get("shaping_horizon") != 100_000_000
            or cfg.get("budget_rounding") != "floor_full_rollouts" or cfg.get("recurrent_chunk_length") != 10):
        raise ValueError("Retain the full300x400,15epoch,1minibatch PPO and explicit floor budget")
    execution = cfg.get("execution", {})
    chunks = ppo["num_envs"] * ppo["rollout_length"] // cfg["recurrent_chunk_length"]
    partition = execution.get("gradient_accumulation_chunks")
    if (type(partition) is not int or partition <= 0 or chunks % partition
            or execution.get("compact_rollout_observations") is not False
            or execution.get("deterministic_kernels") is not True):
        raise ValueError("Use valid full-batch gradient accumulation with float32 vector observations")
    validation = cfg["validation"]
    if (validation.get("interval_updates") != 16 or validation.get("episodes_per_role") != 8
            or validation.get("seed") != 20001 or cfg.get("evaluation_seed") != 30001
            or cfg.get("checkpoint_interval") != 16 or cfg.get("final_eval_episodes_per_role") != 100):
        raise ValueError("Retain independent validation and100episode-per-seat final testing")
    expected_agent = dict(hidden_sizes=[64, 64], input_scale=1., activation="relu", layer_norm_epsilon=1e-5,
                          feature_normalization=True, hidden_size=64)
    if cfg.get("agent") != expected_agent:
        raise ValueError("Use the validated LBF MLP64,64 plus GRU64 ego architecture")
    return dict(target_updates=833, actual_environment_steps=99_960_000, dropped_remainder_environment_steps=40_000)


def build_protocol(config_path):
    """Validate frozen policies before any GPU framework is imported."""
    config_path = local(config_path)
    cfg = read(config_path)
    budget = validate_configuration(cfg)
    from .fcp_manifest import validate_pool
    frozen = validate_pool(local(cfg["selected_pool"]))
    pool, partners = frozen["pool"], frozen["partners"]
    if pool.get("method") != "fcp" or pool.get("purpose") != "training_pool" or len(partners) != 36:
        raise ValueError("Ego requires the completed FCP36 training pool")
    if pool.get("environment") != cfg["environment"]:
        raise ValueError("Ego environment differs from the frozen FCP population")
    if {(p["member_id"], p["checkpoint_tag"]) for p in partners} != {
            (member, tag) for member in range(1, 13) for tag in ("init", "mid", "final")}:
        raise ValueError("FCP36 must contain every member's init/mid/final checkpoint")
    architecture = frozen["partner_architecture"]
    if (architecture.get("observation_dim") != 15 or architecture.get("critic_dim") != 30
            or architecture.get("action_dim") != 6):
        raise ValueError("Frozen LBF policy interface must expose15 observation,30 critic and6 actions")
    # Avoid dynamic globs: adding an unrelated module must not invalidate a run.
    names = ["lbf_gpu/__init__.py", "lbf_gpu/config.py", "lbf_gpu/environment.py", "lbf_gpu/agents.py",
             "lbf_gpu/inputs.py", "lbf_gpu/rewards.py", "lbf_gpu/training.py", "lbf_gpu/checkpoints.py",
             "lbf_gpu/ego_agents.py", "lbf_gpu/ego_training.py", "lbf_gpu/ego_checkpoints.py",
             "lbf_gpu/evaluation.py", "lbf_gpu/ego_evaluation.py", "lbf_gpu/fcp_manifest.py",
             "lbf_gpu/fcp_ego_protocol.py", "lbf_gpu/fcp_ego_runner.py",
             "hsp_gpu/__init__.py", "hsp_gpu/ego_training.py", "hsp_gpu/ego_agents.py",
             "hsp_gpu/training.py", "hsp_gpu/agents.py", "hsp_gpu/rewards.py", "hsp_gpu/execution.py",
             "hsp_gpu/deterministic_conv.py", "hsp_gpu/runner.py", "hsp_gpu/checkpoints.py",
             "hsp_gpu/ego_runner.py", "hsp_gpu/population_manifest.py",
             "scripts/run_lbf_fcp_ego.py", "scripts/gpu2_monitor.py", "scripts/run_nest_experiment1.py",
             "scripts/lbf-env.sh", "scripts/jaxaht-env.sh", "requirements-lbf-gpu.txt"]
    return dict(format=FORMAT, configuration=cfg, **budget, partners=partners,
                partner_architecture=architecture, partner_ids=[p["seed"] for p in partners],
                input_sha256={str(config_path): sha256(config_path), **frozen["input_sha256"]},
                source_sha256={str(ROOT / name): sha256(ROOT / name) for name in names},
                interpretation="FCP GPU LBF adaptation, not an author-provided LBF reproduction; training-pool evaluation only.")


def verify_files(protocol):
    for group in ("input_sha256", "source_sha256"):
        for path, expected in protocol[group].items():
            if sha256(local(path)) != expected:
                raise ValueError(f"Frozen input or source changed: {path}")


def summarize_evaluation(cells):
    """Aggregate actual food-completion outcomes by ego physical placement."""
    episodes = [episode for cell in cells for episode in cell["episodes"]]
    if not episodes:
        raise ValueError("Evaluation contains no episodes")
    def summarize(rows):
        return dict(episodes=len(rows), successful_episodes=sum(bool(r["completed"]) for r in rows),
                    success_rate=sum(bool(r["completed"]) for r in rows) / len(rows),
                    mean_team_return=sum(r["team_return"] for r in rows) / len(rows),
                    mean_food_collected=sum(r["food_collected"] for r in rows) / len(rows))
    return dict(summary=summarize(episodes), by_ego_physical_agent={str(seat): summarize(
        [r for r in episodes if r["ego_physical_agent"] == seat]) for seat in (0, 1)})


def validate_completed(run, protocol):
    run = local(run)
    state = read(run / "status.json")
    if (state.get("status") != "complete" or state.get("target_complete") is not True
            or state.get("environment_steps") != protocol["actual_environment_steps"]
            or read(run / "latest_checkpoint.json").get("update") != protocol["target_updates"]
            or read(run / "protocol.json") != protocol):
        raise ValueError("Ego has not completed its frozen full training budget")
    checks = read(run / "validation.json")
    if any(checks.get(key) is not True for key in ("all_state_arrays_on_gpu", "frozen_partner_unchanged",
            "checkpoint_roundtrip", "export_roundtrip", "full_training_state_saved", "ego_parameters_changed")):
        raise ValueError("Completed ego lacks its required state/export integrity checks")
    result = dict(seed=protocol["configuration"]["seed"], run_dir=str(run),
                  environment_steps=state["environment_steps"], evaluations={})
    for filename, purpose in (("evaluation.json", "final_state_test"), ("evaluation_best.json", "validation_selected_model_test")):
        report = read(run / filename)
        count = protocol["configuration"]["final_eval_episodes_per_role"]
        if (report.get("purpose") != purpose or report.get("evaluation_seed") != protocol["configuration"]["evaluation_seed"]
                or [cell.get("partner_id") for cell in report.get("partners", [])] != protocol["partner_ids"]):
            raise ValueError("Final evaluation does not cover the frozen pool in order")
        steps = report.get("training_environment_steps")
        if (type(steps) is not int or not 0 < steps <= protocol["actual_environment_steps"]
                or purpose == "final_state_test" and steps != protocol["actual_environment_steps"]):
            raise ValueError("Evaluated model has the wrong training endpoint")
        for cell in report["partners"]:
            if len(cell.get("episodes", [])) != count * 2 or cell.get("all_arrays_on_gpu") is not True:
                raise ValueError("Final evaluation has missing episodes or GPU validation")
            for seat in (0, 1):
                episodes = [e for e in cell["episodes"] if e["ego_physical_agent"] == seat]
                if len(episodes) != count or any(not math.isfinite(e["team_return"]) for e in episodes):
                    raise ValueError("Final evaluation lacks a physical-seat sample")
        export = report["ego_export"]
        if sha256(local(export["path"])) != export["payload_sha256"] or sha256(local(export["metadata_path"])) != export["metadata_sha256"]:
            raise ValueError("Evaluated ego export changed")
        result["evaluations"][purpose] = dict(path=str(run / filename), sha256=sha256(run / filename), **report["summary"])
    return result
