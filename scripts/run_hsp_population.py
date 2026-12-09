"""Persistent, sequential HSP S1 population queue; never allocates a GPU itself.

Every training/evaluation subprocess uses the project's GPU admission monitor.
Run in a detached process after sourcing scripts/hsp-env.sh. A failed candidate
stops the queue; --retry-failed explicitly resumes from a verified checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hsp_gpu import HSP_SOURCE_COMMIT, IMPLEMENTATION_VERSION
from scripts.gpu2_monitor import guarded_worker_command, stop

FORMAT = "hsp-gpu-population-v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def local_path(path, parent=ROOT):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if path != parent and parent not in path.parents:
        raise ValueError(f"Path must remain within {parent}: {path}")
    return path


def load_configuration(config_path, pool_dir):
    config = read_json(local_path(config_path))
    if not config or config.get("format") != FORMAT:
        raise ValueError("Unsupported population configuration")
    seeds = config.get("seeds", [])
    if not seeds or any(type(seed) is not int or seed < 1 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Provide unique positive integer seeds")
    for name in ("steps_per_candidate", "expected_peak_mib", "evaluation_episodes_per_placement", "selection_size"):
        if type(config.get(name)) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["evaluation_episodes_per_placement"] > 128 or config["selection_size"] > len(seeds):
        raise ValueError("Invalid evaluation or selection size")
    if config.get("allocator_overhead_mib") not in (768, 1024):
        raise ValueError("Unsupported allocator overhead")
    base_path = local_path(config["base_config"])
    base = read_json(base_path)
    if (not base or base.get("implementation") != IMPLEMENTATION_VERSION or
            base.get("layout") != "random3" or base.get("horizon") != 400 or
            base.get("stage") != "stage1_one_biased_adaptive_pair"):
        raise ValueError("Expected the pinned Counter Circuit S1 base configuration")
    per_update = base["ppo"]["num_envs"] * base["ppo"]["rollout_length"]
    if base["total_environment_steps"] != config["steps_per_candidate"] or config["steps_per_candidate"] % per_update:
        raise ValueError("Population target must equal the base target and contain whole updates")
    for seed, entry in config.get("existing_runs", {}).items():
        if int(seed) not in seeds:
            raise ValueError("Existing run seed is outside the queue")
        local_path(entry["train_dir"], parent=pool_dir)
        if entry.get("resume_from"):
            local_path(entry["resume_from"], parent=ROOT / "outputs")
    return config, base


@contextmanager
def queue_lock(pool_dir):
    pool_dir.mkdir(parents=True, exist_ok=True)
    with (pool_dir / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another population queue already owns this directory") from exc
        yield


def process_matches(pid, run_dir):
    """Do not mistake a recycled PID or unrelated process for our launcher."""
    try:
        process = Path("/proc") / str(int(pid))
        if process.stat().st_uid != os.getuid():
            return False
        stat = (process / "stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] == "Z":
            return False
        arguments = (process / "cmdline").read_bytes().split(b"\0")
        script_names = {str(ROOT / "scripts/run_hsp_gpu.py").encode()}
        directory = Path(run_dir).resolve()
        run_names = {str(directory).encode()}
        if (process / "cwd").readlink() == ROOT:
            script_names.update((b"scripts/run_hsp_gpu.py", b"./scripts/run_hsp_gpu.py"))
            if ROOT in directory.parents:
                relative = str(directory.relative_to(ROOT)).encode()
                run_names.update((relative, b"./" + relative))
        return any(value in arguments for value in script_names) and any(value in arguments for value in run_names)
    except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, TypeError):
        return False


def latest_monitor(run_dir):
    paths = sorted(Path(run_dir).glob("launches/*/monitor.json"))
    if not paths:
        return None, None
    return paths[-1], read_json(paths[-1])


def compatible_effective(configuration, base, seed):
    required = {"implementation": IMPLEMENTATION_VERSION, "hsp_source_commit": HSP_SOURCE_COMMIT,
                "stage": base["stage"], "layout": base["layout"], "horizon": base["horizon"],
                "seed": seed, "purpose": "stage1_gpu_port_training"}
    if any(configuration.get(key) != value for key, value in required.items()):
        return False
    if configuration.get("agent") != base["agent"]:
        return False
    # Effective PPO includes explicit default epsilon/floor fields in addition
    # to the base JSON. All configured values must match on a resume.
    if any(configuration.get("ppo", {}).get(key) != value for key, value in base["ppo"].items()):
        return False
    expected_defaults = {"value_norm_epsilon": 1e-5, "value_norm_variance_floor": 1e-2}
    if any(configuration.get("ppo", {}).get(key) != base["ppo"].get(key, value)
           for key, value in expected_defaults.items()):
        return False
    return base.get("hidden_weights") is None or configuration.get("hidden_weights") == base["hidden_weights"]


def verify_payload(path, metadata):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != metadata.get("payload_sha256"):
        raise ValueError(f"Payload checksum mismatch: {path}")


def valid_checkpoint(path, base, seed, target, expected_config_hash=None):
    path = local_path(path, parent=ROOT / "outputs")
    meta = read_json(str(path) + ".json")
    if not meta or meta.get("format") != IMPLEMENTATION_VERSION or meta.get("upstream_commit") != HSP_SOURCE_COMMIT:
        raise ValueError("Checkpoint format/source mismatch")
    configuration = meta["config"]
    if meta.get("config_sha256") != digest(configuration) or not compatible_effective(configuration, base, seed):
        raise ValueError("Checkpoint belongs to another seed/configuration")
    if expected_config_hash is not None and meta["config_sha256"] != expected_config_hash:
        raise ValueError("Checkpoint changed the candidate's effective configuration or hidden weights")
    steps = meta["environment_steps"]
    per_update = base["ppo"]["num_envs"] * base["ppo"]["rollout_length"]
    if type(steps) is not int or not 0 < steps <= target or meta["update_count"] * per_update != steps:
        raise ValueError("Checkpoint does not have resumable counters")
    verify_payload(path, meta)
    return steps


def latest_valid_checkpoint(candidate_dir, base, seed, target, external=None, expected_config_hash=None):
    paths = list(candidate_dir.glob("train_*/checkpoints/*.msgpack"))
    if external:
        paths.append(Path(external))
    valid = []
    rejected = []
    for path in paths:
        try:
            valid.append((valid_checkpoint(path, base, seed, target, expected_config_hash), path))
        except (ValueError, KeyError, OSError, TypeError) as exc:
            rejected.append({"path": str(path), "error": str(exc)})
    return (str(max(valid, key=lambda item: item[0])[1]) if valid else None), rejected


def validate_training(run_dir, base, seed, target):
    run_dir = local_path(run_dir, parent=ROOT / "outputs")
    result = read_json(run_dir / "result.json")
    provenance = read_json(run_dir / "config.json")
    per_update = base["ppo"]["num_envs"] * base["ppo"]["rollout_length"]
    if (not result or result.get("status") != "complete" or result.get("environment_steps") != target or
            result.get("update_count") != target // per_update or not result.get("all_state_on_gpu") or
            not provenance or not compatible_effective(provenance["configuration"], base, seed)):
        raise ValueError(f"Training result is incomplete or incompatible: {run_dir}")
    paths = [run_dir / "agents" / f"role_{role}.msgpack" for role in range(2)]
    for role, path in enumerate(paths):
        metadata = read_json(str(path) + ".json")
        if (not metadata or metadata.get("format") != IMPLEMENTATION_VERSION + "-agent" or
                metadata.get("role") != role or metadata.get("provenance", {}).get("configuration") != provenance["configuration"] or
                metadata.get("provenance", {}).get("target_environment_steps") != target):
            raise ValueError(f"Agent metadata mismatch: {path}")
        verify_payload(path, metadata)
    return [str(path) for path in paths]


def validate_evaluation(path, agent_paths, config):
    report = read_json(path)
    if (not report or not report.get("all_arrays_on_gpu") or not report.get("shared_reward_counted_once") or
            report.get("horizon") != 400 or report.get("seed") != config["evaluation_seed"] or
            report.get("episodes_per_placement") != config["evaluation_episodes_per_placement"]):
        raise ValueError("Evaluation configuration/result mismatch")
    for role, model in enumerate(agent_paths):
        entry = report["exports"][role]
        meta = read_json(model + ".json")
        if (Path(entry["path"]).resolve() != Path(model).resolve() or entry.get("role") != role or
                entry.get("payload_sha256") != meta["payload_sha256"]):
            raise ValueError("Evaluation used different candidate parameters")
    for name in ("learned_stochastic", "learned_greedy", "role0_random", "role0_stay"):
        placements = report["conditions"][name]["placements"]
        for player in range(2):
            entry = placements[f"role0_player{player}"]
            if (entry["episodes"] != config["evaluation_episodes_per_placement"] or
                    not entry["all_complete_episodes"] or not entry["all_finite"]):
                raise ValueError("Evaluation contains incomplete/nonfinite episodes")
    return report


class PopulationQueue:
    def __init__(self, pool_dir, config_path, retry_failed=False, poll_seconds=5):
        self.pool_dir = local_path(pool_dir, parent=ROOT / "outputs")
        if self.pool_dir == ROOT / "outputs":
            raise ValueError("Use a dedicated population subdirectory")
        self.config, self.base = load_configuration(config_path, self.pool_dir)
        self.retry_failed, self.poll_seconds = retry_failed, poll_seconds
        self.child = None
        self.adopted_monitor = None
        self.active_seed = None
        self.stage = "initializing"
        self.ledger = {"format": FORMAT, "candidates": {}}

    def freeze(self):
        frozen = {"format": FORMAT, "configuration": self.config, "base_configuration": self.base}
        frozen["sha256"] = digest(frozen)
        path = self.pool_dir / "frozen_config.json"
        old = read_json(path)
        if old is not None and old != frozen:
            raise ValueError("Population configuration changed; use another output directory")
        if old is None:
            write_json(path, frozen)
        self.frozen_hash = frozen["sha256"]
        self.base_path = self.pool_dir / "base_config.json"
        write_json(self.base_path, self.base)
        self.ledger = read_json(self.pool_dir / "ledger.json", self.ledger)
        if self.ledger.get("config_sha256", self.frozen_hash) != self.frozen_hash:
            raise ValueError("Queue ledger belongs to another configuration")
        self.ledger["config_sha256"] = self.frozen_hash
        source_paths = sorted((ROOT / "hsp_gpu").glob("*.py")) + [
            ROOT / "scripts/run_hsp_gpu.py", ROOT / "scripts/run_hsp_population.py",
            ROOT / "scripts/gpu2_monitor.py", ROOT / "scripts/run_nest_experiment1.py",
            ROOT / "requirements-hsp-gpu-env-lock.txt"]
        current_sources = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in source_paths}
        source_path = self.pool_dir / "source_snapshot.json"
        old_sources = read_json(source_path)
        if old_sources is None:
            git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
            old_sources = {"git_head_at_queue_start": git_head, "files": current_sources,
                           "scope": "Verified before queue-owned launches; an adopted run started earlier. File hashes, not git HEAD alone, identify working-tree code."}
            write_json(source_path, old_sources)
        self.sources = old_sources

    def verify_sources(self):
        for name, expected in self.sources["files"].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Source changed after queue initialization: {name}; use a reviewed new queue")

    def entry(self, seed):
        return self.ledger["candidates"].setdefault(str(seed), {"seed": seed, "status": "pending", "attempts": []})

    def heartbeat(self, run_dir=None, monitor=None, error=None):
        if error and run_dir is None and self.active_seed is not None:
            entry = self.entry(self.active_seed)
            run_dir = entry.get("evaluation_dir") if self.stage == "evaluating" else entry.get("training_dir")
        progress = read_json(Path(run_dir) / "progress.json", {}) if run_dir else {}
        complete = [item for item in self.ledger["candidates"].values() if item.get("status") == "complete"]
        done_steps = len(complete) * self.config["steps_per_candidate"]
        current = progress.get("environment_steps", 0)
        if self.stage == "evaluating":
            current = self.config["steps_per_candidate"]
        eta = progress.get("estimated_remaining_seconds")
        remaining_current = self.config["steps_per_candidate"] - current
        rate = eta / remaining_current if eta is not None and remaining_current > 0 else None
        state = {"format": FORMAT, "queue_pid": os.getpid(), "updated_at": now(), "status": "failed" if error else "running",
                 "stage": self.stage, "active_seed": self.active_seed, "active_run_dir": str(run_dir) if run_dir else None,
                 "completed_candidates": len(complete), "expected_candidates": len(self.config["seeds"]),
                 "completed_seeds": [item["seed"] for item in complete], "candidate_environment_steps": current,
                 "target_candidate_environment_steps": self.config["steps_per_candidate"],
                 "candidate_update": progress.get("update"), "target_candidate_updates": progress.get("target_updates"),
                 "trained_environment_steps": done_steps + current,
                 "target_population_environment_steps": len(self.config["seeds"]) * self.config["steps_per_candidate"],
                 "estimated_candidate_remaining_seconds": eta,
                 "estimated_population_training_remaining_seconds": (rate * (len(self.config["seeds"]) * self.config["steps_per_candidate"] - done_steps - current) if rate is not None else None),
                 "eta_excludes_future_compilation_evaluation_selection": True,
                 "monitor": monitor, "config_sha256": self.frozen_hash}
        if error:
            state["error"] = str(error)
        if self.stage == "complete" and not error:
            state["status"] = "complete"
        write_json(self.pool_dir / "progress.json", state)
        write_json(self.pool_dir / "status.json", state)
        write_json(self.pool_dir / "ledger.json", self.ledger)

    def wait_run(self, run_dir, owned=None):
        started = time.monotonic()
        while True:
            monitor_path, monitor = latest_monitor(run_dir)
            self.heartbeat(run_dir, monitor)
            status = read_json(run_dir / "status.json", {})
            provenance = read_json(run_dir / "config.json")
            if self.stage == "training" and provenance:
                configuration = provenance.get("configuration", {})
                if not compatible_effective(configuration, self.base, self.active_seed):
                    raise ValueError("Active training run has a different configuration")
                self.entry(self.active_seed).setdefault("effective_config_sha256", digest(configuration))
            if monitor and monitor.get("status") in ("complete", "failed"):
                if monitor.get("returncode") != 0 or monitor.get("status") != "complete":
                    raise RuntimeError(f"GPU monitor reported failure: {monitor_path}")
                if status.get("status") != "complete":
                    raise RuntimeError(f"Worker has no complete result: {run_dir}")
                if owned is not None and owned.wait(timeout=15) != 0:
                    raise RuntimeError("Monitored launcher exited with an error")
                return
            if owned is not None:
                if owned.poll() is not None:
                    raise RuntimeError(f"Launcher exited {owned.returncode} before a complete monitor record: {run_dir}")
            elif monitor:
                if not process_matches(monitor.get("monitor_pid"), run_dir):
                    # Atomic final JSON can trail child completion briefly.
                    time.sleep(.1)
                    _, latest = latest_monitor(run_dir)
                    if latest and latest.get("status") in ("complete", "failed"):
                        continue
                    raise RuntimeError(f"Adopted monitor is no longer alive: {run_dir}")
                self.adopted_monitor = (monitor["monitor_pid"], Path(run_dir))
            else:
                launch = read_json(run_dir.parent / "launch.json", {})
                launcher_pid = launch.get("launcher_pid", launch.get("pid"))
                if not process_matches(launcher_pid, run_dir) and time.monotonic() - started > 10:
                    raise RuntimeError(f"No active monitored launcher for adopted run: {run_dir}")
            time.sleep(self.poll_seconds)

    def launch(self, run_dir, action, extras):
        self.verify_sources()
        args = [str(ROOT / "scripts/run_hsp_gpu.py"), str(run_dir), "--action", action,
                "--expected-peak-mib", str(self.config["expected_peak_mib"]),
                "--allocator-overhead-mib", str(self.config["allocator_overhead_mib"]), *extras]
        command = guarded_worker_command(ROOT / "envs/hsp-gpu/bin/python", args)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with (run_dir.parent / f"{run_dir.name}.log").open("ab", buffering=0) as log:
            self.child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.entry(self.active_seed)["attempts"].append({"stage": action, "run_dir": str(run_dir),
                                                            "launcher_pid": self.child.pid, "started_at": now()})
            self.heartbeat(run_dir)
            try:
                self.wait_run(run_dir, self.child)
            finally:
                if self.child.poll() is None:
                    stop(self.child)
                self.child = None

    def fresh_attempt(self, seed, prefix):
        candidate_dir = self.pool_dir / f"seed_{seed:03d}"
        candidate_dir.mkdir(parents=True, exist_ok=True)
        number = 1
        while (candidate_dir / f"{prefix}_{number:03d}").exists():
            number += 1
        return candidate_dir / f"{prefix}_{number:03d}"

    def candidate(self, seed):
        self.active_seed = seed
        entry = self.entry(seed)
        existing = self.config.get("existing_runs", {}).get(str(seed), {})
        if entry.get("status") == "complete":
            agent_paths = validate_training(entry["training_dir"], self.base, seed, self.config["steps_per_candidate"])
            validate_evaluation(entry["evaluation_path"], agent_paths, self.config)
            return
        training = entry.get("training_dir") or existing.get("train_dir")
        training_dir = local_path(training, self.pool_dir) if training else None
        self.stage = "training"
        if training_dir is not None:
            entry.update(training_dir=str(training_dir), status="training")
            try:
                self.wait_run(training_dir)
                agent_paths = validate_training(training_dir, self.base, seed, self.config["steps_per_candidate"])
            except (ValueError, RuntimeError, OSError, KeyError):
                if not self.retry_failed:
                    raise
                # A user-requested retry may recover files, never compete with
                # an adopted live monitor or worker.
                _, monitor = latest_monitor(training_dir)
                if monitor and any(process_matches(monitor.get(key), training_dir) for key in ("monitor_pid", "pid")):
                    raise RuntimeError("Cannot retry while the previous run is still alive")
                training_dir = None
        if training_dir is None:
            previous = entry.get("training_dir")
            external = existing.get("resume_from")
            resume, rejected = latest_valid_checkpoint(self.pool_dir / f"seed_{seed:03d}", self.base, seed,
                                                      self.config["steps_per_candidate"], local_path(external) if external else None,
                                                      entry.get("effective_config_sha256"))
            if previous and not resume:
                raise RuntimeError("No compatible checkpoint for failed candidate; refusing silent restart")
            training_dir = self.fresh_attempt(seed, "train")
            entry.update(training_dir=str(training_dir), status="training", rejected_checkpoints=rejected,
                         resume_from=resume)
            extras = ["--config", str(self.base_path), "--seed", str(seed)]
            if resume:
                extras += ["--resume", resume]
            self.launch(training_dir, "train", extras)
            agent_paths = validate_training(training_dir, self.base, seed, self.config["steps_per_candidate"])
        entry["agent_paths"] = agent_paths
        self.stage = "evaluating"
        evaluation_dir = Path(entry["evaluation_dir"]) if entry.get("evaluation_dir") else None
        if evaluation_dir is not None:
            try:
                self.wait_run(evaluation_dir)
                validate_evaluation(evaluation_dir / "evaluation.json", agent_paths, self.config)
            except (ValueError, RuntimeError, KeyError, OSError):
                if not self.retry_failed:
                    raise
                _, monitor = latest_monitor(evaluation_dir)
                if monitor and any(process_matches(monitor.get(key), evaluation_dir) for key in ("monitor_pid", "pid")):
                    raise RuntimeError("Cannot retry while the previous evaluation is alive")
                evaluation_dir = None
        if evaluation_dir is None:
            evaluation_dir = self.fresh_attempt(seed, "eval")
            entry.update(evaluation_dir=str(evaluation_dir), status="evaluating")
            self.launch(evaluation_dir, "evaluate", ["--agent-dir", str(training_dir / "agents"),
                        "--seed", str(self.config["evaluation_seed"]),
                        "--eval-episodes", str(self.config["evaluation_episodes_per_placement"])])
            validate_evaluation(evaluation_dir / "evaluation.json", agent_paths, self.config)
        entry.update(status="complete", environment_steps=self.config["steps_per_candidate"],
                     evaluation_path=str(evaluation_dir / "evaluation.json"), finished_at=now())
        self.write_manifest()
        self.stage = "candidate_complete"
        self.heartbeat()

    def write_manifest(self):
        candidates = [dict(self.entry(seed)) for seed in self.config["seeds"] if self.entry(seed).get("status") == "complete"]
        manifest = {"format": FORMAT, "config_sha256": self.frozen_hash,
                    "base_config_sha256": digest(self.base), "source_snapshot": str(self.pool_dir / "source_snapshot.json"),
                    "expected_candidates": len(self.config["seeds"]), "completed_count": len(candidates),
                    "target_environment_steps": self.config["steps_per_candidate"],
                    "evaluation_seed": self.config["evaluation_seed"],
                    "evaluation_episodes_per_placement": self.config["evaluation_episodes_per_placement"],
                    "selection_seed": self.config.get("selection_seed", 0), "candidates": candidates}
        write_json(self.pool_dir / "manifest.json", manifest)

    def stop_adopted_on_interrupt(self):
        """Stop only the verified adopted monitor on an explicit interruption.

        Ordinary queue errors stop scheduling but leave this independent
        monitor responsible for its current run. Never signal an unrelated PID.
        """
        if self.adopted_monitor is None:
            return
        pid, run_dir = self.adopted_monitor
        if process_matches(pid, run_dir):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def run(self):
        if os.environ.get("FASTAP_ROOT") != str(ROOT):
            raise RuntimeError("Source scripts/hsp-env.sh before starting the queue")
        with queue_lock(self.pool_dir):
            self.freeze()
            try:
                self.write_manifest()
                for seed in self.config["seeds"]:
                    self.candidate(seed)
                self.active_seed = None
                self.stage = "selecting"
                self.heartbeat()
                self.verify_sources()
                from hsp_gpu.population_select import select_population
                select_population(self.pool_dir / "manifest.json", self.pool_dir / "selected", k=self.config["selection_size"])
                self.stage = "complete"
                self.heartbeat()
            except BaseException as exc:
                if self.child is not None:
                    stop(self.child)
                if isinstance(exc, KeyboardInterrupt):
                    self.stop_adopted_on_interrupt()
                if self.active_seed is not None:
                    self.entry(self.active_seed).update(status="failed", error=f"{type(exc).__name__}: {exc}")
                self.heartbeat(error=f"{type(exc).__name__}: {exc}")
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_dir", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    queue = PopulationQueue(args.pool_dir, args.config, args.retry_failed)
    if args.dry_run:
        print(json.dumps({"status": "configuration_valid", "pool_dir": str(queue.pool_dir),
                          "seeds": queue.config["seeds"], "target_environment_steps": queue.config["steps_per_candidate"]}))
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Queue received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    queue.run()


if __name__ == "__main__":
    main()
