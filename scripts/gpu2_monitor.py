"""Shared GPU 2 launch lock, memory budget and live monitoring (MiB)."""

import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
EXPECTED_PEAK = 2048
BASELINE_PEAK = 4096
RESERVE = 1024
REPORT_INTERVAL = 5.0


def now():
    return datetime.now(timezone.utc).isoformat()


def query(kind, fields, *, timeout=8):
    output = subprocess.check_output(
        ["nvidia-smi", "-i", "2", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True, timeout=timeout,
    )
    return list(csv.reader(output.splitlines(), skipinitialspace=True))


def require_monitored_cuda():
    """Check the launcher's UUID binding before allocating any training tensors."""
    (row,) = query("gpu", "index,uuid")
    index, uuid = row
    if (index != "2" or not uuid.startswith("GPU-") or
            uuid != os.environ.get("FASTAP_MONITORED_GPU_UUID") or
            uuid != os.environ.get("CUDA_VISIBLE_DEVICES")):
        raise RuntimeError("Launch CUDA training through the project's GPU 2 monitor")
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected physical GPU 2 as the only visible CUDA device")
    return uuid


def snapshot(expected_uuid=None):
    (row,) = query("gpu", "index,uuid,name,memory.total,memory.free")
    index, uuid, name, total, free = row
    if index != "2" or not uuid.startswith("GPU-") or (expected_uuid and uuid != expected_uuid):
        raise RuntimeError(f"Unexpected GPU 2 identity: {row}")
    processes = {}
    for pid, executable, used in query("compute-apps", "pid,process_name,used_gpu_memory"):
        processes[int(pid)] = {"executable": executable, "used_mib": int(used)}
    return dict(time=now(), physical_index=int(index), uuid=uuid, name=name, total_mib=int(total),
                free_mib=int(free), compute_processes=processes)


def belongs_to_project(pid, executable):
    # Check full command arguments only in memory; never log them.
    proc = Path("/proc") / str(pid)
    if executable.startswith(str(ROOT) + "/"):
        return True
    try:
        if proc.stat().st_uid != os.getuid():
            return False
        cwd = (proc / "cwd").readlink()
        if cwd == ROOT or ROOT in cwd.parents:
            return True
        return (str(ROOT) + "/").encode() in (proc / "cmdline").read_bytes()
    except FileNotFoundError as exc:
        # NVML may briefly list an exited process after its /proc entry is gone.
        # Accept its disappearance only when the device itself confirms it.
        deadline = time.monotonic() + 2.0
        while (remaining := deadline - time.monotonic()) > 0:
            rows = query("compute-apps", "pid", timeout=remaining)
            if all(int(pid_text) != pid for (pid_text,) in rows):
                return False
            time.sleep(min(0.2, remaining))
        raise RuntimeError(f"Cannot establish ownership of GPU process {pid}") from exc
    except PermissionError as exc:
        raise RuntimeError(f"Cannot establish ownership of GPU process {pid}") from exc


def project_processes(state, own_pid=None):
    return {
        pid: info["used_mib"] for pid, info in state["compute_processes"].items()
        if pid == own_pid or belongs_to_project(pid, info["executable"])
    }


def capacity(free, project_used, previous_cap):
    # Add project usage back before measuring external pressure; subtract it only once.
    cap = (free + project_used) // 2
    if previous_cap is not None:
        cap = min(cap, previous_cap)
    return cap, min(free, cap - project_used)


def pending_allocations(processes):
    """Reserve the declared peak even if another worker has only initialized CUDA."""
    reserved = 0
    smoke_script = str(ROOT / "scripts/qmix_lbf_smoke.py").encode()
    pp_switch_script = str(ROOT / "scripts/evaluate_pp_ego_switch.py").encode()
    cn_switch_script = str(ROOT / "scripts/evaluate_cn_ego_switch.py").encode()
    baseline_script = str(ROOT / "scripts/run_baseline.py").encode()
    fastap_script = str(ROOT / "scripts/train_fastap.py").encode()
    cooperation_script = str(ROOT / "scripts/train_lbf_cooperation.py").encode()
    pool_ego_script = str(ROOT / "scripts/train_lbf_pool_ego.py").encode()
    shared_pool_ego_script = str(ROOT / "scripts/train_pool_ego.py").encode()
    lbf_switch_script = str(ROOT / "scripts/evaluate_lbf_ego_switch.py").encode()
    nest_script = str(ROOT / "scripts/run_nest_experiment1.py").encode()
    brdiv_script = str(ROOT / "scripts/run_brdiv_pilot.py").encode()
    brdiv_ego_script = str(ROOT / "scripts/run_brdiv_ego.py").encode()
    jaxaht_script = str(ROOT / "scripts/run_jaxaht.py").encode()
    hsp_probe_script = str(ROOT / "scripts/check_hsp_gpu_env.py").encode()
    hsp_train_script = str(ROOT / "scripts/run_hsp_gpu.py").encode()
    hsp_ego_script = str(ROOT / "scripts/run_hsp_ego.py").encode()
    oc_population_script = str(ROOT / "scripts/run_overcooked_population.py").encode()
    oc_population_benchmark = str(ROOT / "scripts/benchmark_overcooked_population.py").encode()
    oc_unroll_benchmark = str(ROOT / "scripts/benchmark_overcooked_unroll.py").encode()
    oc_microbatch_math = str(ROOT / "scripts/diagnose_fcp_microbatch_math.py").encode()
    oc_parity_script = str(ROOT / "scripts/check_overcooked_parity.py").encode()
    oc_script_parity = str(ROOT / "scripts/check_overcooked_script_parity.py").encode()
    oc_script_eval = str(ROOT / "scripts/evaluate_overcooked_scripts.py").encode()
    oc_heldout_eval = str(ROOT / "scripts/evaluate_overcooked_heldout.py").encode()
    oc_script_response = str(ROOT / "scripts/run_overcooked_script_response.py").encode()
    oc_determinism = str(ROOT / "scripts/diagnose_hsp_ego_determinism.py").encode()
    lbf_train_script = str(ROOT / "scripts/run_lbf_hsp.py").encode()
    lbf_population_script = str(ROOT / "scripts/run_lbf_hsp_population.py").encode()
    lbf_crossplay_script = str(ROOT / "scripts/evaluate_lbf_hsp_crossplay.py").encode()
    lbf_ego_script = str(ROOT / "scripts/run_lbf_hsp_ego.py").encode()
    lbf_probe_script = str(ROOT / "scripts/check_lbf_gpu_env.py").encode()
    for pid, used in processes.items():
        try:
            args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if any(script in args for script in (baseline_script, fastap_script, cooperation_script, pool_ego_script,
                                             shared_pool_ego_script, lbf_switch_script, nest_script, brdiv_script,
                                             brdiv_ego_script, jaxaht_script, hsp_probe_script, hsp_train_script,
                                             hsp_ego_script, oc_population_script, oc_population_benchmark,
                                             oc_unroll_benchmark, oc_microbatch_math, oc_parity_script,
                                             oc_script_parity, oc_script_eval, oc_heldout_eval, oc_script_response,
                                             oc_determinism,
                                             lbf_train_script, lbf_probe_script, lbf_population_script,
                                             lbf_crossplay_script, lbf_ego_script)):
            flag = b"--expected-peak-mib"
            peak = int(args[args.index(flag) + 1]) if flag in args else BASELINE_PEAK
        elif smoke_script in args or pp_switch_script in args or cn_switch_script in args:
            peak = EXPECTED_PEAK
        else:
            continue
        reserved += max(0, peak - used)
    return reserved


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@contextmanager
def budget_ledger_lock():
    """Serialize ledger changes without holding or waiting for the launch lock."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS / ".gpu2-budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def reconcile_running_budget(state, project_used, previous_cap):
    """Recompute the local cap; publish reductions only when existing usage fits.

    Publishing a cap below current usage could make another monitor stop its
    own worker. The caller must first stop only its own worker, then retry with
    a fresh snapshot. If the remaining tasks still do not fit, leave the shared
    ledger unchanged; new launches independently recompute capacity and refuse.
    """
    with budget_ledger_lock():
        ledger = OUTPUTS / "gpu2_budget.json"
        budget = json.loads(ledger.read_text())
        if budget["uuid"] != state["uuid"]:
            raise RuntimeError("Existing budget refers to another GPU")
        cap, _ = capacity(state["free_mib"], project_used,
                          min(previous_cap, budget["budget_mib"]))
        if cap < budget["budget_mib"] and project_used <= cap:
            # Re-read and update under the same lock to preserve unrelated
            # fields and prevent a competing monitor from raising the cap.
            budget.update(budget_mib=cap, last_runtime_reduction_check=state["time"])
            write_json(ledger, budget)
        return cap


def stop(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def guarded_worker_command(python, worker_args, parent_pid=None):
    """Exec the worker only after binding its lifetime to this Linux monitor."""
    parent_pid = os.getpid() if parent_pid is None else parent_pid
    return [str(python), str(Path(__file__).resolve()), "--guard-parent", str(parent_pid),
            "--", str(python), *worker_args]


def guard_and_exec(parent_pid, command):
    """Fail closed if the monitor exits, including the setup/exec race.

    This runs in a fresh interpreter before importing any GPU framework. It
    avoids Python preexec_fn callbacks, which are unsafe in threaded launchers.
    PR_SET_PDEATHSIG survives an ordinary exec; the worker keeps the same PID.
    """
    if sys.platform != "linux" or parent_pid <= 0 or not command:
        raise RuntimeError("A Linux monitor parent and worker command are required")
    import ctypes
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    # Parent death before prctl is not delivered retrospectively. After prctl,
    # the kernel supplies SIGTERM even if the parent dies just before exec.
    if os.getppid() != parent_pid:
        os._exit(128 + signal.SIGTERM)
    os.execvpe(command[0], command, os.environ)


def launch(run_dir, lock, worker_args, expected_peak, *, python=None):
    python = Path(python) if python is not None else ROOT / "envs/epymarl/bin/python"
    if not python.is_file() or os.environ.get("FASTAP_ROOT") != str(ROOT):
        raise RuntimeError("Set up the project Python environment and source its environment script first")
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"Run directory must be empty: {run_dir}")
    state = snapshot()
    project = project_processes(state)
    used_before = sum(project.values())
    ledger = OUTPUTS / "gpu2_budget.json"
    with budget_ledger_lock():
        if ledger.exists():
            budget = json.loads(ledger.read_text())
            if budget["uuid"] != state["uuid"]:
                raise RuntimeError("Existing budget refers to another GPU")
        else:
            if project:
                raise RuntimeError("An active project GPU job exists without a recorded shared budget")
            budget = {"uuid": state["uuid"], "initial_snapshot": state}
        cap, headroom = capacity(state["free_mib"], used_before, budget.get("budget_mib"))
        pending = pending_allocations(project)
        headroom -= pending
        if headroom < expected_peak + RESERVE:
            raise RuntimeError(f"Insufficient headroom: {headroom} MiB (project uses {used_before}/{cap} MiB)")
        run_dir.mkdir(parents=True, exist_ok=True)
        budget.update(budget_mib=cap, last_launch_check=state["time"])
        write_json(ledger, budget)
    report = {"initial_snapshot": state, "budget_mib": cap, "estimated_peak_mib": expected_peak,
              "initial_project_processes_mib": project, "initial_headroom_mib": headroom,
              "initial_pending_smoke_allocations_mib": pending,
              "reserve_mib": RESERVE, "sampled_process_peak_mib": 0,
              "sampled_project_peak_mib": used_before, "samples": 0,
              "monitor_pid": os.getpid(), "status": "starting",
              "effective_budget_mib": cap,
              "report_interval_seconds": REPORT_INTERVAL,
              "worker_parent_death_signal": "SIGTERM"}
    write_json(run_dir / "monitor.json", report)
    cmd = guarded_worker_command(python, worker_args)
    child = subprocess.Popen(cmd, cwd=ROOT, start_new_session=True,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": state["uuid"],
                                  "FASTAP_MONITORED_GPU_UUID": state["uuid"],
                                  "FASTAP_MONITORED_PROJECT_BUDGET_MIB": str(cap),
                                  "FASTAP_EXPECTED_PEAK_MIB": str(expected_peak),
                                  "FASTAP_GPU_TOTAL_MIB": str(state["total_mib"])})
    report["pid"] = child.pid
    try:
        report["status"] = "running"
        write_json(run_dir / "monitor.json", report)
        next_report = time.monotonic() + REPORT_INTERVAL
        while child.poll() is None:
            current = snapshot(state["uuid"])
            processes = project_processes(current, child.pid)
            used = processes.get(child.pid, 0)
            total_used = sum(processes.values())
            if used and not lock.closed:
                lock.close()
            report["samples"] += 1
            report["sampled_process_peak_mib"] = max(report["sampled_process_peak_mib"], used)
            report["sampled_project_peak_mib"] = max(report["sampled_project_peak_mib"], total_used)
            report.update(last_sample_at=current["time"],
                          last_process_mib=used, last_project_mib=total_used,
                          last_free_mib=current["free_mib"])
            cap = reconcile_running_budget(current, total_used, cap)
            report["effective_budget_mib"] = cap
            if used > expected_peak or total_used > cap or current["free_mib"] < RESERVE:
                report["resource_pressure"] = True
                stop(child)  # Never stop other project workers to lower the cap.
                try:
                    after_stop = snapshot(state["uuid"])
                    remaining = sum(project_processes(after_stop).values())
                    cap = reconcile_running_budget(after_stop, remaining, cap)
                    report.update(effective_budget_mib=cap,
                                  project_mib_after_own_worker_stop=remaining,
                                  shared_reduction_deferred=remaining > cap)
                except BaseException as exc:
                    report["after_stop_budget_check_error"] = str(exc)
                raise RuntimeError(f"GPU limit reached: worker {used}/{expected_peak} MiB, "
                                   f"project {total_used}/{cap} MiB, free {current['free_mib']} MiB")
            sampled_at = time.monotonic()
            if sampled_at >= next_report:
                write_json(run_dir / "monitor.json", report)
                next_report = sampled_at + REPORT_INTERVAL
            time.sleep(0.25)
    except BaseException as exc:
        report["error"] = str(exc) or type(exc).__name__
        stop(child)
        raise
    finally:
        report.update(finished_at=now(), returncode=child.returncode,
                      status="failed" if "error" in report or child.returncode else "complete")
        write_json(run_dir / "monitor.json", report)
    if child.returncode:
        raise SystemExit(child.returncode)


def run_monitored(run_dir, worker_args, expected_peak, *, python=None):
    run_dir = Path(run_dir).resolve()
    if OUTPUTS not in run_dir.parents:
        raise ValueError("run_dir must be inside project outputs/")
    if expected_peak <= 0:
        raise ValueError("Estimated GPU peak must be positive")
    OUTPUTS.mkdir(exist_ok=True)
    with (OUTPUTS / ".gpu2.lock").open("a") as lock:
        # Serialize starts until this PID becomes visible or exits. A subsequent
        # launch can then count any of this run's expected peak still pending.
        fcntl.flock(lock, fcntl.LOCK_EX)
        signal.signal(signal.SIGTERM, interrupt)
        if python is None:
            launch(run_dir, lock, worker_args, expected_peak)
        else:
            launch(run_dir, lock, worker_args, expected_peak, python=python)


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


if __name__ == "__main__":
    if len(sys.argv) < 6 or sys.argv[1] != "--guard-parent" or sys.argv[3] != "--":
        raise SystemExit("Private GPU monitor worker guard; use a project training launcher")
    guard_and_exec(int(sys.argv[2]), sys.argv[4:])
