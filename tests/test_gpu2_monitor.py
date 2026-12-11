import os
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from scripts import gpu2_monitor as monitor
from scripts import run_nest_experiment1 as nest_launcher


class GPUBackendSelectionTests(unittest.TestCase):
    def setUp(self):
        self.fake_jax = ModuleType("jax")
        self.fake_jax.default_backend = Mock(return_value="gpu")
        self.fake_jax.devices = Mock(return_value=[object()])
        self.state = {"total_mib": 97887}
        patches = (
            patch.dict(sys.modules, {"jax": self.fake_jax}),
            patch.dict(os.environ, {
                "FASTAP_MONITORED_GPU_UUID": "GPU-test-physical-2",
                "CUDA_VISIBLE_DEVICES": "GPU-test-physical-2",
                "FASTAP_EXPECTED_PEAK_MIB": "8192",
            }),
            patch.object(nest_launcher, "snapshot", return_value=self.state),
        )
        for active_patch in patches:
            active_patch.start()
            self.addCleanup(active_patch.stop)

    def test_default_launcher_only_enables_cuda(self):
        jax, state = nest_launcher.initialize_gpu()
        self.assertIs(jax, self.fake_jax)
        self.assertIs(state, self.state)
        self.assertEqual(os.environ["JAX_PLATFORMS"], "cuda")
        self.fake_jax.default_backend.assert_called_once_with()
        self.fake_jax.devices.assert_called_once_with()

    def test_host_callbacks_enable_cpu_but_require_gpu_default(self):
        jax, _ = nest_launcher.initialize_gpu(allow_host_callbacks=True)
        self.assertIs(jax, self.fake_jax)
        self.assertEqual(os.environ["JAX_PLATFORMS"], "cuda,cpu")
        self.fake_jax.default_backend.assert_called_once_with()
        self.fake_jax.devices.assert_called_once_with()

    def test_host_callbacks_do_not_allow_cpu_training_fallback(self):
        self.fake_jax.default_backend.return_value = "cpu"
        with self.assertRaisesRegex(RuntimeError, "physical GPU 2"):
            nest_launcher.initialize_gpu(allow_host_callbacks=True)

    def test_benchmark_allocator_keeps_same_admitted_process_budget(self):
        os.environ["FASTAP_EXPECTED_PEAK_MIB"] = "1536"
        nest_launcher.initialize_gpu(allocator_overhead_mib=768)
        pool = float(os.environ["XLA_CLIENT_MEM_FRACTION"]) * self.state["total_mib"]
        self.assertAlmostEqual(pool + 768, 1536)
        self.assertEqual(os.environ["FASTAP_EXPECTED_PEAK_MIB"], "1536")
        self.assertEqual(os.environ["FASTAP_ALLOCATOR_OVERHEAD_MIB"], "768")

    def test_allocator_rejects_insufficient_context_reserve(self):
        with self.assertRaisesRegex(ValueError, "768 MiB"):
            nest_launcher.initialize_gpu(allocator_overhead_mib=512)


class ProcessOwnershipTests(unittest.TestCase):
    def test_lbf_workers_reserve_declared_peak_before_allocation(self):
        for name in ("run_lbf_hsp.py", "check_lbf_gpu_env.py", "run_lbf_hsp_population.py",
                     "evaluate_lbf_hsp_crossplay.py", "run_lbf_hsp_ego.py", "run_hsp_ego.py",
                     "run_overcooked_population.py"):
            script = str(monitor.ROOT / "scripts" / name).encode()
            cmdline = b"\0".join([b"python", script, b"--worker", b"--expected-peak-mib", b"1536"])
            with patch.object(monitor.Path, "read_bytes", return_value=cmdline):
                self.assertEqual(monitor.pending_allocations({41: 512}), 1024)

    def test_jaxaht_reserves_peak_before_full_allocation(self):
        script = str(monitor.ROOT / "scripts/run_jaxaht.py").encode()
        cmdline = b"\0".join([b"python", script, b"--worker", b"--expected-peak-mib", b"8192"])
        with patch.object(monitor.Path, "read_bytes", return_value=cmdline):
            self.assertEqual(monitor.pending_allocations({41: 512}), 7680)

    def test_brdiv_ego_reserves_peak_before_full_allocation(self):
        script = str(monitor.ROOT / "scripts/run_brdiv_ego.py").encode()
        cmdline = b"\0".join([b"python", script, b"--worker", b"--expected-peak-mib", b"8192"])
        with patch.object(monitor.Path, "read_bytes", return_value=cmdline):
            self.assertEqual(monitor.pending_allocations({41: 512}), 7680)

    def test_brdiv_reserves_peak_while_jax_is_initializing(self):
        script = str(monitor.ROOT / "scripts/run_brdiv_pilot.py").encode()
        cmdline = b"\0".join([b"python", script, b"--worker", b"--expected-peak-mib", b"8192"])
        with patch.object(monitor.Path, "read_bytes", return_value=cmdline):
            self.assertEqual(monitor.pending_allocations({41: 512}), 7680)

    def test_nest_reserves_peak_while_jax_is_initializing(self):
        script = str(monitor.ROOT / "scripts/run_nest_experiment1.py").encode()
        cmdline = b"\0".join([b"python", script, b"--worker", b"--expected-peak-mib", b"8192"])
        with patch.object(monitor.Path, "read_bytes", return_value=cmdline):
            self.assertEqual(monitor.pending_allocations({41: 512}), 7680)

    def test_fastap_reserves_its_declared_peak_until_cuda_has_allocated_it(self):
        script = str(monitor.ROOT / "scripts/train_fastap.py").encode()
        cmdline = b"\0".join([b"python", script, b"--worker", b"--expected-peak-mib", b"6000"])
        with patch.object(monitor.Path, "read_bytes", return_value=cmdline):
            self.assertEqual(monitor.pending_allocations({41: 1024}), 4976)

    def test_exited_pid_remains_in_first_device_query(self):
        state = {"compute_processes": {
            41: {"executable": "[Not Found]", "used_mib": 200},
            42: {"executable": "python", "used_mib": 300},
        }}
        with patch.object(monitor.Path, "stat", side_effect=FileNotFoundError), \
             patch.object(monitor, "query", side_effect=[[["41"], ["42"]], [["42"]]]) as query, \
             patch.object(monitor.time, "sleep"):
            self.assertEqual(monitor.project_processes(state, own_pid=42), {42: 300})
        self.assertEqual(query.call_count, 2)

    def test_persistent_unaccounted_pid_blocks_monitor(self):
        with patch.object(monitor.Path, "stat", side_effect=FileNotFoundError), \
             patch.object(monitor, "query", return_value=[["41"]]) as query, \
             patch.object(monitor.time, "monotonic", side_effect=[1, 1, 2, 3]), \
             patch.object(monitor.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "ownership of GPU process 41"):
                monitor.belongs_to_project(41, "[Not Found]")
        self.assertEqual([call.kwargs["timeout"] for call in query.call_args_list], [2, 1])

    def test_unreadable_process_blocks_immediately(self):
        with patch.object(monitor.Path, "stat", side_effect=PermissionError), \
             patch.object(monitor, "query") as query:
            with self.assertRaisesRegex(RuntimeError, "ownership of GPU process 41"):
                monitor.belongs_to_project(41, "python")
        query.assert_not_called()


class MonitorLifetimeTests(unittest.TestCase):
    def setUp(self):
        temporary_root = monitor.ROOT / ".tmp" / "gpu2-monitor-tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    @staticmethod
    def process_running(pid):
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except FileNotFoundError:
            return False
        return stat.rsplit(")", 1)[1].split()[0] != "Z"

    @unittest.skipUnless(sys.platform == "linux", "Parent death protection uses Linux prctl")
    def test_guard_rejects_a_parent_that_died_before_registration(self):
        marker = self.directory / "should-not-run"
        command = monitor.guarded_worker_command(
            sys.executable, ["-c", "from pathlib import Path; import sys; Path(sys.argv[1]).touch()", str(marker)],
            parent_pid=os.getpid() + 1_000_000)
        result = subprocess.run(command, cwd=monitor.ROOT, timeout=5, check=False)
        self.assertEqual(result.returncode, 128 + signal.SIGTERM)
        self.assertFalse(marker.exists())

    @unittest.skipUnless(sys.platform == "linux", "Parent death protection uses Linux prctl")
    def test_exec_worker_exits_when_monitor_parent_is_killed(self):
        ready, terminated = self.directory / "ready", self.directory / "terminated"
        worker = """import os, signal, sys, time
from pathlib import Path
def stopped(signum, frame):
    Path(sys.argv[2]).write_text(str(signum))
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stopped)
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(60)
"""
        parent_code = """import subprocess, sys, time
from scripts.gpu2_monitor import guarded_worker_command
subprocess.Popen(guarded_worker_command(sys.executable, sys.argv[1:]), start_new_session=True)
time.sleep(60)
"""
        parent = subprocess.Popen([sys.executable, "-c", parent_code, "-c", worker, str(ready), str(terminated)],
                                  cwd=monitor.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        child_pid = None
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue(ready.exists(), "guarded worker did not start")
            child_pid = int(ready.read_text())
            parent.kill()  # Only the disposable parent process created above.
            parent.wait(timeout=5)
            deadline = time.monotonic() + 5
            while not terminated.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue(terminated.exists(), "worker survived its monitor parent")
            self.assertEqual(int(terminated.read_text()), signal.SIGTERM)
            while self.process_running(child_pid) and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertFalse(self.process_running(child_pid), "worker received SIGTERM but did not exit")
        finally:
            if parent.poll() is None:
                parent.kill()
            parent.wait(timeout=5)
            if child_pid is not None:
                # Clean up only this test's isolated process group if a failing
                # implementation left its worker alive. A zombie needs no kill.
                if self.process_running(child_pid):
                    try:
                        os.killpg(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_live_report_is_persisted_before_worker_exit(self):
        run_dir = self.directory / "run"
        state = {"time": "2026-12-09T00:00:00Z", "uuid": "GPU-test", "free_mib": 50000,
                 "total_mib": 97887, "compute_processes": {}}
        child = Mock(pid=41, returncode=0)
        child.poll.side_effect = [None, None, 0]
        lock = Mock(closed=False)
        live_reports = []
        def read_live_report(_):
            live_reports.append(json.loads((run_dir / "monitor.json").read_text()))
        with patch.dict(os.environ, {"FASTAP_ROOT": str(monitor.ROOT)}), \
             patch.object(monitor, "OUTPUTS", self.directory), \
             patch.object(monitor, "snapshot", return_value=state), \
             patch.object(monitor, "project_processes", side_effect=[{}, {41: 1024}, {41: 1280}]), \
             patch.object(monitor, "pending_allocations", return_value=0), \
             patch.object(monitor.subprocess, "Popen", return_value=child) as start, \
             patch.object(monitor.time, "monotonic", side_effect=[0., 6., 7.]), \
             patch.object(monitor.time, "sleep", side_effect=read_live_report):
            monitor.launch(run_dir, lock, ["worker.py"], 1536, python=Path(sys.executable))
        self.assertEqual(live_reports[0]["status"], "running")
        self.assertNotIn("finished_at", live_reports[0])
        self.assertEqual(live_reports[0]["samples"], 1)
        self.assertEqual(live_reports[0]["sampled_process_peak_mib"], 1024)
        self.assertEqual(live_reports[0]["last_sample_at"], state["time"])
        self.assertEqual(live_reports[0]["monitor_pid"], os.getpid())
        final = json.loads((run_dir / "monitor.json").read_text())
        self.assertEqual(final["samples"], 2)
        self.assertEqual(final["sampled_process_peak_mib"], 1280)
        self.assertEqual(final["status"], "complete")
        self.assertEqual(start.call_args.args[0], monitor.guarded_worker_command(sys.executable, ["worker.py"]))
        self.assertTrue(start.call_args.kwargs["start_new_session"])

    def budget_fixture(self):
        ledger = self.directory / "gpu2_budget.json"
        monitor.write_json(ledger, {"uuid": "GPU-test", "budget_mib": 10824,
                                    "unrelated_field": {"keep": "this"}})
        state = {"time": "2026-12-09T00:00:00Z", "uuid": "GPU-test", "free_mib": 4000}
        return ledger, state

    def test_runtime_cap_reduces_without_expansion_or_metadata_loss(self):
        ledger, state = self.budget_fixture()
        with patch.object(monitor, "OUTPUTS", self.directory):
            self.assertEqual(monitor.reconcile_running_budget(state, 2000, 10824), 3000)
            # An old local cap and newly freed GPU memory cannot undo a decrease.
            self.assertEqual(monitor.reconcile_running_budget({**state, "free_mib": 50000}, 2000, 10824), 3000)
        saved = json.loads(ledger.read_text())
        self.assertEqual(saved["budget_mib"], 3000)
        self.assertEqual(saved["unrelated_field"], {"keep": "this"})
        self.assertEqual(saved["last_runtime_reduction_check"], state["time"])

    def test_shared_reduction_waits_until_existing_usage_fits(self):
        ledger, state = self.budget_fixture()
        with patch.object(monitor, "OUTPUTS", self.directory):
            cap = monitor.reconcile_running_budget({**state, "free_mib": 1000}, 3000, 10824)
            self.assertEqual(cap, 2000)
            self.assertEqual(json.loads(ledger.read_text())["budget_mib"], 10824)
            # Even after our small worker exits, don't stop larger existing tasks.
            self.assertEqual(monitor.reconcile_running_budget({**state, "free_mib": 1500}, 2500, cap), 2000)
            self.assertEqual(json.loads(ledger.read_text())["budget_mib"], 10824)
            # A later safe snapshot can finally publish the conservative cap.
            self.assertEqual(monitor.reconcile_running_budget({**state, "free_mib": 2200}, 1800, cap), 2000)
            self.assertEqual(json.loads(ledger.read_text())["budget_mib"], 2000)

    def test_competing_monitors_cannot_raise_the_shared_cap(self):
        from concurrent.futures import ThreadPoolExecutor
        ledger, state = self.budget_fixture()
        def reconcile(index):
            return monitor.reconcile_running_budget(
                {**state, "free_mib": 4000 if index % 2 else 8000}, 2000, 10824)
        with patch.object(monitor, "OUTPUTS", self.directory), ThreadPoolExecutor(max_workers=4) as executor:
            values = list(executor.map(reconcile, range(80)))
        self.assertTrue(all(value in (3000, 5000) for value in values))
        saved = json.loads(ledger.read_text())
        self.assertEqual(saved["budget_mib"], 3000)
        self.assertEqual(saved["unrelated_field"], {"keep": "this"})

    def test_pressure_stops_own_worker_before_lowering_other_monitors_budget(self):
        ledger, state = self.budget_fixture()
        state.update(total_mib=97887, compute_processes={})
        initial = {**state, "free_mib": 50000}
        pressured = {**state, "free_mib": 2000}
        after_stop = {**state, "free_mib": 3500}
        child = Mock(pid=41, returncode=-signal.SIGTERM)
        child.poll.return_value = None
        observed_at_stop = []
        def stop_own(received):
            self.assertIs(received, child)
            observed_at_stop.append(json.loads(ledger.read_text())["budget_mib"])
        with patch.dict(os.environ, {"FASTAP_ROOT": str(monitor.ROOT)}), \
             patch.object(monitor, "OUTPUTS", self.directory), \
             patch.object(monitor, "snapshot", side_effect=[initial, pressured, after_stop]), \
             patch.object(monitor, "project_processes", side_effect=[{99: 2500}, {99: 2500, 41: 1500}, {99: 2500}]), \
             patch.object(monitor, "pending_allocations", return_value=0), \
             patch.object(monitor.subprocess, "Popen", return_value=child), \
             patch.object(monitor, "stop", side_effect=stop_own):
            with self.assertRaisesRegex(RuntimeError, "GPU limit reached"):
                monitor.launch(self.directory / "run", Mock(closed=False), ["worker.py"], 1536, python=Path(sys.executable))
        self.assertEqual(observed_at_stop[0], 10824)
        self.assertEqual(json.loads(ledger.read_text())["budget_mib"], 3000)
        report = json.loads((self.directory / "run/monitor.json").read_text())
        self.assertTrue(report["resource_pressure"])
        self.assertEqual(report["effective_budget_mib"], 3000)
        self.assertEqual(report["project_mib_after_own_worker_stop"], 2500)
        self.assertFalse(report["shared_reduction_deferred"])
        self.assertEqual(report["status"], "failed")
