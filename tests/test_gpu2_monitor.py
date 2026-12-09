import os
import sys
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
