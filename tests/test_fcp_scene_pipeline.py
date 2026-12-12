"""Host-only gates for ordering and GPU reservation registration."""
from pathlib import Path
import types
import unittest
from unittest.mock import patch

from scripts import run_fcp_scene_pipeline as pipeline
from scripts import register_lbf_fcp_monitor as registration


class PipelineGates(unittest.TestCase):
    def test_failed_upstream_never_releases_lbf(self):
        with patch.object(pipeline, 'read', return_value={'status': 'failed', 'error': 'bad evaluation'}):
            with self.assertRaisesRegex(RuntimeError, 'Overcooked suite stopped'):
                pipeline.upstream_ready(Path('unused'), {'pid': 123, 'start_ticks': 1})

    def test_partial_seed_completion_never_releases_lbf(self):
        with patch.object(pipeline, 'read', return_value={'status': 'complete', 'completed_seeds': [1, 2]}):
            with self.assertRaisesRegex(ValueError, 'omits a seed'):
                pipeline.upstream_ready(Path('unused'), None)

    def test_pid_reuse_does_not_look_like_running_training(self):
        with patch.object(pipeline, 'read', return_value={'status': 'running', 'controller_pid': 123}), \
             patch.object(pipeline, 'process_identity', return_value={'pid': 123, 'start_ticks': 2}):
            with self.assertRaisesRegex(RuntimeError, 'no longer alive'):
                pipeline.upstream_ready(Path('unused'), {'pid': 123, 'start_ticks': 1})

    def test_complete_status_still_waits_for_process_exit(self):
        status = {'status': 'complete', 'completed_seeds': [1, 2, 3], 'controller_pid': 123}
        protocol = {'protocols': {str(i): {'protocol': {}} for i in (1, 2, 3)}}
        with patch.object(pipeline, 'read', side_effect=[status, protocol]), \
             patch.object(pipeline, 'validate_completed', return_value={'status': 'complete'}) as validate, \
             patch.object(pipeline, 'process_identity', return_value={'pid': 123, 'start_ticks': 1}):
            self.assertIsNone(pipeline.upstream_ready(Path('unused'), {'pid': 123, 'start_ticks': 1}))
            self.assertEqual(validate.call_count, 3)

    def test_completed_suite_ignores_recycled_controller_pid(self):
        status = {'status': 'complete', 'completed_seeds': [1, 2, 3], 'controller_pid': 123}
        protocol = {'protocols': {str(i): {'protocol': {}} for i in (1, 2, 3)}}
        with patch.object(pipeline, 'read', side_effect=[status, protocol]), \
             patch.object(pipeline, 'validate_completed', return_value={'status': 'complete'}), \
             patch.object(pipeline, 'process_identity', return_value={'pid': 123, 'start_ticks': 2}):
            result = pipeline.upstream_ready(Path('unused'), {'pid': 123, 'start_ticks': 1})
            self.assertEqual(list(result), ['1', '2', '3'])

    def test_preview_cannot_release_lbf(self):
        stage = dict(name='overcooked_figures', status_file='unused', required_status={'status': 'complete'})
        with patch.object(pipeline, 'read', return_value={'status': 'complete', 'seeds': [1], 'preview': True}):
            with self.assertRaisesRegex(ValueError, 'complete three-seed figures'):
                pipeline.stage_result(stage)

    def test_changed_or_missing_figures_are_rejected(self):
        stage = dict(name='overcooked_figures', status_file='unused', required_status={'status': 'complete'})
        manifest = dict(status='complete', complete_seeds=[1, 2, 3], preview=False, final_report_ready=True,
                        artifact_sha256={'reports/unused.svg': 'expected'})
        with patch.object(pipeline, 'read', return_value=manifest), \
             patch.object(pipeline, 'digest', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'artifact is missing or changed'):
                pipeline.stage_result(stage)


class ReservationRegistration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = (pipeline.ROOT / 'scripts/gpu2_monitor.py').read_bytes()
        if registration.sha(cls.original) == registration.NEW_HASH:
            cls.original = cls.original.replace(
                b'    lbf_fcp_population_script = str(ROOT / "scripts/run_lbf_fcp_population.py").encode()\n', b'').replace(
                b'    lbf_fcp_ego_script = str(ROOT / "scripts/run_lbf_fcp_ego.py").encode()\n', b'').replace(
                b'                                             lbf_crossplay_script, lbf_ego_script,\n'
                b'                                             lbf_fcp_population_script, lbf_fcp_ego_script)):',
                b'                                             lbf_crossplay_script, lbf_ego_script)):')

    def test_only_exact_reviewed_monitor_is_accepted(self):
        with self.assertRaisesRegex(ValueError, 'Monitor has changed'):
            registration.revised_monitor(self.original + b'\n')

    def test_new_workers_reserve_remaining_peak(self):
        source = registration.revised_monitor(self.original)
        module = types.ModuleType('registered_monitor_test')
        module.__file__ = str(pipeline.ROOT / 'scripts/gpu2_monitor.py')
        exec(compile(source, module.__file__, 'exec'), module.__dict__)
        for script in ('run_lbf_fcp_population.py', 'run_lbf_fcp_ego.py', 'run_hsp_ego.py'):
            args = [b'python', str(pipeline.ROOT / 'scripts' / script).encode(), b'--expected-peak-mib', b'3000']
            with self.subTest(script=script), patch.object(Path, 'read_bytes', return_value=b'\0'.join(args)):
                self.assertEqual(module.pending_allocations({123: 1884}), 1116)
                self.assertEqual(module.pending_allocations({123: 3000}), 0)


if __name__ == '__main__':
    unittest.main()
