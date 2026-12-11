"""Host-only scientific-protocol regression checks; no simulator or ML imports."""
import json
from pathlib import Path
import unittest

from scripts.configure_overcooked_rebuild import ego_config, matched_control_config

ROOT = Path(__file__).resolve().parents[1]


class OvercookedRebuildProtocolTests(unittest.TestCase):
    def setUp(self):
        self.base = json.loads((ROOT / 'configs/hsp_ego_counter_circuit_biased18.json').read_text())

    def test_primary_diagnostic_changes_only_rollout_size_in_learning_configuration(self):
        config = ego_config(self.base, method='biased18', seed=1)
        self.assertEqual({k for k in self.base['ppo'] if self.base['ppo'][k] != config['ppo'][k]}, {'num_envs'})
        for key in ('seed', 'agent', 'selected_pool', 'partner_sampling', 'partner_action_selection',
                    'horizon', 'shaping_horizon', 'total_environment_steps', 'recurrent_chunk_length'):
            self.assertEqual(self.base[key], config[key], key)
        batch = config['ppo']['num_envs'] * config['ppo']['rollout_length']
        self.assertEqual(batch, 120000)
        self.assertEqual(config['total_environment_steps'] // batch, 833)
        self.assertEqual((20000000 // batch) * batch, 19920000)

    def test_fallback_is_explicit_and_not_single_factor(self):
        config = ego_config(self.base, method='biased18', seed=1, fallback=True)
        changed = {k for k in self.base['ppo'] if self.base['ppo'][k] != config['ppo'][k]}
        self.assertEqual(changed, {'num_envs', 'update_epochs'})
        self.assertEqual((config['ppo']['num_envs'], config['ppo']['update_epochs']), (64, 5))
        self.assertIn('not the 300-environment single-factor', ' '.join(config['differences_from_upstream']))

    def test_matched_control_preserves_the_same_numerical_execution(self):
        primary = ego_config(self.base, method='biased18', seed=1)
        control = matched_control_config(self.base)
        self.assertEqual(primary['execution'], control['execution'])
        self.assertEqual({k for k in primary['ppo'] if primary['ppo'][k] != control['ppo'][k]}, {'num_envs'})
        self.assertEqual(6225 * control['ppo']['num_envs'] * control['ppo']['rollout_length'], 19920000)
        self.assertEqual(primary['validation']['interval_updates'] * 120000,
                         control['validation']['interval_updates'] * 3200)

    def test_formal_methods_share_ego_settings_and_separate_validation_test_rng(self):
        configs = [ego_config(self.base, method=m, seed=s) for m in ('hsp', 'mep', 'fcp') for s in (1, 2, 3)]
        for config in configs:
            self.assertEqual(config['partner_count'], 36)
            self.assertEqual(config['ppo'], configs[0]['ppo'])
            self.assertEqual(config['agent'], configs[0]['agent'])
            self.assertNotEqual(config['validation']['seed'], config['evaluation_seed'])
            self.assertEqual(config['final_eval_episodes_per_placement'], 100)


if __name__ == '__main__':
    unittest.main()
