"""Host-only admission checks for the declared held-out self-play evaluation."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluate_overcooked_heldout import validate_heldout_self_play


class HeldoutAdmissionTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / '.tmp/hsp'
        root.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.directory.cleanup)
        entries = []
        for member in range(1, 7):
            path = Path(self.directory.name) / f'{member}.json'
            path.write_text(json.dumps(dict(provenance=dict(purpose='heldout_self_play',
                shared_policy_both_seats=True, environment_steps=10_000_000))))
            entries.append(dict(method='fcp', member_id=member, member_seed=11000+member,
                                checkpoint_tag='final', metadata_path=str(path)))
        self.pool = dict(purpose='heldout_self_play', method='fcp', count=6, teammates=entries)

    def test_completed_six_member_final_pool_is_admitted(self):
        validate_heldout_self_play(self.pool)

    def test_label_alone_cannot_admit_partial_or_nonindependent_pool(self):
        partial = deepcopy(self.pool)
        partial['teammates'].pop()
        partial['count'] = 5
        with self.assertRaisesRegex(ValueError, 'six independent'):
            validate_heldout_self_play(partial)
        duplicate = deepcopy(self.pool)
        duplicate['teammates'][1]['member_seed'] = duplicate['teammates'][0]['member_seed']
        with self.assertRaisesRegex(ValueError, 'distinct training'):
            validate_heldout_self_play(duplicate)

    def test_early_checkpoint_or_training_source_cannot_be_final_test_partner(self):
        early = deepcopy(self.pool)
        early['teammates'][0]['checkpoint_tag'] = 'mid'
        with self.assertRaisesRegex(ValueError, 'completed >=10M-step'):
            validate_heldout_self_play(early)
        path = Path(self.pool['teammates'][0]['metadata_path'])
        metadata = json.loads(path.read_text())
        for field, invalid in (('environment_steps', 9_960_000), ('purpose', 'training_pool'),
                               ('shared_policy_both_seats', False)):
            changed = deepcopy(metadata)
            changed['provenance'][field] = invalid
            path.write_text(json.dumps(changed))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'completed >=10M-step'):
                validate_heldout_self_play(self.pool)


if __name__ == '__main__':
    unittest.main()
