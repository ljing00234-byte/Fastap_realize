"""CPU-only artifact contract tests; no game or policy executes here."""
import copy
import unittest

from scripts.evaluate_hsp_crossplay import FORMAT, checked_cell, digest


class CrossplayArtifactContract(unittest.TestCase):
    def fixture(self):
        protocol = dict(config=dict(episodes_per_placement=1, horizon=400),
                        baselines={"1": {"task_returns": {"role0_player0": [20.0], "role0_player1": [20.0]}}})
        events = [[0.0] * 13, [0.0] * 13]
        events[1][11] = 1.0
        raw = dict(task_return=[20.0], events=[events],
                   action_counts=[[[0, 0, 0, 0, 400, 0], [0, 0, 0, 0, 0, 400]]],
                   complete_episode=[True], finite=[True])
        placements = {f"role0_player{flip}": dict(episodes=1, task_returns=[20.0],
                      role0_physical_player=flip, all_finite=True, all_complete_episodes=True,
                      episode_data=copy.deepcopy(raw), task_return_mean=20.0,
                      delivery_success_rate=1.0) for flip in (0, 1)}
        cell = dict(format=FORMAT, protocol_sha256=digest(protocol), row_seed=1, column_seed=1,
                    placements=placements, diagonal_replay_matches_original=True,
                    task_return_mean=20.0, delivery_success_rate=1.0)
        self.sign(cell)
        return protocol, cell

    @staticmethod
    def sign(cell):
        cell.pop("payload_sha256", None)
        cell["payload_sha256"] = digest(cell)

    def test_intact_cell_reloads(self):
        protocol, cell = self.fixture()
        self.assertIs(checked_cell(cell, protocol, 1, 1), cell)

    def test_rejects_tampered_payload_and_changed_protocol(self):
        protocol, cell = self.fixture()
        corrupted = copy.deepcopy(cell)
        corrupted["task_return_mean"] = 100.0
        with self.assertRaisesRegex(ValueError, "checksum"):
            checked_cell(corrupted, protocol, 1, 1)
        protocol["config"]["seed"] = 2
        with self.assertRaisesRegex(ValueError, "another protocol"):
            checked_cell(cell, protocol, 1, 1)

    def test_rejects_double_counted_rewards_and_short_episodes(self):
        for field in ("events", "action_counts"):
            protocol, cell = self.fixture()
            raw = cell["placements"]["role0_player0"]["episode_data"]
            if field == "events":
                raw["events"][0][0][11] = 1.0
            else:
                raw["action_counts"][0][0][4] = 399
            self.sign(cell)
            with self.assertRaisesRegex(ValueError, "accounting"):
                checked_cell(cell, protocol, 1, 1)

    def test_rejects_diagonal_random_stream_mismatch(self):
        protocol, cell = self.fixture()
        protocol["baselines"]["1"]["task_returns"]["role0_player1"] = [40.0]
        cell["protocol_sha256"] = digest(protocol)
        self.sign(cell)
        with self.assertRaisesRegex(ValueError, "differs from original"):
            checked_cell(cell, protocol, 1, 1)


if __name__ == "__main__":
    unittest.main()
