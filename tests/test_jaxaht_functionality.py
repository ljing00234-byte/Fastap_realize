"""Task-score and empty-start checks; no JAX initialization is required."""
import unittest
import numpy as np
from jaxaht_integration.functionality import summarize, check_empty_initial


class FunctionalitySummaryTests(unittest.TestCase):
    def records(self):
        reward = np.zeros((2, 4, 2)); reward[0, 1] = 20; reward[1, 3] = 20
        return dict(base_reward=reward, base_return=reward.cumsum(axis=1),
                    finite_obs=np.ones((2, 4), bool),
                    done=np.array([[False, False, False, True]] * 2),
                    actions=np.zeros((2, 4, 2), int), events=np.zeros((2, 4, 2, 6), bool),
                    moved=np.zeros((2, 4, 2), bool))

    def test_shared_cumulative_reward_is_counted_once(self):
        result = summarize(self.records())
        self.assertEqual(result['mean_base_return'], 20)
        self.assertEqual(result['mean_deliveries'], 1)
        self.assertEqual(result['positive_return_episodes'], 2)

    def test_missing_terminal_and_invalid_action_rejected(self):
        records = self.records(); records['done'][0, -1] = False
        with self.assertRaises(AssertionError): summarize(records)
        records = self.records(); records['actions'][0, 0, 0] = 6
        with self.assertRaises(AssertionError): summarize(records)

    def test_random_initial_soup_does_not_pass_empty_check(self):
        maze = np.zeros((2, 3, 3, 3), int); maze[:, 0, 1, 0] = 8; maze[:, 0, 1, -1] = 23
        initial = dict(inventory=np.ones((2, 2), int), maze_map=maze)
        self.assertTrue(check_empty_initial(initial))
        initial['inventory'][0, 0] = 9
        with self.assertRaises(AssertionError): check_empty_initial(initial)
        initial['inventory'][0, 0] = 1; maze[0, 0, 1, -1] = 0
        with self.assertRaises(AssertionError): check_empty_initial(initial)


if __name__ == '__main__':
    unittest.main()
