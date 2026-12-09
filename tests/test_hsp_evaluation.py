"""GPU contract tests for held-out episode accounting and partner ablations."""
import unittest
from unittest.mock import patch

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from hsp_gpu.evaluation import PairEvaluator, LEARNED, STAY, _summarize, evaluate_policies


class FixedAgent:
    observation_shape = (1, 1, 1)
    action_dim = 6

    def policy(self, parameters, observations):
        return jnp.full((6,), -100., jnp.float32).at[parameters].set(100.)


@struct.dataclass
class GameState:
    time: object
    agent_pos: object
    agent_inv: object


class TerminalDeliveryGame:
    """Physical player 0 delivers on the final step iff its policy interacts."""
    horizon = 3
    obs_shape = (1, 1, 1)

    def reset(self, key):
        del key
        return jnp.zeros((2, 1, 1, 1)), GameState(jnp.int32(0), jnp.array([[0, 0], [1, 0]]), jnp.ones(2))

    def step(self, key, state, actions):
        obs, initial = self.reset(key)
        done = state.time + 1 == self.horizon
        delivery = done & (actions[0] == 5)
        features = jnp.zeros((2, 13)).at[0, 11].set(delivery).at[:, 12].set(actions == 4)
        # Reset is deliberately a different location to test movement exclusion.
        positions = jnp.where(done, initial.agent_pos + 100, state.agent_pos)
        return obs, GameState(jnp.where(done, 0, state.time + 1), positions, state.agent_inv), \
            delivery.astype(jnp.float32) * 20, done, {"features": features}


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if jax.default_backend() != "gpu":
            raise RuntimeError("Run through the monitored GPU 2 launcher")

    def test_terminal_reward_shared_once_and_events_follow_logical_role(self):
        evaluator = PairEvaluator((FixedAgent(), FixedAgent()), TerminalDeliveryGame())
        params = (jnp.int32(5), jnp.int32(4))
        data, trace = evaluator.batch(params, jax.random.split(jax.random.PRNGKey(3), 2),
                                     jnp.array([False, True]), deterministic=True)
        np.testing.assert_array_equal(data["task_return"], [20, 0])
        np.testing.assert_array_equal(data["events"][:, :, 11], [[1, 0], [0, 0]])
        np.testing.assert_array_equal(data["complete_episode"], [True, True])
        np.testing.assert_array_equal(data["movement_count"], np.zeros((2, 2)))
        np.testing.assert_array_equal(trace["actions"][:, :, 0], np.full((2, 3), 5))
        summary = _summarize(jax.device_get(data))
        self.assertEqual(summary["delivery_success_rate"], .5)
        self.assertEqual(summary["task_return_mean"], 10.)

    def test_stay_replacement_preserves_role_mapping_and_removes_contribution(self):
        evaluator = PairEvaluator((FixedAgent(), FixedAgent()), TerminalDeliveryGame())
        params = (jnp.int32(5), jnp.int32(5))
        data, _ = evaluator.batch(params, jax.random.split(jax.random.PRNGKey(5), 2),
                                  jnp.array([False, True]), controls=(STAY, LEARNED), deterministic=True)
        np.testing.assert_array_equal(data["task_return"], [0, 20])
        np.testing.assert_array_equal(data["events"][:, :, 11], [[0, 0], [0, 1]])
        np.testing.assert_array_equal(data["max_stay_run"][:, 0], [3, 3])
        np.testing.assert_array_equal(data["action_counts"][:, 0, 4], [3, 3])

    def test_padded_chunks_do_not_inflate_episode_counts_or_mix_placements(self):
        report = evaluate_policies((FixedAgent(), FixedAgent()), (jnp.int32(5), jnp.int32(4)),
                                   seed=6, episodes_per_placement=3, chunk_size=2,
                                   include_controls=False, include_trajectories=False,
                                   environment=TerminalDeliveryGame())
        self.assertEqual(report["evaluated_episodes"], 12)
        self.assertEqual(report["evaluated_environment_steps"], 36)
        for condition in report["conditions"].values():
            first, second = condition["placements"].values()
            self.assertEqual(first["episodes"], 3)
            self.assertEqual(first["task_return_mean"], 20.)
            self.assertEqual(second["task_return_mean"], 0.)
            self.assertIsNone(first["first_failed_episode"])
            self.assertEqual(second["first_failed_episode"]["episode_index"], 0)
        self.assertTrue(report["all_arrays_on_gpu"])

    def test_failure_trace_uses_global_index_and_excludes_padded_episodes(self):
        class ScriptedEvaluator:
            def __init__(self, agents, environment):
                self.env = environment
                self.calls = 0

            def batch(self, parameters, keys, flips, controls, deterministic):
                # Two chunks per placement, repeated for each condition. The
                # only genuine failure is index 2 of placement 0; placement 1
                # has a zero in padded index 3, which must never be reported.
                second_chunk = self.calls % 2 == 1
                first_placement = self.calls % 4 < 2
                self.calls += 1
                returns = ([0., 20.] if first_placement else [20., 0.]) if second_chunk else [20., 20.]
                returns = jnp.asarray(returns)
                events = jnp.zeros((2, 2, 13)).at[:, 0, 11].set(returns / 20)
                data = dict(task_return=returns, events=events,
                            action_counts=jnp.ones((2, 2, 6)), movement_count=jnp.zeros((2, 2)),
                            blocked_move_count=jnp.zeros((2, 2)), max_stay_run=jnp.zeros((2, 2)),
                            max_stationary_run=jnp.zeros((2, 2)), complete_episode=jnp.ones(2, bool),
                            finite=jnp.ones(2, bool))
                marker = jnp.arange(2) + (2 if second_chunk else 0)
                trace = dict(positions=jnp.broadcast_to(marker[:, None, None, None], (2, 3, 2, 2)),
                             inventory=jnp.ones((2, 3, 2)), actions=jnp.full((2, 3, 2), 5),
                             task_reward=jnp.zeros((2, 3)).at[:, -1].set(returns),
                             features=jnp.zeros((2, 3, 2, 13)).at[:, -1].set(events))
                return data, trace

        with patch("hsp_gpu.evaluation.PairEvaluator", ScriptedEvaluator):
            report = evaluate_policies((FixedAgent(), FixedAgent()), (jnp.int32(5), jnp.int32(4)),
                                       episodes_per_placement=3, chunk_size=2, include_controls=False,
                                       environment=TerminalDeliveryGame())
        for condition in report["conditions"].values():
            first, second = condition["placements"].values()
            failure = first["first_failed_episode"]
            self.assertEqual(failure["episode_index"], 2)
            self.assertEqual(failure["trace"]["positions_before"][0][0][0], 2)
            self.assertEqual(sum(failure["trace"]["task_rewards"]), 0)
            self.assertIsNone(second["first_failed_episode"])


if __name__ == "__main__":
    unittest.main()
