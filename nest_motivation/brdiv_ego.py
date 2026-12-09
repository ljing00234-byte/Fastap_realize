"""Shared PPO ego against an immutable pool of learned BRDiv role-1 actors.

The ego always controls agent_0. Its actor and critic receive only agent_0's
canonical observation, never the sampled teammate identity. A teammate is drawn
uniformly at an episode boundary and held fixed through that episode. This is a
feed-forward, seen-pool cooperation baseline, not the authors' recurrent ad-hoc
agent or a test of unseen-teammate generalization.
"""

from typing import Any, NamedTuple

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .ppo import (ActorCritic, PPOConfig, Transition, categorical_log_prob,
                  generalized_advantages)


class EgoRunner(NamedTuple):
    train_state: TrainState
    env_state: Any
    observations: jax.Array
    member_ids: jax.Array
    episode_returns: jax.Array
    update: jax.Array
    rng: jax.Array


def sample_member_ids(key, count, population_size):
    return jax.random.randint(key, (count,), 0, population_size, dtype=jnp.int32)


def resample_finished_members(key, member_ids, dones, population_size):
    """Only a completed episode may replace its frozen teammate."""
    candidates = sample_member_ids(key, member_ids.shape[0], population_size)
    return jnp.where(dones, candidates, member_ids)


class FrozenPoolTrainer:
    """A single trainable ego and K immutable, already extracted role-1 actors.

    ``config.steps_per_partner`` is the aggregate ego environment-step budget;
    it is not multiplied by the number of frozen teammates. Teammate parameters
    are deliberately absent from the runner and its optimizer state.
    """

    def __init__(self, env, teammate_actor, teammate_params, config: PPOConfig):
        config.validate()
        leaves = jax.tree.leaves(teammate_params)
        if not leaves or any(getattr(x, "ndim", 0) < 1 for x in leaves):
            raise ValueError("Expected a stacked role-1 actor parameter tree")
        population_size = int(leaves[0].shape[0])
        if population_size < 1 or any(x.shape[0] != population_size for x in leaves):
            raise ValueError("Every frozen-actor leaf must have the same positive population axis")
        self.env, self.config = env, config
        self.population_size = population_size
        self.teammate_actor = teammate_actor
        self.teammate_params = jax.tree.map(
            lambda x: jax.lax.stop_gradient(jnp.asarray(x)), teammate_params)
        action_dim = int(env.action_space("agent_0").n)
        if action_dim != int(env.action_space("agent_1").n):
            raise ValueError("Both roles must use the same action space")
        self.network = ActorCritic(config.hidden_size, action_dim)
        network = self.network
        frozen = self.teammate_params
        n, batch_size = config.num_envs, config.steps_per_update
        obs_size = int(np.prod(env.observation_space("agent_0").shape))
        if obs_size != int(np.prod(env.observation_space("agent_1").shape)):
            raise ValueError("Both roles must have matching canonical observation dimensions")
        batch_reset, batch_step = jax.vmap(env.reset), jax.vmap(env.step)

        def observations_array(observations):
            return jnp.stack((observations["agent_0"].reshape(n, -1),
                              observations["agent_1"].reshape(n, -1)), axis=1)

        def learning_rate(count):
            update = count // (config.num_minibatches * config.update_epochs)
            return config.learning_rate * jnp.maximum(0, 1 - update / config.num_updates)

        optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                                optax.adam(learning_rate, eps=1e-5))

        @jax.jit
        def teammate_logits(observations, member_ids):
            # Evaluate K small networks using batched matrix multiplies. Selecting
            # logits avoids materializing one full parameter tree per environment.
            all_logits = jax.vmap(teammate_actor.apply, in_axes=(0, None))(
                frozen, observations)
            return all_logits[member_ids, jnp.arange(observations.shape[0])]

        @jax.jit
        def actor_logits(params, observations, pair):
            # Adapter for the existing real-environment evaluation/trace recorder.
            # pair[0] is a display placeholder; neither network observes any ID.
            ego_logits, _ = network.apply(params, observations[0])
            member_params = jax.tree.map(lambda x: x[pair[1]], frozen)
            partner_logits = teammate_actor.apply(member_params, observations[1])
            return jnp.stack((ego_logits, partner_logits))

        @jax.jit
        def initialize(key):
            key, parameter_key, reset_key, member_key = jax.random.split(key, 4)
            params = network.init(parameter_key, jnp.zeros((obs_size,), jnp.float32))
            train_state = TrainState.create(apply_fn=network.apply, params=params, tx=optimizer)
            observations, env_state = batch_reset(jax.random.split(reset_key, n))
            return EgoRunner(train_state, env_state, observations_array(observations),
                             sample_member_ids(member_key, n, population_size),
                             jnp.zeros(n), jnp.asarray(0, jnp.int32), key)

        @jax.jit
        def update(runner):
            shaping = config.shaping_coefficient * jnp.maximum(
                0.0, 1 - runner.update * batch_size /
                (config.steps_per_partner * config.shaping_fraction))

            def rollout_step(carry, _):
                ts, state, obs, ids, episode_returns, update_count, key = carry
                key, ego_key, partner_key, step_key, member_key = jax.random.split(key, 5)
                logits, values = network.apply(ts.params, obs[:, 0])
                actions = jax.random.categorical(ego_key, logits).astype(jnp.int32)
                log_probs = categorical_log_prob(logits, actions)
                partner_actions = jax.random.categorical(
                    partner_key, teammate_logits(obs[:, 1], ids)).astype(jnp.int32)
                following, next_state, rewards, dones, infos = batch_step(
                    jax.random.split(step_key, n), state,
                    {"agent_0": actions, "agent_1": partner_actions})
                done = dones["__all__"]
                sparse = rewards["agent_0"]
                shaped = infos["shaped_reward"]["agent_0"] + infos["shaped_reward"]["agent_1"]
                episode_returns = episode_returns + sparse
                completed_returns = jnp.where(done, episode_returns, 0)
                statistics = {
                    "episode_return_sum": jnp.sum(completed_returns),
                    "completed_episodes": jnp.sum(done),
                    "sparse_reward_sum": jnp.sum(sparse),
                    "shaped_reward_sum": jnp.sum(shaped),
                    "ego_shaped_reward_sum": jnp.sum(infos["shaped_reward"]["agent_0"]),
                    "teammate_shaped_reward_sum": jnp.sum(infos["shaped_reward"]["agent_1"]),
                    "member_episode_return_sums": jnp.zeros(population_size).at[ids].add(completed_returns),
                    "member_completed_episodes": jnp.zeros(population_size, jnp.int32).at[ids].add(done.astype(jnp.int32)),
                    "member_environment_steps": jnp.zeros(population_size, jnp.int32).at[ids].add(1),
                }
                next_ids = resample_finished_members(member_key, ids, done, population_size)
                following_runner = EgoRunner(
                    ts, next_state, observations_array(following), next_ids,
                    jnp.where(done, 0, episode_returns), update_count, key)
                transition = Transition(obs[:, 0], actions, log_probs, values,
                                        sparse + shaping * shaped, done)
                return following_runner, (transition, statistics)

            runner, (trajectory, rollout_statistics) = jax.lax.scan(
                rollout_step, runner, None, length=config.rollout_length)
            _, last_value = network.apply(runner.train_state.params, runner.observations[:, 0])
            advantages, targets = generalized_advantages(
                trajectory, last_value, config.gamma, config.gae_lambda)
            flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]),
                                (trajectory, advantages, targets))

            def epoch(carry, _):
                train_state, key = carry
                key, shuffle_key = jax.random.split(key)
                permutation = jax.random.permutation(shuffle_key, batch_size)
                minibatches = jax.tree.map(
                    lambda x: x[permutation].reshape((config.num_minibatches, -1) + x.shape[1:]), flat)

                def minibatch_step(train_state, data):
                    transitions, advantage, target = data

                    def loss(params):
                        logits, values = network.apply(params, transitions.observations)
                        log_prob = categorical_log_prob(logits, transitions.actions)
                        log_ratio = log_prob - transitions.log_probs
                        ratio = jnp.exp(log_ratio)
                        normalized_advantage = (advantage - jnp.mean(advantage)) / (jnp.std(advantage) + 1e-8)
                        clipped_ratio = jnp.clip(ratio, 1 - config.clip_epsilon, 1 + config.clip_epsilon)
                        actor_loss = -jnp.mean(jnp.minimum(
                            ratio * normalized_advantage, clipped_ratio * normalized_advantage))
                        clipped_values = transitions.values + jnp.clip(
                            values - transitions.values, -config.clip_epsilon, config.clip_epsilon)
                        value_loss = 0.5 * jnp.mean(jnp.maximum(
                            (values - target) ** 2, (clipped_values - target) ** 2))
                        log_probs = jax.nn.log_softmax(logits)
                        entropy = -jnp.mean(jnp.sum(jax.nn.softmax(logits) * log_probs, axis=-1))
                        total = actor_loss + config.value_coefficient * value_loss - config.entropy_coefficient * entropy
                        return total, {"loss": total, "actor_loss": actor_loss, "value_loss": value_loss,
                                       "entropy": entropy, "approx_kl": jnp.mean((ratio - 1) - log_ratio),
                                       "clip_fraction": jnp.mean(jnp.abs(ratio - 1) > config.clip_epsilon)}

                    (_, statistics), gradients = jax.value_and_grad(loss, has_aux=True)(train_state.params)
                    statistics["grad_norm"] = optax.global_norm(gradients)
                    return train_state.apply_gradients(grads=gradients), statistics

                train_state, statistics = jax.lax.scan(minibatch_step, train_state, minibatches)
                return (train_state, key), statistics

            (train_state, key), losses = jax.lax.scan(
                epoch, (runner.train_state, runner.rng), None, length=config.update_epochs)
            statistics = jax.tree.map(jnp.mean, losses)
            statistics.update(jax.tree.map(lambda x: jnp.sum(x, axis=0), rollout_statistics))
            statistics["shaping_weight"] = shaping
            statistics["learning_rate"] = learning_rate(runner.train_state.step)
            statistics["environment_steps"] = (runner.update + 1) * batch_size
            return runner._replace(train_state=train_state, rng=key, update=runner.update + 1), statistics

        self.initialize, self.update = initialize, update
        self.teammate_logits, self.actor_logits = teammate_logits, actor_logits
        from .brdiv_experiment import build_evaluator
        self._evaluate, self._trace = build_evaluator(env, self, config.horizon)

    def evaluate_cells(self, params, member_ids, episodes=100, seed=3_000_007,
                       ego_mode="learned", teammate_mode="learned"):
        """Common episode-index random streams across all members and controls."""
        from .scripts import ROLE_EVENT_NAMES
        modes = {"learned": 0, "stay": 1, "random": 2}
        if episodes <= 0 or ego_mode not in modes or teammate_mode not in modes:
            raise ValueError("Positive episode count and valid controller modes are required")
        results = {}
        for member in member_ids:
            member = int(member)
            if not 0 <= member < self.population_size:
                raise ValueError(f"Unknown frozen teammate {member}")
            pieces = []
            for offset in range(0, episodes, self.config.eval_batch_size):
                indices = jnp.arange(offset, offset + self.config.eval_batch_size, dtype=jnp.uint32)
                keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(indices)
                value = self._evaluate(
                    params, keys, jnp.array([-1, member], jnp.int32),
                    jnp.array([modes[ego_mode], modes[teammate_mode]], jnp.int32))
                length = min(self.config.eval_batch_size, episodes - offset)
                pieces.append(jax.tree.map(lambda x: np.asarray(x)[:length], jax.device_get(value)))
            samples = jax.tree.map(lambda *x: np.concatenate(x, axis=0), *pieces)
            returns = samples["return"].astype(np.float64)
            if not np.isfinite(returns).all():
                raise FloatingPointError("Nonfinite evaluation return")
            agents = [{
                "event_counts": dict(zip(ROLE_EVENT_NAMES, samples["events"][:, a].mean(0).tolist())),
                "action_fractions": (samples["actions"][:, a].mean(0) / self.config.horizon).tolist(),
                "mean_entropy": float(samples["entropy"][:, a].mean() / self.config.horizon),
                "mean_shaped_return": float(samples["shaped_return"][:, a].mean()),
            } for a in range(2)]
            results[member] = {
                "member": member, "mean": float(returns.mean()),
                "standard_error": float(returns.std(ddof=1) / np.sqrt(episodes)) if episodes > 1 else None,
                "episodes": episodes, "returns": returns.tolist(),
                "positive_episode_fraction": float((returns > 0).mean()),
                "agents": agents, "ego_mode": ego_mode, "teammate_mode": teammate_mode,
            }
        return results

    def trace_episode(self, params, member_id, seed):
        member_id = int(member_id)
        if not 0 <= member_id < self.population_size:
            raise ValueError(f"Unknown frozen teammate {member_id}")
        result, frames = jax.device_get(self._trace(
            params, jax.random.PRNGKey(seed), jnp.array([-1, member_id], jnp.int32)))
        return {
            "member": member_id, "pair": [-1, member_id], "seed": int(seed),
            "return": float(result["return"]),
            "selection_note": "Shared ego at role 0 with this frozen role-1 member; independent episode seed fixed before training, not selected by return. Frames show post-action states.",
            "frames": [{name: value[t].tolist() for name, value in frames.items()}
                       for t in range(self.config.horizon)],
        }
