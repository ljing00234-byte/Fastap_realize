"""GPU MEP/FCP S1 training; population, agent and environment stay separate.

MEP follows the pinned author's MEP_Trainer: round-robin self-play, a shared
policy in both seats, and stop-gradient -log(mean population action probability)
added to the PPO rewards. FCP uses the same shared-policy self-play PPO without
the population reward. It is not independent PPO relabelled as MEP.

Microbatches only accumulate full-minibatch gradients; clipping and Adam run
once per PPO minibatch. Native uint8 observations are stored losslessly, then
decoded within gradient chunks. No CPU environment or policy execution occurs.
"""
from __future__ import annotations

from typing import Any
from flax import struct
import jax
import jax.numpy as jnp
import optax

from .agents import categorical_entropy, categorical_log_prob
from .training import (PPOConfig, PolicyTrainState, ValueNormState, centralized_observations,
                       denormalize_values, generalized_advantages, normalize_values,
                       update_value_norm, value_moments)


def population_surprisal(log_probabilities):
    """Negative log arithmetic-mean probability, NOT mean negative log prob."""
    return -(jax.scipy.special.logsumexp(log_probabilities, axis=0)-jnp.log(log_probabilities.shape[0]))


@struct.dataclass
class PopulationState:
    policies: Any
    rngs: Any
    member_updates: Any
    update_count: Any
    environment_steps: Any


@struct.dataclass
class SharedRollout:
    observations: Any
    actions: Any
    old_log_probs: Any
    normalized_values: Any
    values: Any
    rewards: Any
    dones: Any
    task_rewards: Any
    dense_rewards: Any
    population_bonus: Any
    features: Any
    observation_storage_exact: Any


@struct.dataclass
class SharedBatch:
    observations: Any
    other_observations: Any
    actions: Any
    old_log_probs: Any
    old_normalized_values: Any
    advantages: Any
    targets: Any


class SharedPolicyPopulationTrainer:
    def __init__(self, agent, env, config: PPOConfig, *, method, member_seeds,
                 member_target_updates, population_entropy_coefficient=.01,
                 shaping_horizon=100_000_000, gradient_microbatch_size=400,
                 gradient_scan_unroll=1):
        config.validate()
        if method not in ("mep", "fcp") or not member_seeds or len(set(member_seeds)) != len(member_seeds):
            raise ValueError("Use MEP/FCP with unique independent member seeds")
        if config.rollout_length != env.horizon or member_target_updates < 1:
            raise ValueError("Population updates must contain complete episodes")
        if shaping_horizon <= 0 or population_entropy_coefficient < 0:
            raise ValueError("Invalid shaping horizon or population coefficient")
        if type(gradient_scan_unroll) is not int or gradient_scan_unroll < 1:
            raise ValueError("Gradient scan unroll must be a positive integer")
        samples = config.steps_per_update*2
        size = min(gradient_microbatch_size, samples//config.num_minibatches)
        if size <= 0 or samples % config.num_minibatches or (samples//config.num_minibatches) % size:
            raise ValueError("Gradient chunks must partition a full shared-policy minibatch")
        self.agent, self.env, self.config = agent, env, config
        self.method, self.member_seeds = method, tuple(member_seeds)
        self.member_count, self.member_target_updates = len(member_seeds), member_target_updates
        self.alpha = population_entropy_coefficient if method == "mep" else 0.
        self.shaping_horizon, self.microbatch_size = shaping_horizon, size
        self.gradient_scan_unroll = gradient_scan_unroll
        # The upstream round robin sorts names lexicographically: 1,10,11,12,2,...
        self.order = jnp.asarray(sorted(range(self.member_count), key=lambda i:f"mep{i+1}"), jnp.int32)
        self.actor_optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.learning_rate, eps=config.adam_epsilon))
        self.critic_optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
            optax.adam(config.critic_learning_rate, eps=config.adam_epsilon))
        self._compiled_initialize = jax.jit(self._initialize)
        self._compiled_update = jax.jit(self._update)

    def initialize(self):
        return self._compiled_initialize()

    def _initialize(self):
        def one(seed):
            rng, init = jax.random.split(jax.random.PRNGKey(seed))
            params = self.agent.init(init)
            return PolicyTrainState(params["actor"], params["critic"],
                self.actor_optimizer.init(params["actor"]), self.critic_optimizer.init(params["critic"]),
                ValueNormState.empty()), rng
        policies, rngs = jax.vmap(one)(jnp.asarray(self.member_seeds, jnp.uint32))
        return PopulationState(policies, rngs, jnp.zeros(self.member_count,jnp.int32),
                               jnp.asarray(0,jnp.int32), jnp.asarray(0,jnp.int32))

    def update(self, state):
        return self._compiled_update(state)

    def active_member(self, state):
        if self.method == "mep":
            return self.order[state.update_count % self.member_count]
        return state.update_count // self.member_target_updates

    def parameters(self, state, member):
        return {"actor":jax.tree.map(lambda x:x[member],state.policies.actor_params),
                "critic":jax.tree.map(lambda x:x[member],state.policies.critic_params)}

    def _raw(self, values, norm):
        cfg=self.config
        return denormalize_values(values,norm,cfg.value_norm_epsilon,cfg.value_norm_variance_floor) if cfg.use_value_norm else values

    def _rollout(self, state, member, policy):
        cfg=self.config
        key, reset = jax.random.split(state.rngs[member])
        obs, env_state = jax.vmap(self.env.reset)(jax.random.split(reset,cfg.num_envs))
        start_steps=state.member_updates[member]*cfg.steps_per_update

        def step(carry, t):
            key, observations, current = carry
            key, action_key, env_key = jax.random.split(key,3)
            critic_obs=centralized_observations(observations)
            output=self.agent.act(policy.parameters(),observations,critic_obs,action_key)
            logprobs=output.log_prob
            if self.method == "mep":
                def member_logprob(actor):
                    return categorical_log_prob(self.agent.policy({"actor":actor},observations),output.action)
                # Sequential population inference bounds activations; every
                # member contributes to the same arithmetic mixture.
                pop_logs=jax.lax.map(member_logprob,state.policies.actor_params)
                bonus=jax.lax.stop_gradient(population_surprisal(pop_logs))
            else:
                bonus=jnp.zeros_like(logprobs)
            next_obs, next_env, task, done, info=jax.vmap(self.env.step)(
                jax.random.split(env_key,cfg.num_envs),current,output.action)
            # Upstream MEP divides its two-seat sample clock by two. Use the
            # per-member joint-step clock and advance the schedule each step.
            shaping=jnp.maximum(0.,1.-(start_steps+t*cfg.num_envs)/self.shaping_horizon)
            dense=info["dense_reward"]*shaping
            reward=task[:,None]+dense+self.alpha*bonus
            encoded=observations.astype(jnp.uint8)
            row=SharedRollout(encoded,output.action,logprobs,output.value,
                self._raw(output.value,policy.value_norm),reward,done,task,dense,bonus,
                info["features"],jnp.all(encoded.astype(jnp.float32)==observations))
            return (key,next_obs,next_env),row
        (key,following,_),trajectory=jax.lax.scan(step,(key,obs,env_state),jnp.arange(cfg.rollout_length))
        last=self._raw(self.agent.value(policy.parameters(),centralized_observations(following)),policy.value_norm)
        advantages,targets=generalized_advantages(trajectory.rewards,trajectory.values,trajectory.dones,last,cfg.gamma,cfg.gae_lambda)
        return key,trajectory,advantages,targets

    def _optimize(self, policy, batch, key):
        cfg=self.config
        samples=cfg.steps_per_update*2
        mini_size=samples//cfg.num_minibatches
        chunks=mini_size//self.microbatch_size

        def minibatch_step(current, indices):
            targets=batch.targets[indices]
            norm=update_value_norm(current.value_norm,targets,cfg.value_norm_beta) if cfg.use_value_norm else current.value_norm
            value_targets=normalize_values(targets,norm,cfg.value_norm_epsilon,cfg.value_norm_variance_floor) if cfg.use_value_norm else targets

            def chunk_loss(actor,critic,ids,target):
                obs=batch.observations[ids].astype(jnp.float32)
                critic_obs=jnp.concatenate((obs,batch.other_observations[ids].astype(jnp.float32)),axis=-1)
                logits=self.agent.policy({"actor":actor},obs)
                log_ratio=categorical_log_prob(logits,batch.actions[ids])-batch.old_log_probs[ids]
                ratio=jnp.exp(log_ratio)
                adv=batch.advantages[ids]
                pg=-jnp.minimum(ratio*adv,jnp.clip(ratio,1-cfg.clip_epsilon,1+cfg.clip_epsilon)*adv).mean()
                entropy=categorical_entropy(logits).mean()
                predicted=self.agent.value({"critic":critic},critic_obs)
                clipped=batch.old_normalized_values[ids]+jnp.clip(predicted-batch.old_normalized_values[ids],-cfg.clip_epsilon,cfg.clip_epsilon)
                def error_loss(error):
                    if not cfg.use_huber_loss:return .5*jnp.square(error)
                    absolute=jnp.abs(error);quadratic=jnp.minimum(absolute,cfg.huber_delta)
                    return .5*jnp.square(quadratic)+cfg.huber_delta*(absolute-quadratic)
                losses=error_loss(target-predicted)
                if cfg.clip_value_loss:losses=jnp.maximum(losses,error_loss(target-clipped))
                value=losses.mean()
                metrics=jnp.stack((pg,value,entropy,((ratio-1)-log_ratio).mean(),(jnp.abs(ratio-1)>cfg.clip_epsilon).mean()))
                return pg-cfg.entropy_coefficient*entropy+cfg.value_coefficient*value,metrics

            zero_actor=jax.tree.map(jnp.zeros_like,current.actor_params)
            zero_critic=jax.tree.map(jnp.zeros_like,current.critic_params)
            def accumulate(carry,data):
                actor_sum,critic_sum,metric_sum=carry
                (_,metrics),(ag,cg)=jax.value_and_grad(chunk_loss,argnums=(0,1),has_aux=True)(
                    current.actor_params,current.critic_params,*data)
                return (jax.tree.map(jnp.add,actor_sum,ag),jax.tree.map(jnp.add,critic_sum,cg),metric_sum+metrics),None
            (ag,cg,metrics),_=jax.lax.scan(accumulate,(zero_actor,zero_critic,jnp.zeros(5)),
                (indices.reshape(chunks,self.microbatch_size),value_targets.reshape(chunks,self.microbatch_size)),
                unroll=self.gradient_scan_unroll)
            ag,cg=jax.tree.map(lambda x:x/chunks,(ag,cg))
            au,ao=self.actor_optimizer.update(ag,current.actor_opt_state,current.actor_params)
            cu,co=self.critic_optimizer.update(cg,current.critic_opt_state,current.critic_params)
            current=current.replace(actor_params=optax.apply_updates(current.actor_params,au),
                critic_params=optax.apply_updates(current.critic_params,cu),actor_opt_state=ao,critic_opt_state=co,value_norm=norm)
            return current,jnp.concatenate((metrics/chunks,jnp.stack((optax.global_norm(ag),optax.global_norm(cg)))))

        def epoch(carry,_):
            current,key=carry;key,shuffle=jax.random.split(key)
            order=jax.random.permutation(shuffle,samples).reshape(cfg.num_minibatches,mini_size)
            current,metrics=jax.lax.scan(minibatch_step,current,order)
            return (current,key),metrics
        (policy,key),metrics=jax.lax.scan(epoch,(policy,key),None,length=cfg.update_epochs)
        values=metrics.mean(axis=(0,1))
        return policy,key,dict(zip(("policy_loss","value_loss","entropy","approx_kl","clip_fraction","actor_grad_norm","critic_grad_norm"),values))

    def _update(self,state):
        member=self.active_member(state)
        policy=jax.tree.map(lambda x:x[member],state.policies)
        key,trajectory,advantages,targets=self._rollout(state,member,policy)
        n=self.config.steps_per_update*2
        flatten=lambda x:x.reshape((n,)+x.shape[3:])
        advantage=advantages.reshape(n)
        advantage=(advantage-advantage.mean())/(advantage.std()+1e-5)
        batch=SharedBatch(flatten(trajectory.observations),flatten(trajectory.observations[:,:,::-1]),
            flatten(trajectory.actions),flatten(trajectory.old_log_probs),flatten(trajectory.normalized_values),advantage,flatten(targets))
        policy,key,metrics=self._optimize(policy,batch,key)
        updated=jax.tree.map(lambda bank,x:bank.at[member].set(x),state.policies,policy)
        state=state.replace(policies=updated,rngs=state.rngs.at[member].set(key),
            member_updates=state.member_updates.at[member].add(1),update_count=state.update_count+1,
            environment_steps=state.environment_steps+self.config.steps_per_update)
        episode_task=trajectory.task_rewards.sum(axis=0)
        metrics.update(member_index=member,member_update=state.member_updates[member],
            member_environment_steps=state.member_updates[member]*self.config.steps_per_update,
            global_environment_steps=state.environment_steps,
            completed_episodes=trajectory.dones.sum(),task_return=episode_task.mean(),
            delivery_success_rate=(episode_task>=20).mean(),
            shaped_return_by_seat=trajectory.dense_rewards.sum(axis=0).mean(axis=0),
            training_return_by_seat=trajectory.rewards.sum(axis=0).mean(axis=0),
            population_surprisal=trajectory.population_bonus.mean(),
            population_bonus_mean=self.alpha*trajectory.population_bonus.mean(),
            feature_counts_by_seat=trajectory.features.sum(axis=(0,1)),
            observation_storage_exact=jnp.all(trajectory.observation_storage_exact),
            value_norm_mean=value_moments(policy.value_norm)[0],value_norm_variance=value_moments(policy.value_norm)[1])
        return state,metrics
