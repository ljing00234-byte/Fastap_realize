"""Focused GPU diagnostic called by the monitored determinism launcher.

Only a 32-recurrent-chunk piece leaves the full-size rollout executable. No
optimizer update is performed and no training state is saved or promoted.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from scripts.diagnose_hsp_ego_resume import compare, sha256, write


def focused_worker(args, protocol, effective, changes):
    if args.deterministic_kernels:
        os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_deterministic_ops=true').strip()
    from scripts.run_nest_experiment1 import initialize_gpu
    jax, gpu = initialize_gpu(allocator_overhead_mib=args.allocator_overhead_mib)
    with jax.default_device(jax.devices('gpu')[0]):
        import jax.numpy as jnp
        import numpy as np
        from flax import serialization
        from hsp_gpu.agents import AgentConfig, categorical_entropy, categorical_log_prob
        from hsp_gpu.checkpoints import load_agent, tree_digest
        from hsp_gpu.ego_agents import RecurrentHSPAgent
        from hsp_gpu.ego_checkpoints import load_checkpoint
        from hsp_gpu.ego_training import FrozenPoolEgoTrainer, RecurrentBatch, gather_recurrent_observations
        from hsp_gpu.environment import HSPEnvironment
        from hsp_gpu.training import PPOConfig

        cfg = protocol['configuration']
        env = HSPEnvironment(horizon=cfg['horizon'])
        ego = RecurrentHSPAgent(AgentConfig(**cfg['agent']), env.obs_shape, env.action_dim)
        partner, template, _ = load_agent(protocol['partners'][0]['path'])
        actors = [serialization.from_bytes(template, Path(entry['path']).read_bytes())['actor']
                  for entry in protocol['partners']]
        pool = jax.tree.map(lambda *values: jnp.stack(values), *actors)
        del template, actors
        config = PPOConfig(**cfg['ppo'])
        trainer = FrozenPoolEgoTrainer(ego, partner, env, config, pool,
            shaping_horizon=cfg['shaping_horizon'], recurrent_chunk_length=cfg['recurrent_chunk_length'],
            gradient_accumulation_chunks=cfg.get('execution', {}).get('gradient_accumulation_chunks', 0),
            compact_rollout_observations=cfg.get('execution', {}).get('compact_rollout_observations', False))
        template = trainer.initialize(jax.random.PRNGKey(cfg['seed']))
        state = load_checkpoint(args.checkpoint, template, effective)
        del template
        if not trainer.lazy_trajectory_observations:
            raise ValueError('Focused probe requires the one-minibatch lazy observation path')
        piece_size = min(32, config.steps_per_update // trainer.recurrent_chunk_length)
        report = dict(format='overcooked-focused-gradient-diagnostic-v1', status='running', gpu=gpu,
            checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
            production_kernel_sources_verified=True, host_only_source_changes=changes,
            source_sha256=sha256(__file__), execution=cfg.get('execution'),
            xla_flags=os.environ.get('XLA_FLAGS', ''), cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            piece_chunks=piece_size, recurrent_chunk_length=trainer.recurrent_chunk_length,
            optimizer_updates=0, promoted_training_states=0, comparisons={}, timings={}, memory_profiles={})
        output_path = args.run_dir/'gradient_diagnostic.json'
        write(output_path, report)

        def collect_piece(incoming):
            following, trajectory, advantages, targets = trainer._collect_rollout(incoming)
            batch = trainer._optimization_batch(trajectory, advantages, targets)
            _, optimization_key = jax.random.split(following.rng)
            _, permutation_key = jax.random.split(optimization_key)
            order = jax.random.permutation(permutation_key, config.steps_per_update // trainer.recurrent_chunk_length)
            indices = order[:piece_size]

            def field(name):
                value = getattr(batch, name)
                if name in ('observations', 'critic_observations'):
                    return gather_recurrent_observations(value, indices, trainer.recurrent_chunk_length)
                return value[:, indices]

            piece = RecurrentBatch(*(field(name) for name in ('observations', 'critic_observations', 'actions',
                'old_log_probs', 'old_normalized_values', 'advantages', 'targets', 'masks')),
                batch.actor_hidden[indices], batch.critic_hidden[indices],
                batch.partner_indices[:, indices] if batch.partner_indices is not None else None)
            # Full action/reward arrays are small; keep them to distinguish
            # genuine rollout repeatability from identical terminal resets.
            trace = {name: getattr(trajectory, name) for name in ('actions', 'dones', 'partner_indices',
                'ego_placements', 'base_rewards', 'dense_components', 'log_probs', 'normalized_values', 'masks')}
            trace.update(advantages=advantages, targets=targets, following_rng=following.rng,
                         actor_hidden=following.actor_hidden, critic_hidden=following.critic_hidden,
                         selected_indices=indices)
            return piece, trace

        collect = jax.jit(collect_piece)
        compiled = collect.lower(state).compile()
        memory = compiled.memory_analysis()
        needed = memory.argument_size_in_bytes + memory.output_size_in_bytes + memory.temp_size_in_bytes - memory.alias_size_in_bytes
        report['memory_profiles']['collect_piece'] = dict(argument=memory.argument_size_in_bytes,
            output=memory.output_size_in_bytes, temporary=memory.temp_size_in_bytes, alias=memory.alias_size_in_bytes,
            total=needed, allocator_budget=(args.expected_peak_mib-args.allocator_overhead_mib)*1024**2)
        write(output_path, report)
        if needed + 128*1024**2 > (args.expected_peak_mib-args.allocator_overhead_mib)*1024**2:
            raise RuntimeError('Focused rollout compilation exceeds the monitored allocator budget')

        def invoke(label, function, *values):
            started = time.monotonic()
            output = function(*values)
            jax.block_until_ready(output)
            report['timings'][label] = time.monotonic()-started
            print(json.dumps(dict(stage=label, seconds=report['timings'][label])), flush=True)
            return output

        first = invoke('rollout_A', collect, state)
        second = invoke('rollout_B_same_state', collect, state)
        report['comparisons']['rollout_full_lightweight_trace'] = compare(jax.device_get(first[1]), jax.device_get(second[1]))
        report['comparisons']['selected_piece'] = compare(jax.device_get(first[0]), jax.device_get(second[0]))
        piece = first[0]
        del first, second
        report['input_piece_sha256'] = tree_digest(piece)
        write(output_path, report)

        def loss_from_logits(logits, data):
            log_ratio = categorical_log_prob(logits, data.actions) - data.old_log_probs
            ratio = jnp.exp(log_ratio)
            surrogate = jnp.minimum(ratio * data.advantages,
                jnp.clip(ratio, 1-config.clip_epsilon, 1+config.clip_epsilon) * data.advantages)
            policy_loss = -surrogate.mean()
            entropy = categorical_entropy(logits).mean()
            return policy_loss-config.entropy_coefficient*entropy, dict(policy_loss=policy_loss, entropy=entropy,
                log_ratio_max_abs=jnp.abs(log_ratio).max(), logits_max_abs=jnp.abs(logits).max())

        def forward(params, data):
            return ego.actor_sequence({'actor':params}, data.observations, data.actor_hidden, data.masks)

        forward_compiled = jax.jit(forward)
        a = invoke('forward_A', forward_compiled, state.train_state.actor_params, piece)
        b = invoke('forward_B_same_piece', forward_compiled, state.train_state.actor_params, piece)
        report['comparisons']['actor_forward'] = compare(jax.device_get(a), jax.device_get(b))
        del a, b

        def actor_loss(params, data):
            logits, _ = forward(params, data)
            return loss_from_logits(logits, data)

        def check_gradient(label, function, parameters, *data_args):
            compiled_gradient = jax.jit(jax.value_and_grad(function, has_aux=True))
            baseline = invoke(label+'_A', compiled_gradient, parameters, *data_args)
            baseline_host = jax.device_get(baseline)
            del baseline
            comparisons = []
            for repeat in range(1, 4):
                output = invoke(label+f'_repeat{repeat}', compiled_gradient, parameters, *data_args)
                comparisons.append(compare(baseline_host, jax.device_get(output)))
                del output
            report['comparisons'][label] = comparisons
            gradients = baseline_host[1]
            report.setdefault('gradient_scales', {})[label] = dict(
                finite=all(np.isfinite(x).all() for x in jax.tree.leaves(gradients)),
                global_norm=float(np.sqrt(sum(np.square(np.asarray(x,dtype=float)).sum() for x in jax.tree.leaves(gradients)))))
            write(output_path, report)

        check_gradient('full_actor_gradient', actor_loss, state.train_state.actor_params, piece)
        # Decompose without changing the actual production loss above. Freeze
        # one encoder output, then measure the GRU/output backward in isolation.
        features = jax.jit(lambda params, observations: ego.actor.apply({'params': params}, observations,
                                                         method=ego.actor.encode))(state.train_state.actor_params, piece.observations)
        jax.block_until_ready(features)

        def recurrent_loss(params, data, frozen_features):
            def step(hidden, inputs):
                output, next_hidden = ego.actor.apply({'params': params}, inputs[0], hidden, inputs[1],
                                                      method=ego.actor.from_features)
                return next_hidden, output
            _, logits = jax.lax.scan(step, data.actor_hidden, (frozen_features, data.masks))
            return loss_from_logits(logits, data)

        check_gradient('gru_output_gradient_frozen_features', recurrent_loss, state.train_state.actor_params, piece, features)

        def encoder_loss(params, observations):
            encoded = ego.actor.apply({'params': params}, observations, method=ego.actor.encode)
            # A fixed deterministic linear probe avoids PPO/ReLU output-branch
            # changes downstream of the encoder while retaining its backward.
            weights = jnp.linspace(-1., 1., encoded.size, dtype=jnp.float32).reshape(encoded.shape)
            objective = (encoded*weights).mean()
            return objective, dict(encoded_max_abs=jnp.abs(encoded).max())

        check_gradient('encoder_gradient_linear_probe', encoder_loss, state.train_state.actor_params, piece.observations)
        report.update(status='complete', input_piece_unchanged=tree_digest(piece)==report['input_piece_sha256'],
                      diagnostic_environment_steps=2*config.steps_per_update,
                      limitation='A piece-level repeat probe identifies the earliest observed non-repeatability; it does not by itself validate full-update continuation.')
        write(output_path, report)
        print(json.dumps(dict(status='complete', report=str(output_path))), flush=True)
