"""Response protocol gates and opt-in GPU script-carry resume contracts."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from scripts.run_overcooked_script_response import ROOT,REFERENCE_COMMIT,build_protocol
from hsp_gpu.population_manifest import sha256


class ScriptResponseProtocolTests(unittest.TestCase):
    def setUp(self):
        directory=ROOT/".tmp"/"script_response_tests";directory.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=directory);self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)
        self.parity=self.path/"fixture_parity.json"
        self.evidence=dict(reference_commit=REFERENCE_COMMIT,script_name="place_onion_in_pot",
            action_parity_verified=True,fixture_only=True,
            adapter_source_sha256={"hsp_gpu/official_scripts.py":sha256(ROOT/"hsp_gpu/official_scripts.py")})
        self.parity.write_text(json.dumps(self.evidence))

    def test_complete_response_budget_rounds_up_and_keeps_shaping_clock(self):
        protocol=build_protocol(ROOT/"configs/overcooked_script_response.json","place_onion_in_pot",self.parity)
        self.assertEqual(protocol["target_updates"],84)
        self.assertEqual(protocol["executable_environment_steps"],10_080_000)
        self.assertEqual(protocol["configuration"]["shaping_horizon"],100_000_000)
        fallback=build_protocol(ROOT/"configs/overcooked_script_response_64_fallback.json","place_onion_in_pot",self.parity)
        self.assertEqual(fallback["executable_environment_steps"],10_009_600)
        self.assertFalse(protocol["best_response_optimality_verified"])

    def test_source_changed_or_unverified_script_is_rejected(self):
        self.evidence["action_parity_verified"]=False
        self.parity.write_text(json.dumps(self.evidence))
        with self.assertRaises(ValueError):
            build_protocol(ROOT/"configs/overcooked_script_response.json","place_onion_in_pot",self.parity)
        self.evidence["action_parity_verified"]=True
        self.evidence["adapter_source_sha256"]["hsp_gpu/official_scripts.py"]="0"*64
        self.parity.write_text(json.dumps(self.evidence))
        with self.assertRaisesRegex(ValueError,"source changed"):
            build_protocol(ROOT/"configs/overcooked_script_response.json","place_onion_in_pot",self.parity)

    def test_final_evaluation_cannot_be_replaced_with_tiny_validation(self):
        config=json.loads((ROOT/"configs/overcooked_script_response.json").read_text())
        config["final_eval_episodes_per_placement"]=8
        path=self.path/"configuration.json";path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError,">=100"):
            build_protocol(path,"place_onion_in_pot",self.parity)


@unittest.skipUnless(os.environ.get("HSP_SCRIPT_RESPONSE_GPU_TESTS")=="1",
                     "Requires an explicitly monitored GPU test worker")
class ScriptResponseGPUTests(unittest.TestCase):
    def test_script_carry_roundtrip_and_next_update(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        if jax.default_backend()!="gpu":raise RuntimeError("Response tests must not run on CPU")
        from hsp_gpu.agents import AgentConfig
        from hsp_gpu.ego_agents import RecurrentHSPAgent
        from hsp_gpu.environment import HSPEnvironment
        from hsp_gpu.official_scripts import GPUOfficialScript
        from hsp_gpu.script_response_training import ScriptResponseTrainer
        from hsp_gpu.training import PPOConfig
        from hsp_gpu.ego_checkpoints import save_checkpoint,load_checkpoint
        env=HSPEnvironment(horizon=8)
        ego=RecurrentHSPAgent(AgentConfig(hidden_size=8,conv_features=(4,)),env.obs_shape)
        script=GPUOfficialScript("place_onion_in_pot")
        trainer=ScriptResponseTrainer(ego,script,env,
            PPOConfig(num_envs=2,rollout_length=4,update_epochs=1),
            recurrent_chunk_length=2,gradient_accumulation_chunks=2,compact_rollout_observations=True)
        state=trainer.initialize(jax.random.PRNGKey(79))
        state,metrics=trainer.update(state);jax.block_until_ready((state,metrics))
        self.assertEqual(int(metrics["script_contract_failures"]),0)
        directory=ROOT/".tmp"/"script_response_gpu_tests";directory.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            path=Path(tmp)/"response.msgpack";config={"fixture":"mid-episode script-carry resume"}
            save_checkpoint(path,state,config);restored=load_checkpoint(path,state,config)
            left,lm=trainer.update(state);right,rm=trainer.update(restored)
            jax.block_until_ready((left,lm,right,rm))
        for a,b in zip(jax.tree.leaves((left,lm)),jax.tree.leaves((right,rm)),strict=True):
            np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=1e-6,rtol=1e-6)
        self.assertEqual(int(left.environment_steps),16)
        self.assertEqual(int(lm["completed_episodes"]),2)
        self.assertEqual(int(lm["script_contract_failures"]),0)
        positions=jax.vmap(lambda s,seat:s.agent_pos[seat])(left.env_state,left.role_flip.astype(jnp.int32))
        np.testing.assert_array_equal(np.asarray(left.script_carry.last_position),np.asarray(positions))
        np.testing.assert_array_equal(np.asarray(left.script_carry.stuck_count),[0,0])


if __name__=="__main__":unittest.main()
