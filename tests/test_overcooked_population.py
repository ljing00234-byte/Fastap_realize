"""Host provenance contracts and explicitly opt-in monitored GPU equivalence."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

from hsp_gpu import population_manifest as manifests
from scripts.run_overcooked_population import build_protocol


class PopulationManifestTests(unittest.TestCase):
    def setUp(self):
        temporary_root=manifests.ROOT/".tmp"/"overcooked_population_tests"
        temporary_root.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def export(self,member,tag,seed=None):
        path=self.root/f"member{member}_{tag}.msgpack"
        path.write_bytes(f"opaque actor {member} {tag}".encode())
        metadata=dict(format="hsp-gpu-s1-v1-agent",role=0,agent_config={"hidden_size":64},
                      observation_shape=[5,9,26],action_dim=6,payload_sha256=manifests.sha256(path),
                      provenance=dict(method="hsp" if tag=="biased" else "mep",member_id=member,
                                      member_seed=member if seed is None else seed))
        Path(str(path)+".json").write_text(json.dumps(metadata))
        return path

    def test_performance_mid_is_not_training_midpoint(self):
        rows=[dict(environment_steps=i*40000,task_return=score,model_path=str(i))
              for i,score in enumerate((0.,49.,99.,100.),1)]
        chosen,rule=manifests.select_checkpoints(rows)
        self.assertEqual(chosen["init"]["environment_steps"],40000)
        self.assertEqual(chosen["mid"]["environment_steps"],80000)
        self.assertEqual(chosen["final"]["environment_steps"],160000)
        self.assertEqual(rule["target_return"],50.)

    def test_mep_untrained_initial_export_has_no_invented_return(self):
        rows=[dict(environment_steps=0,task_return=None,model_path="initial"),
              dict(environment_steps=40000,task_return=10.,model_path="first"),
              dict(environment_steps=80000,task_return=20.,model_path="final")]
        chosen,_=manifests.select_checkpoints(rows)
        self.assertEqual(chosen["init"]["model_path"],"initial")
        self.assertEqual(chosen["mid"]["model_path"],"first")
        self.assertEqual(chosen["final"]["model_path"],"final")

    def test_upstream_save_cadence_includes_early_dense_branches(self):
        def saved(method,index):return manifests.upstream_candidate_save(method,global_update_index=index,
            member_update_index=index,total_updates=3000,member_target_updates=250,population_size=12)
        self.assertTrue(saved("mep",49));self.assertTrue(saved("mep",50));self.assertFalse(saved("mep",51))
        self.assertTrue(saved("mep",498));self.assertFalse(saved("mep",500));self.assertFalse(saved("mep",550))
        self.assertTrue(saved("mep",600));self.assertFalse(saved("mep",650));self.assertTrue(saved("mep",2999))
        self.assertTrue(saved("fcp",49));self.assertTrue(saved("fcp",50));self.assertFalse(saved("fcp",51))
        self.assertTrue(saved("fcp",98));self.assertTrue(saved("fcp",100));self.assertFalse(saved("fcp",102))
        self.assertTrue(saved("fcp",125));self.assertTrue(saved("fcp",249))

    def test_mid_uses_return_history_but_only_selects_saved_candidates(self):
        candidates=[dict(environment_steps=40000,task_return=0.,model_path="early"),
                    dict(environment_steps=200000,task_return=100.,model_path="late")]
        history=[dict(environment_steps=40000,task_return=0.),dict(environment_steps=80000,task_return=50.),
                 dict(environment_steps=120000,task_return=100.),dict(environment_steps=200000,task_return=100.)]
        selected,_=manifests.select_checkpoints(candidates,history)
        self.assertEqual(selected["mid"]["model_path"],"early")

    def test_manifest_cannot_relabel_heldout_export_as_training(self):
        model=self.export(1,"final")
        metadata_path=Path(str(model)+".json")
        metadata=json.loads(metadata_path.read_text());metadata["provenance"]["purpose"]="heldout_self_play"
        metadata_path.write_text(json.dumps(metadata))
        entry=manifests.entry_for_export(model,method="mep",member_id=1,member_seed=1,
            checkpoint_tag="final",identifier=1,root=self.root)
        with self.assertRaisesRegex(ValueError,"purpose"):
            manifests.write_pool(self.root/"training.json",[entry],method="mep",sources=[],root=self.root)
        manifests.write_pool(self.root/"response.json",[entry],method="mep",sources=[],
            purpose="response_reference",root=self.root)

    def test_tampering_and_duplicate_ids_fail_closed(self):
        model=self.export(1,"final",seed=71)
        entry=manifests.entry_for_export(model,method="mep",member_id=1,member_seed=71,
            checkpoint_tag="final",identifier=1,root=self.root)
        manifest=self.root/"pool.json"
        manifests.write_pool(manifest,[entry],method="mep",sources=[],root=self.root)
        loaded=manifests.validate_pool(manifest,root=self.root)
        self.assertEqual(loaded["partners"][0]["member_seed"],71)
        self.assertEqual(loaded["partners"][0]["seed"],1)
        model.write_bytes(b"altered model")
        with self.assertRaisesRegex(ValueError,"checksum"):
            manifests.validate_pool(manifest,root=self.root)
        payload=json.loads(manifest.read_text());payload["teammates"]*=2;payload["count"]=2
        manifest.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError,"unique"):
            manifests.validate_pool(manifest,root=self.root)

    def test_hsp_uses_first_six_members_all_three_tags(self):
        entries=[]
        for member in range(1,13):
            for tag in manifests.TAGS:
                entries.append(manifests.entry_for_export(self.export(member,tag),method="mep",
                    member_id=member,member_seed=member,checkpoint_tag=tag,identifier=len(entries)+1,root=self.root))
        mep=self.root/"mep.json"
        manifests.write_pool(mep,entries,method="mep",sources=[],root=self.root)
        biased=[]
        for member in range(1,19):
            entry=manifests.entry_for_export(self.export(member,"biased"),method="hsp",member_id=member,
                member_seed=member,checkpoint_tag="selected",identifier=member,root=self.root)
            biased.append(entry)
        path=self.root/"biased.json"
        path.write_text(json.dumps(dict(format="hsp-gpu-selected-biased-pool-v1",count=18,teammates=biased)))
        result=manifests.compose_hsp_pool(path,mep,self.root/"combined.json",root=self.root)
        self.assertEqual(result["count"],36)
        self.assertEqual({e["member_id"] for e in result["teammates"] if e["method"]=="mep"},set(range(1,7)))
        self.assertEqual(len({e["seed"] for e in result["teammates"]}),36)
        mep.write_text(mep.read_text()+" ")
        with self.assertRaisesRegex(ValueError,"source changed"):
            manifests.validate_pool(self.root/"combined.json",root=self.root)

    def test_production_counts_do_not_double_count_players(self):
        for method in ("mep","fcp"):
            protocol=build_protocol(manifests.ROOT/f"configs/overcooked_{method}_population.json")
            self.assertEqual(protocol["actual_steps_per_member"],10_000_000)
            self.assertEqual(protocol["target_joint_environment_steps"],120_000_000)
            self.assertEqual(protocol["samples_per_update"],80_000)
            self.assertEqual(protocol["dropped_remainder_per_member"],0)

    def test_heldout_population_has_disjoint_seeds(self):
        heldout=build_protocol(manifests.ROOT/"configs/overcooked_heldout_sp_population.json")
        baseline=build_protocol(manifests.ROOT/"configs/overcooked_fcp_population.json")
        self.assertEqual(heldout["configuration"]["population_size"],6)
        self.assertEqual(heldout["target_joint_environment_steps"],60_000_000)
        self.assertFalse(set(heldout["configuration"]["member_seeds"]) & set(baseline["configuration"]["member_seeds"]))


@unittest.skipUnless(os.environ.get("HSP_POPULATION_GPU_TESTS")=="1",
                     "GPU tests require an explicitly monitored GPU worker")
class PopulationGPUTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        if jax.default_backend()!="gpu":raise RuntimeError("Never run population inference on CPU")

    def test_population_reward_and_microbatch_equivalence(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from hsp_gpu.agents import HSPAgent,AgentConfig
        from hsp_gpu.environment import HSPEnvironment
        from hsp_gpu.training import PPOConfig
        from hsp_gpu.population_training import SharedPolicyPopulationTrainer,population_surprisal
        logs=jnp.log(jnp.array([[.9,.2],[.1,.8]]))
        np.testing.assert_allclose(np.asarray(population_surprisal(logs)),[-np.log(.5),-np.log(.5)],atol=1e-6)
        env=HSPEnvironment(horizon=8)
        agent=HSPAgent(AgentConfig(hidden_size=8,conv_features=(4,)),env.obs_shape,env.action_dim)
        cfg=PPOConfig(num_envs=2,rollout_length=8,update_epochs=2)
        def trainer(chunk):return SharedPolicyPopulationTrainer(agent,env,cfg,method="mep",
            member_seeds=(41,42),member_target_updates=3,gradient_microbatch_size=chunk)
        full,chunked=trainer(32),trainer(4)
        state=full.initialize()
        left,lm=full.update(state);right,rm=chunked.update(state)
        jax.block_until_ready((left,right,lm,rm))
        self.assertTrue(bool(lm["observation_storage_exact"]))
        self.assertGreater(float(lm["population_bonus_mean"]),0.)
        self.assertEqual(int(left.member_updates.sum()),1)
        for a,b in zip(jax.tree.leaves(left),jax.tree.leaves(right),strict=True):
            np.testing.assert_allclose(np.asarray(a),np.asarray(b),rtol=2e-5,atol=2e-5)
        for original,updated in zip(jax.tree.leaves(state.policies),jax.tree.leaves(left.policies),strict=True):
            np.testing.assert_array_equal(np.asarray(original[1]),np.asarray(updated[1]))


if __name__=="__main__":unittest.main()
