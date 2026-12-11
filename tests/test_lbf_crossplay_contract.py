"""CPU artifact validation; never initializes a game, GPU or learned policy."""
import copy
import unittest

from lbf_gpu.crossplay import (FORMAT, check_case, check_cell, digest, matrix_summary,
                              summarize)


class CrossplayContract(unittest.TestCase):
    def fixture(self, row="a", column="a"):
        protocol = dict(candidate_ids=["a", "b"], evaluation_seed=12, episodes_per_role=1,
                        environment=dict(num_food=3,horizon=100,force_coop=True))
        episodes=[]
        for placement in (0,1):
            episodes.append(dict(board_id=0,candidate_physical_agent=placement,episode_length=40,
                food_collected=3,completed=True,any_food=True,invalid_actions=0,
                collection_events_with_both_load=3,team_return=0.5,native_agent_returns=[0.5,0.5],
                initial_agent_positions=[[1,2],[3,4]],agent_levels=[1,2],
                food_positions=[[1,3],[2,4],[5,6]],food_levels=[3,3,3]))
        case=summarize(episodes,3)
        case.update(episodes=episodes,per_placement={})
        for placement in (0,1):
            one=summarize([episodes[placement]],3);one['episodes']=one.pop('n_episodes')
            case['per_placement'][str(placement)]=one
        cell=dict(format=FORMAT,protocol_sha256=digest(protocol),row_candidate_id=row,
                  column_adaptive_partner_id=column,seed=12,all_numerical_arrays_on_gpu=True,
                  case=case,is_cotrained_pair=row==column)
        self.sign(cell)
        return protocol,cell

    @staticmethod
    def sign(cell):
        cell.pop('payload_sha256',None);cell['payload_sha256']=digest(cell)

    def test_valid_saved_cell(self):
        protocol,cell=self.fixture()
        self.assertIs(check_cell(cell,protocol,'a','a'),cell)

    def test_payload_and_pairing_corruption_rejected(self):
        protocol,cell=self.fixture()
        cell['case']['success_rate']=0.5
        with self.assertRaisesRegex(ValueError,'checksum'):check_cell(cell,protocol,'a','a')
        self.sign(cell)
        with self.assertRaisesRegex(ValueError,'pairing'):check_cell(cell,protocol,'a','b')

    def test_episode_summary_and_reward_double_count_rejected(self):
        for change in ('success','reward','length','load'):
            protocol,cell=self.fixture()
            if change=='success': cell['case']['success_rate']=0.5
            if change=='reward': cell['case']['episodes'][0]['team_return']=1.0
            if change=='length': cell['case']['episodes'][0]['episode_length']=101
            if change=='load': cell['case']['episodes'][0]['collection_events_with_both_load']=0
            self.sign(cell)
            with self.assertRaises(ValueError):check_cell(cell,protocol,'a','a')

    def test_unmatched_boards_and_roles_rejected(self):
        for change in ('board','role'):
            protocol,cell=self.fixture()
            if change=='board':cell['case']['episodes'][1]['food_positions'][0][0]=6
            else:cell['case']['episodes'][1]['candidate_physical_agent']=0
            self.sign(cell)
            with self.assertRaises(ValueError):check_cell(cell,protocol,'a','a')

    def test_matrix_requires_every_cell_and_correct_axes(self):
        protocol,_=self.fixture()
        cells={(r,c):self.fixture(r,c)[1] for r in ('a','b') for c in ('a','b')}
        result=matrix_summary(cells,protocol)
        self.assertEqual(result['evaluated_episodes'],8)
        self.assertEqual(result['summaries']['diagonal']['cells'],2)
        self.assertEqual(result['summaries']['off_diagonal']['cells'],2)
        self.assertEqual(result['matrices']['mean_team_return'],[[0.5,0.5],[0.5,0.5]])
        del cells['a','b']
        with self.assertRaisesRegex(ValueError,'Every matrix cell'):matrix_summary(cells,protocol)


if __name__=='__main__':
    unittest.main()
