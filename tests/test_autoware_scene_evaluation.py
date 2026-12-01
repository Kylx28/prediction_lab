"""Observed-only history sampling and native capacity policy for saved scene inference."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from training.autoware_evaluation import prepare_request

ROOT=Path(__file__).resolve().parents[1]

def actor(tid,x,ego=False):
    return dict(track_id=tid,object_type='vehicle',is_ego=ego,is_target=not ego,
        states=[dict(timestep=i,time_s=(i-49)*.1,x=x+i*.1,y=0.,z=0.,heading_rad=.3,vx_mps=1.,vy_mps=0.) for i in range(50)])

def observed():
    return dict(scenario_id='test',schema_version=1,frame_id='odom',dt_s=.1,cutoff_timestep=49,
        observed_times_s=[(i-49)*.1 for i in range(50)],actors=[actor('AV',0.,True),actor('7',10.)])

class AutowareSceneTests(unittest.TestCase):
    def setUp(self):self.config=json.loads((ROOT/'config/experiment.json').read_text())
    def request(self,value):return prepare_request(value,self.config,[])

    def test_uses_last_eight_observations_and_preserves_masks_and_pose_yaw(self):
        data=observed();data['actors'][1]['states'][43]=None
        result=self.request(data)['adapted']['simpl'];history=result['agent_histories'][1]['states']
        self.assertEqual(len(history),8)
        self.assertEqual(result['history_sampling']['timesteps'],list(range(42,50)))
        self.assertFalse(history[1]['is_valid']);self.assertEqual(history[-1]['yaw'],.3)
        self.assertEqual(history[-1]['x'],data['actors'][1]['states'][-1]['x'])

    def test_older_history_does_not_enter_model_request(self):
        before=observed();after=deepcopy(before)
        after['actors'][1]['states'][0]['x']=99999.
        self.assertEqual(self.request(before),self.request(after))

    def test_capacity_keeps_ego_nearest_supported_actors_without_forcing_target(self):
        data=observed();data['actors']=[actor('AV',0.,True)]+[actor(str(i),float(i)) for i in range(1,55)]
        result=self.request(data)['adapted']['simpl']
        ids={h['agent_id'] for h in result['agent_histories']}
        self.assertEqual(len(ids),50);self.assertIn('AV',ids);self.assertNotIn('54',ids)

if __name__=='__main__':unittest.main()
