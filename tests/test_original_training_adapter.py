"""Training adapter coordinate, identity, gradient and freeze-boundary checks."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from benchmark.project_paths import PROJECT_ROOT
from training.data.torch_dataset import SceneDataset
from training.models.original import TrainableOriginalSimpl,actor_to_world,attach_targets,world_to_actor


class CoordinateTests(unittest.TestCase):
    def anchors(self):
        return (torch.tensor([[2.,3.],[-4.,5.]],dtype=torch.float64),
                torch.tensor([[1.,0.],[0.,1.]],dtype=torch.float64),
                torch.tensor([[0.,-1.],[1.,0.]],dtype=torch.float64),
                torch.tensor([100.,200.],dtype=torch.float64))

    def test_known_two_rotation_transform(self):
        local=torch.tensor([[[1.,0.]],[[1.,0.]]],dtype=torch.float64)
        world=actor_to_world(local,*self.anchors())
        torch.testing.assert_close(world,torch.tensor([[[97.,203.]],[[94.,196.]]],dtype=torch.float64))
        torch.testing.assert_close(world_to_actor(world,*self.anchors()),local)

    def test_all_six_modes_roundtrip_and_gradients(self):
        torch.manual_seed(1)
        points=torch.randn(2,6,60,2,dtype=torch.float64,requires_grad=True)
        restored=world_to_actor(actor_to_world(points,*self.anchors()),*self.anchors())
        torch.testing.assert_close(restored,points,rtol=0,atol=1e-12)
        restored.square().mean().backward()
        self.assertTrue(torch.isfinite(points.grad).all())

    def test_bad_anchors_are_rejected(self):
        anchors=list(self.anchors());anchors[1]=torch.zeros(2,2)
        with self.assertRaises(ValueError):actor_to_world(torch.zeros(2,60,2),*anchors)


class TargetAttachmentTests(unittest.TestCase):
    def data(self):
        sample={'ORIG':torch.tensor([100.,200.]),'ROT':torch.eye(2),
                'TRAJS':{'TRAJS_TID':['7','AV'],'TRAJS_CTRS':torch.tensor([[1.,2.],[3.,4.]]),
                         'TRAJS_VECS':torch.tensor([[1.,0.],[0.,1.]])}}
        rows=[dict(track_id=key,xy_m=[[102.,202.]]*60,valid=[key=='7']*60,
                   train_mask=key=='7',sample_weight=2.) for key in ['7','AV']]
        scene={'input':{'frame_id':'odom'},'targets':{'frame_id':'odom','actor_track_ids':['7','AV'],
               'offsets_s':[i/10 for i in range(1,61)],'actors':rows}}
        return sample,scene

    def test_targets_match_by_id_and_masks_weights_are_explicit(self):
        sample,scene=self.data();scene['targets']['actors'].reverse()
        attach_targets(sample,scene);t=sample['TRAJS']
        torch.testing.assert_close(t['TRAJS_POS_FUT'][0,0],torch.tensor([1.,0.]))
        self.assertTrue(t['PAD_FUT'][0].all());self.assertFalse(t['PAD_FUT'][1].any())
        self.assertEqual(t['TRAIN_MASK'].tolist(),[True,False])
        self.assertEqual(t['SAMPLE_WEIGHT'].tolist(),[2.,0.])
        self.assertFalse(t['YAW_LOSS_MASK'].any())

    def test_masked_nonfinite_placeholders_are_sanitized(self):
        sample,scene=self.data()
        scene['targets']['actors'][0]['valid'][-1]=False
        scene['targets']['actors'][0]['xy_m'][-1]=[float('nan'),float('nan')]
        attach_targets(sample,scene)
        self.assertEqual(sample['TRAJS']['TRAJS_POS_FUT'][0,-1].tolist(),[0.,0.])
        self.assertTrue(torch.isfinite(sample['TRAJS']['TRAJS_POS_FUT']).all())

    def test_valid_nonfinite_labels_and_bad_identity_are_rejected(self):
        sample,scene=self.data();scene['targets']['actors'][0]['xy_m'][0]=[float('nan'),0.]
        with self.assertRaises(ValueError):attach_targets(sample,scene)
        sample,scene=self.data();scene['targets']['actors'][0]['track_id']='wrong'
        with self.assertRaises(ValueError):attach_targets(sample,scene)

    def test_ego_supervision_and_bad_offsets_are_rejected(self):
        sample,scene=self.data();scene['targets']['actors'][1]['train_mask']=True
        with self.assertRaises(ValueError):attach_targets(sample,scene)
        sample,scene=self.data();scene['targets']['offsets_s'][0]=0.
        with self.assertRaises(ValueError):attach_targets(sample,scene)


class TrainableModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter=TrainableOriginalSimpl(device='cpu',trainable='frozen')
        cls.original={key:value.clone() for key,value in cls.adapter.model.state_dict().items()}

    def setUp(self):
        self.adapter.model.load_state_dict(self.original,strict=True)
        self.adapter.set_trainable('frozen').eval();self.adapter.zero_grad(set_to_none=True)

    def batch(self):
        torch.manual_seed(9)
        return dict(ACTORS=torch.randn(3,14,48),ACTOR_IDCS=[torch.tensor([0,1]),torch.tensor([2])],
                    LANES=torch.randn(5,10,16),LANE_IDCS=[torch.tensor([0,1,2]),torch.tensor([3,4])],
                    RPE=[dict(scene=torch.randn(5,5,5),scene_mask=None),
                         dict(scene=torch.randn(5,3,3),scene_mask=None)])

    def test_ragged_outputs_and_logits_leave_no_hooks(self):
        batch=self.batch()
        with torch.no_grad():output=self.adapter(batch)
        self.assertEqual([list(t.shape) for t in output.trajectories],[[2,6,60,2],[1,6,60,2]])
        for logits,probability in zip(output.logits,output.probabilities):
            torch.testing.assert_close(logits.softmax(-1),probability,rtol=0,atol=1e-7)
        self.assertFalse(self.adapter.model.pred_net.cls._forward_hooks)

    def test_scorer_update_cannot_change_candidate_paths(self):
        batch=self.batch();self.adapter.set_trainable('score_head').train()
        report=self.adapter.parameter_report()
        self.assertTrue(all(name.startswith('pred_net.cls.') for name in report['trainable_names']))
        self.assertFalse(self.adapter.model.actor_net.training)
        self.assertFalse(self.adapter.model.fusion_net.training)
        self.assertFalse(self.adapter.model.pred_net.reg.training)
        optimizer=torch.optim.SGD([p for p in self.adapter.parameters() if p.requires_grad],lr=.001)
        output=self.adapter(batch)
        loss=F.cross_entropy(torch.cat(output.logits),torch.zeros(3,dtype=torch.long))
        loss.backward();optimizer.step()
        self.adapter.eval()
        with torch.no_grad():updated=self.adapter(batch)
        for before,after in zip(output.trajectories,updated.trajectories):
            self.assertTrue(torch.equal(before,after))
        changed=[key for key,value in self.adapter.model.state_dict().items() if not torch.equal(value,self.original[key])]
        self.assertTrue(changed);self.assertTrue(all(key.startswith('pred_net.cls.') for key in changed))
        self.assertTrue(all(p.grad is None for name,p in self.adapter.model.named_parameters() if not name.startswith('pred_net.cls.')))

    def test_future_label_values_cannot_affect_forward(self):
        batch=self.batch()
        with torch.no_grad():before=self.adapter(batch)
        batch['TRAJS']=[{'TRAJS_POS_FUT':torch.full((2,60,2),100000.)}]
        with torch.no_grad():after=self.adapter(batch)
        for a,b in zip(before.trajectories,after.trajectories):self.assertTrue(torch.equal(a,b))

    def test_full_mode_exposes_backbone_parameters(self):
        self.adapter.set_trainable('full').train()
        self.assertTrue(all(p.requires_grad for p in self.adapter.model.parameters()))
        self.assertTrue(self.adapter.model.fusion_net.training)
        with self.assertRaises(ValueError):self.adapter.set_trainable('lora_not_implemented')


class DatasetGuardTests(unittest.TestCase):
    def test_unreviewed_dataset_requires_explicit_smoke_opt_in(self):
        root=PROJECT_ROOT/'datasets/manual_scenes_v1'
        if not root.is_dir():self.skipTest('Prepare the manual scene corpus first')
        with self.assertRaises(ValueError):SceneDataset(root)
        dataset=SceneDataset(root,split='unassigned',allow_unreviewed_for_smoke=True)
        self.assertEqual(next(iter(dataset))['split'],'unassigned')


if __name__=='__main__':unittest.main()
