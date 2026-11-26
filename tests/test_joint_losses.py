"""Analytical loss values, masking and independent scoring/trajectory gradients."""
from copy import deepcopy
import math
import unittest

import torch

from training.joint_config import load_joint_config
from training.joint_losses import JointLoss
from training.losses import RankingLoss
from training.models.original import TrainingOutput


def fixture(weights=(1.,),valid_steps=60):
    n=len(weights);paths=torch.zeros(n,6,60,2)
    paths[:,:,:,0]=torch.arange(6)[None,:,None]+2.
    paths.requires_grad_();logits=torch.zeros(n,6,requires_grad=True)
    target=torch.zeros(n,60,2)
    valid=torch.arange(60)[None].expand(n,-1)<valid_steps
    data=dict(TRAJS_POS_FUT=target,PAD_FUT=valid,TRAIN_MASK=torch.ones(n,dtype=torch.bool),
              SAMPLE_WEIGHT=torch.tensor(weights),TRAJS_TID=[str(i) for i in range(n)])
    return TrainingOutput([logits.softmax(-1)],[paths],[None],[logits]),{'TRAJS':[data]}


def preserving(coefficient=.1):
    config=load_joint_config()
    config['loss']['preservation'].update(enabled=True,coefficient=coefficient)
    return config


class JointLossTests(unittest.TestCase):
    def test_scoring_component_matches_existing_hard_best_control(self):
        output,batch=fixture((1.,3.));config=load_joint_config()
        scoring={k:v for k,v in config['loss']['scoring'].items() if k!='coefficient'}
        expected,_=RankingLoss(scoring)(output,batch)
        actual=JointLoss(config).compute(output,batch).components['scoring']
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_analytical_weighted_components_and_coefficients(self):
        output,batch=fixture((4.,));config=load_joint_config()
        config['loss']['scoring']['coefficient']=2.
        config['loss']['regression']['coefficient']=.25
        result=JointLoss(config).compute(output,batch)
        self.assertAlmostEqual(float(result.components['scoring'].detach()),4*math.log(6),places=5)
        # Smooth L1: dx=2 -> 1.5; dy=0. Mean over 60 waypoints, sum xy.
        self.assertAlmostEqual(float(result.components['regression'].detach()),6.,places=5)
        self.assertAlmostEqual(float(result.loss.detach()),8*math.log(6)+1.5,places=5)
        self.assertEqual(result.winners[0].tolist(),[0])
        self.assertFalse(result.winners[0].requires_grad)
        self.assertEqual(result.stats['winner_counts'],[1,0,0,0,0,0])

    def test_scoring_does_not_backpropagate_through_discrete_winner(self):
        output,batch=fixture();result=JointLoss().compute(output,batch)
        result.components['scoring'].backward()
        self.assertIsNone(output.trajectories[0].grad)
        self.assertLess(float(output.logits[0].grad[0,0]),0)
        self.assertGreater(float(output.logits[0].grad[0,1]),0)

    def test_regression_updates_only_selected_mode_not_logits_or_targets(self):
        output,batch=fixture();batch['TRAJS'][0]['TRAJS_POS_FUT'].requires_grad_()
        result=JointLoss().compute(output,batch);result.components['regression'].backward()
        gradient=output.trajectories[0].grad
        self.assertGreater(float(gradient[0,0,:,0].abs().sum()),0)
        self.assertEqual(int(torch.count_nonzero(gradient[:,1:])),0)
        self.assertIsNone(output.logits[0].grad)
        self.assertIsNone(batch['TRAJS'][0]['TRAJS_POS_FUT'].grad)

    def test_six_second_winner_accounts_for_late_divergence(self):
        output,batch=fixture()
        with torch.no_grad():
            output.trajectories[0][0,0,:,0]=.5
            output.trajectories[0][0,0,50:,0]=20.
            output.trajectories[0][0,1,:,0]=1.
        result=JointLoss().compute(output,batch)
        self.assertEqual(result.winners[0].tolist(),[1])
        self.assertAlmostEqual(float(result.components['regression'].detach()),.5,places=5)
        result.components['regression'].backward()
        self.assertGreater(float(output.trajectories[0].grad[0,1,50:,0].abs().sum()),0)
        self.assertEqual(int(torch.count_nonzero(output.trajectories[0].grad[0,0])),0)

    def test_component_horizons_have_independent_eligibility_and_no_zero_gradient_regression(self):
        output,batch=fixture(valid_steps=50)
        batch['TRAJS'][0]['TRAJS_POS_FUT'][:,50:]=float('nan')
        with torch.no_grad():output.trajectories[0][:,:,50:]=float('nan')
        config=load_joint_config()
        config['loss']['scoring']['horizon_s']=5.
        config['selection']['horizon_s']=5.
        config['evaluation']['horizons_s']=[5.,6.]
        result=JointLoss(config).compute(output,batch)
        self.assertEqual(result.stats['components']['scoring']['normalizer'],1)
        self.assertEqual(result.stats['components']['regression']['normalizer'],0)
        self.assertTrue(result.stats['has_supervision'])
        result.loss.backward()
        # No artificial zero trajectory gradient: AdamW should not decay a
        # regression head when only the five-second scorer has supervision.
        self.assertIsNone(output.trajectories[0].grad)

    def test_masked_context_nans_and_weights_cannot_affect_loss(self):
        output,batch=fixture((2.,float('nan')))
        data=batch['TRAJS'][0];data['TRAIN_MASK'][1]=False;data['TRAJS_TID'][1]='AV'
        data['TRAJS_POS_FUT'][1]=float('nan')
        with torch.no_grad():
            output.trajectories[0][1]=float('nan');output.logits[0][1]=float('nan')
        result=JointLoss().compute(output,batch)
        self.assertAlmostEqual(float(result.loss.detach()),2*(math.log(6)+1.5),places=5)
        self.assertEqual(result.winners[0].tolist(),[0,-1])
        result.loss.backward()
        self.assertEqual(int(torch.count_nonzero(output.trajectories[0].grad[1])),0)
        self.assertEqual(int(torch.count_nonzero(output.logits[0].grad[1])),0)

    def test_all_masked_returns_connected_zero_and_skips_teacher_requirement(self):
        output,batch=fixture()
        batch['TRAJS'][0]['TRAIN_MASK'][:]=False
        with torch.no_grad():
            output.logits[0][:]=float('nan');output.trajectories[0][:]=float('nan')
        loss,stats=JointLoss(preserving())(output,batch)
        self.assertEqual(float(loss.detach()),0.)
        self.assertFalse(stats['has_supervision']);self.assertFalse(stats['teacher_used'])
        loss.backward()
        self.assertEqual(int(torch.count_nonzero(output.trajectories[0].grad)),0)

    def test_actor_mean_and_ragged_scene_accumulation(self):
        first,batch1=fixture((1.,3.));second,batch2=fixture((2.,))
        output=TrainingOutput(first.probabilities+second.probabilities,first.trajectories+second.trajectories,
            first.auxiliary+second.auxiliary,first.logits+second.logits)
        result=JointLoss().compute(output,{'TRAJS':batch1['TRAJS']+batch2['TRAJS']})
        self.assertAlmostEqual(float(result.loss.detach()),2*(math.log(6)+1.5),places=5)
        self.assertEqual(result.stats['components']['regression']['normalizer'],3)
        self.assertEqual(result.stats['components']['regression']['weight_sum'],6.)

    def test_preservation_all_modes_native_order_detached_teacher(self):
        output,batch=fixture()
        teacher_paths=output.trajectories[0].detach().clone().requires_grad_()
        with torch.no_grad():teacher_paths[0,5,:,0]-=2.
        teacher=TrainingOutput([torch.tensor([[0.,0.,0.,0.,0.,1.]])],[teacher_paths],[None],[])
        result=JointLoss(preserving()).compute(output,batch,teacher)
        self.assertAlmostEqual(float(result.components['preservation'].detach()),1.5/6,places=6)
        result.components['preservation'].backward()
        self.assertIsNone(teacher_paths.grad)
        self.assertGreater(float(output.trajectories[0].grad[0,5].abs().sum()),0.)
        self.assertEqual(int(torch.count_nonzero(output.trajectories[0].grad[0,:5])),0)

    def test_disabled_preservation_never_reads_teacher(self):
        output,batch=fixture()
        result=JointLoss().compute(output,batch,teacher_output=object())
        self.assertFalse(result.stats['teacher_used'])
        self.assertEqual(float(result.components['preservation']),0.)

    def test_finite_coordinates_with_overflowing_distances_are_rejected(self):
        output,batch=fixture(valid_steps=60)
        with torch.no_grad():output.trajectories[0][:]=1e38
        with self.assertRaisesRegex(ValueError,'mode-selection'):JointLoss()(output,batch)

    def test_enabled_preservation_teacher_contract(self):
        output,batch=fixture();criterion=JointLoss(preserving())
        with self.assertRaisesRegex(ValueError,'requires'):criterion(output,batch)
        with self.assertRaisesRegex(ValueError,'separate'):criterion(output,batch,output)
        teacher=TrainingOutput([],[],[],[])
        with self.assertRaisesRegex(ValueError,'scene count'):criterion(output,batch,teacher)
        teacher.trajectories=[torch.zeros(1,5,60,2)]
        with self.assertRaisesRegex(ValueError,'dimensions'):criterion(output,batch,teacher)
        teacher.trajectories=[torch.full((1,6,60,2),float('nan'))]
        with self.assertRaisesRegex(ValueError,'teacher'):criterion(output,batch,teacher)

    def test_bad_supervised_values_masks_identity_and_dimensions_fail(self):
        for problem in ('weight','logit','target','prediction','mask','ego','duplicate_id','shape'):
            output,batch=fixture((1.,1.));data=batch['TRAJS'][0]
            with torch.no_grad():
                if problem=='weight':data['SAMPLE_WEIGHT'][0]=0
                if problem=='logit':output.logits[0][0,0]=float('nan')
                if problem=='target':data['TRAJS_POS_FUT'][0,59,0]=float('nan')
                if problem=='prediction':output.trajectories[0][0,3,59,0]=float('nan')
                if problem=='mask':data['TRAIN_MASK']=torch.tensor([1,2])
                if problem=='ego':data['TRAJS_TID'][0]='AV'
                if problem=='duplicate_id':data['TRAJS_TID']=['0','0']
                if problem=='shape':data['PAD_FUT']=torch.ones(2,59,dtype=torch.bool)
            with self.subTest(problem=problem),self.assertRaises(ValueError):JointLoss()(output,batch)


if __name__=='__main__':unittest.main()
