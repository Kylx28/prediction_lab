"""Direct selected-mode error, gradient boundaries, masks, and epoch accounting."""
from copy import deepcopy
from pathlib import Path
import unittest
import torch
from training.joint_config import load_joint_config,validate_joint_config
from training.joint_losses import JointLoss
from training.joint_evaluation import ComponentTotals
from tests.test_joint_losses import fixture

ROOT=Path(__file__).resolve().parents[1]
def config():return load_joint_config(ROOT/'config/training/joint_full_mlp_top1.json')
def choose(output,index):
    with torch.no_grad():output.logits[0][:,index]=3.
    output.probabilities[0]=output.logits[0].softmax(-1)

class Top1JointLossTests(unittest.TestCase):
    def test_penalizes_highest_probability_mode_not_ground_truth_best(self):
        output,batch=fixture();choose(output,5)
        result=JointLoss(config()).compute(output,batch)
        self.assertEqual(result.winners[0].tolist(),[0])
        self.assertAlmostEqual(float(result.components['top1'].detach()),7.)
        result.components['top1'].backward()
        grad=output.trajectories[0].grad
        self.assertEqual(int(torch.count_nonzero(grad[:,:5])),0)
        self.assertGreater(float(grad[:,5].abs().sum()),0.)
        self.assertIsNone(output.logits[0].grad)

    def test_analytical_ade_fde_and_last_waypoint_gradient(self):
        output,batch=fixture();choose(output,4)
        with torch.no_grad():output.trajectories[0][0,4,:,0]=torch.arange(1,61)*.1
        result=JointLoss(config()).compute(output,batch)
        self.assertAlmostEqual(float(result.components['top1'].detach()),.5*3.05+.5*6.,places=5)
        result.components['top1'].backward()
        grad=output.trajectories[0].grad[0,4,:,0]
        self.assertAlmostEqual(float(grad[0]),.5/60,places=6)
        self.assertAlmostEqual(float(grad[-1]),.5+.5/60,places=6)

    def test_actor_weights_denominator_and_total_coefficient(self):
        output,batch=fixture((1.,3.));choose(output,5);cfg=config();cfg['loss']['top1']['coefficient']=.7
        result=JointLoss(cfg).compute(output,batch)
        self.assertAlmostEqual(float(result.components['top1'].detach()),14.)
        expected=sum(cfg['loss'][name]['coefficient']*loss for name,loss in result.components.items())
        torch.testing.assert_close(result.loss,expected)
        self.assertEqual(result.stats['components']['top1']['normalizer'],2)
        self.assertEqual(result.stats['components']['top1']['weight_sum'],4.)

    def test_zero_error_has_finite_gradients_and_targets_are_detached(self):
        output,batch=fixture();choose(output,5)
        with torch.no_grad():output.trajectories[0][0,5]=0.
        batch['TRAJS'][0]['TRAJS_POS_FUT'].requires_grad_()
        result=JointLoss(config()).compute(output,batch);result.components['top1'].backward()
        self.assertTrue(torch.isfinite(output.trajectories[0].grad).all())
        self.assertIsNone(batch['TRAJS'][0]['TRAJS_POS_FUT'].grad)
        self.assertEqual(float(result.components['top1'].detach()),0.)

    def test_complete_horizon_required_and_masked_nans_are_ignored(self):
        output,batch=fixture(valid_steps=50);choose(output,5)
        batch['TRAJS'][0]['TRAJS_POS_FUT'][:,50:]=float('nan')
        with torch.no_grad():output.trajectories[0][:,:,50:]=float('nan')
        result=JointLoss(config()).compute(output,batch)
        self.assertFalse(result.stats['has_supervision']);self.assertEqual(float(result.loss.detach()),0.)
        self.assertEqual(result.stats['components']['top1']['normalizer'],0)
        result.loss.backward();self.assertTrue(torch.isfinite(output.trajectories[0].grad).all())

    def test_disabled_option_matches_previous_loss(self):
        output,batch=fixture();choose(output,5)
        original=load_joint_config();optional=deepcopy(original)
        optional['loss']['top1']=deepcopy(config()['loss']['top1'])
        optional['loss']['top1'].update(enabled=False,coefficient=0.)
        a=JointLoss(original).compute(output,batch);b=JointLoss(optional).compute(output,batch)
        torch.testing.assert_close(a.loss,b.loss,rtol=0,atol=0)
        self.assertEqual(b.stats['components']['top1']['normalizer'],0)

    def test_epoch_totals_use_actor_counts_across_variable_batches(self):
        cfg=config();criterion=JointLoss(cfg);totals=ComponentTotals(cfg['loss'])
        for weights in [(1.,),(3.,2.)]:
            output,batch=fixture(weights);choose(output,5)
            totals.update(criterion.compute(output,batch).stats)
        report=totals.report()['loss_components']['top1']
        self.assertEqual(report['normalizer'],3)
        self.assertAlmostEqual(report['loss'],14.)

    def test_selection_uses_ade_first_and_config_rejects_ambiguous_settings(self):
        cfg=config();self.assertEqual(cfg['selection']['metrics'],['mean_ade_m','mean_fde_m','miss_rate'])
        for key,value in [('coefficient',0.),('coefficient',float('nan')),('detach_selection',False),('ade_weight',-1.),('horizon_s',5.),('enabled',False),('require_complete_horizon',False)]:
            bad=deepcopy(cfg);bad['loss']['top1'][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):validate_joint_config(bad)
        bad=deepcopy(cfg);bad['loss']['top1'].update(ade_weight=0.,fde_weight=0.)
        with self.assertRaises(ValueError):validate_joint_config(bad)

if __name__=='__main__':unittest.main()
