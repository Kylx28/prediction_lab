"""Packed attention execution, LoRA parity and actual SIMPL gradient boundaries."""
from copy import deepcopy
import io
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from training.joint_config import load_joint_config,validate_joint_config
from training.models.joint import JointOriginalSimpl
from training.models.lora import PackedQvLoRA,install_qv_lora
from training.models.original import TrainableOriginalSimpl


class PackedAttentionTests(unittest.TestCase):
    def test_actual_cross_attention_uses_updates_with_exact_key_preservation(self):
        torch.manual_seed(2)
        attention=nn.MultiheadAttention(8,2,dropout=0.).eval()
        reference=deepcopy(attention)
        base=attention.in_proj_weight.detach().clone()
        update=install_qv_lora(attention,rank=2,alpha=4)
        query=torch.randn(1,3,8);memory=torch.randn(5,3,8)
        mask=torch.zeros(3,5,dtype=torch.bool);mask[0,-1]=True
        def forward(module):return module(query,memory,memory,key_padding_mask=mask,need_weights=False)[0]
        with torch.no_grad():
            original=forward(reference)
            torch.testing.assert_close(forward(attention),original,rtol=0,atol=0)
            update.q_B.normal_(std=.03);update.v_B.normal_(std=.03)
            effective=base+update.delta()
            reference.in_proj_weight.copy_(effective)
            torch.testing.assert_close(forward(attention),forward(reference),rtol=0,atol=0)
            self.assertFalse(torch.equal(forward(attention),original))
            self.assertTrue(torch.equal(attention.in_proj_weight[8:16],base[8:16]))
        forward(attention).square().mean().backward()
        self.assertIsNone(attention.parametrizations.in_proj_weight.original.grad)
        for p in update.parameters():self.assertTrue(torch.isfinite(p.grad).all())
        with self.assertRaises(ValueError):install_qv_lora(attention)

    def test_invalid_packed_attention_contracts_are_rejected(self):
        for rank in (0,True,9):
            with self.assertRaises(ValueError):PackedQvLoRA(torch.randn(24,8),rank=rank)
        with self.assertRaises(ValueError):PackedQvLoRA(torch.randn(8,8))
        with self.assertRaises(ValueError):install_qv_lora(nn.Linear(8,8))
        with self.assertRaises(ValueError):install_qv_lora(nn.MultiheadAttention(8,2,kdim=4))
        config=load_joint_config();config['adaptation']['lora']['dropout']=.1
        with self.assertRaisesRegex(ValueError,'dropout zero'):validate_joint_config(config)


class JointModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter=JointOriginalSimpl(device='cpu')
        cls.reference=TrainableOriginalSimpl(device='cpu',trainable='frozen').eval()
        cls.initial={name:value.clone() for name,value in cls.adapter.model.state_dict().items()}

    def setUp(self):
        self.adapter.model.load_state_dict(self.initial,strict=True)
        self.adapter.set_trainable('lora_joint').eval().zero_grad(set_to_none=True)

    def batch(self):
        torch.manual_seed(9)
        return dict(ACTORS=torch.randn(3,14,48),ACTOR_IDCS=[torch.tensor([0,1]),torch.tensor([2])],
                    LANES=torch.randn(5,10,16),LANE_IDCS=[torch.tensor([0,1,2]),torch.tensor([3,4])],
                    RPE=[dict(scene=torch.randn(5,5,5),scene_mask=None),
                         dict(scene=torch.randn(5,3,3),scene_mask=None)])

    def lora(self):
        return [self.adapter.model.get_submodule(name).parametrizations.in_proj_weight[0]
                for name in self.adapter.target_modules]

    def test_zero_update_preserves_native_outputs_and_initial_counts(self):
        batch=self.batch()
        with torch.no_grad():a=self.reference(batch);b=self.adapter(batch)
        for before,after in zip(a.trajectories,b.trajectories):
            torch.testing.assert_close(after,before,rtol=0,atol=5e-5)
        for before,after in zip(a.probabilities,b.probabilities):
            torch.testing.assert_close(after,before,rtol=0,atol=1e-6)
        report=self.adapter.parameter_report()
        self.assertEqual(report['added_lora_parameters'],8192)
        self.assertEqual(report['groups']['lora']['parameters'],8192)
        self.assertEqual(report['groups']['score_head']['parameters'],33665)
        self.assertEqual(report['trainable'],sum(g['parameters'] for g in report['groups'].values()))
        self.assertTrue(all(torch.count_nonzero(update.delta())==0 for update in self.lora()))

    def test_modes_and_frozen_module_behavior(self):
        self.adapter.train()
        self.assertTrue(self.adapter.training)
        self.assertFalse(self.adapter.model.actor_net.training)
        self.assertFalse(self.adapter.model.lane_net.training)
        self.assertFalse(self.adapter.model.fusion_net.training)
        self.assertFalse(self.adapter.model.pred_net.multihead_proj.training)
        self.assertFalse(self.adapter.model.pred_net.reg[0].training)
        self.assertTrue(self.adapter.model.pred_net.reg[6].training)
        self.assertTrue(self.adapter.model.pred_net.cls.training)
        self.adapter.set_trainable('lora_score').train()
        self.assertFalse(self.adapter.parameter_roles()['regression_head'])
        self.assertFalse(self.adapter.model.pred_net.reg[6].training)
        self.adapter.set_trainable('frozen').train()
        self.assertFalse(any(p.requires_grad for p in self.adapter.parameters()))
        self.assertFalse(self.adapter.model.pred_net.cls.training)
        with self.assertRaises(ValueError):self.adapter.set_trainable('full')

    def test_scoring_reaches_all_qv_adapters_but_not_regression(self):
        self.adapter.train();output=self.adapter(self.batch())
        F.cross_entropy(torch.cat(output.logits),torch.zeros(3,dtype=torch.long)).backward()
        for update in self.lora():
            for name in ('q_B','v_B'):
                gradient=getattr(update,name).grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(float(gradient.abs().max()),0.)
            for name in ('q_A','v_A'):
                self.assertEqual(int(torch.count_nonzero(getattr(update,name).grad)),0)
        self.assertTrue(any(p.grad is not None for p in self.adapter.model.pred_net.cls.parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.model.pred_net.reg.parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.model.actor_net.parameters()))

    def test_regression_reaches_fusion_and_only_final_decoder_layer(self):
        self.adapter.train();output=self.adapter(self.batch())
        sum(path[:,0].square().mean() for path in output.trajectories).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.adapter.model.pred_net.reg[6].parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.model.pred_net.reg[:6].parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.model.pred_net.cls.parameters()))
        self.assertTrue(all(float(update.v_B.grad.abs().max())>0 for update in self.lora()))

    def test_optimizer_update_preserves_every_frozen_weight_and_buffer(self):
        self.adapter.train();batch=self.batch();output=self.adapter(batch)
        loss=F.cross_entropy(torch.cat(output.logits),torch.zeros(3,dtype=torch.long))
        loss=loss+sum(path[:,0].square().mean() for path in output.trajectories)
        loss.backward()
        optimizer=torch.optim.SGD([p for p in self.adapter.parameters() if p.requires_grad],lr=.001)
        optimizer.step();self.adapter.eval()
        trainable=set(self.adapter.parameter_report()['trainable_names'])
        changed=[name for name,value in self.adapter.model.state_dict().items() if not torch.equal(value,self.initial[name])]
        self.assertTrue(changed)
        self.assertTrue(set(changed)<=trainable)
        with torch.no_grad():updated=self.adapter(batch)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(output.trajectories,updated.trajectories)))
        self.adapter.set_trainable('lora_score')
        self.assertTrue(all(p.grad is None for p in self.adapter.model.pred_net.reg[6].parameters()))

    def test_lora_score_can_move_paths_with_frozen_regression_weights(self):
        self.adapter.set_trainable('lora_score').train();batch=self.batch()
        before=self.adapter(batch)
        F.cross_entropy(torch.cat(before.logits),torch.zeros(3,dtype=torch.long)).backward()
        optimizer=torch.optim.SGD([p for p in self.adapter.parameters() if p.requires_grad],lr=.01)
        optimizer.step();self.adapter.eval()
        with torch.no_grad():after=self.adapter(batch)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before.trajectories,after.trajectories)))
        for name,value in self.adapter.model.pred_net.reg.state_dict().items():
            self.assertTrue(torch.equal(value,self.initial['pred_net.reg.'+name]))

    def test_parametrized_state_reload_after_update(self):
        with torch.no_grad():
            self.lora()[0].q_B.fill_(.02);self.lora()[0].v_B.fill_(.01)
            self.adapter.model.pred_net.reg[6].bias.add_(.1)
        batch=self.batch()
        with torch.no_grad():before=self.adapter(batch)
        buffer=io.BytesIO();torch.save(self.adapter.model.state_dict(),buffer);buffer.seek(0)
        restored=JointOriginalSimpl(device='cpu')
        restored.model.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
        restored.eval()
        with torch.no_grad():after=restored(batch)
        for a,b in zip(before.trajectories,after.trajectories):torch.testing.assert_close(a,b,rtol=0,atol=0)
        for a,b in zip(before.probabilities,after.probabilities):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_entire_regression_mlp_has_gradients_and_updates_with_frozen_backbone(self):
        config=load_joint_config();config['adaptation']['regression_head']='pred_net.reg'
        config['early_stopping_patience']=None
        adapter=JointOriginalSimpl(experiment=config,device='cpu').train()
        before={name:p.detach().clone() for name,p in adapter.model.named_parameters()}
        roles=adapter.parameter_roles();reg_names=roles['regression_head']
        self.assertEqual(set(reg_names),{'pred_net.reg.'+name for name,_ in adapter.model.pred_net.reg.named_parameters()})
        self.assertIn('pred_net.reg.0.weight',reg_names)
        self.assertIn('pred_net.reg.6.weight',reg_names)
        self.assertTrue(all(m.training for m in adapter.model.pred_net.reg.modules()))
        self.assertFalse(adapter.model.actor_net.training)
        output=adapter(self.batch())
        loss=sum(t.square().mean() for t in output.trajectories)+sum(t.square().mean() for t in output.logits)
        loss.backward()
        for name,p in adapter.model.named_parameters():
            if name in reg_names:self.assertIsNotNone(p.grad)
            if not p.requires_grad:self.assertIsNone(p.grad)
        optimizer=torch.optim.SGD([p for p in adapter.parameters() if p.requires_grad],lr=.01)
        optimizer.step()
        self.assertFalse(torch.equal(before['pred_net.reg.0.weight'],adapter.model.pred_net.reg[0].weight))
        for name,p in adapter.model.named_parameters():
            if not p.requires_grad:self.assertTrue(torch.equal(before[name],p))
        restored=JointOriginalSimpl(experiment=config,device='cpu').eval()
        restored.model.load_state_dict(adapter.model.state_dict(),strict=True)
        adapter.eval();batch=self.batch()
        with torch.no_grad():a=adapter(batch);b=restored(batch)
        for x,y in zip(a.trajectories,b.trajectories):torch.testing.assert_close(x,y,rtol=0,atol=0)
        self.assertEqual(adapter.parameter_report()['trainable'],restored.parameter_report()['trainable'])

    def test_trainability_guard_detects_accidental_unfreezing(self):
        next(self.adapter.model.actor_net.parameters()).requires_grad_(True)
        with self.assertRaises(AssertionError):self.adapter.assert_trainability()


if __name__=='__main__':unittest.main()
