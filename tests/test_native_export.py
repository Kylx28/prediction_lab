"""Native export preserves the source and exact effective Q/V and head tensors."""
import unittest
import torch
from torch import nn
from torch.nn.utils import parametrize
from training.models.lora import install_qv_lora
from training.native_export import merge_native_model

class NativeExportTests(unittest.TestCase):
    def test_merge_is_independent_and_matches_attention_outputs(self):
        torch.manual_seed(7)
        model=nn.Module();model.attention=nn.MultiheadAttention(8,2,batch_first=True).eval()
        model.head=nn.Linear(8,2)
        update=install_qv_lora(model.attention,rank=2,alpha=4)
        with torch.no_grad():update.q_B.normal_(std=.03);update.v_B.normal_(std=.03)
        initial={k:v.clone() for k,v in model.state_dict().items()}
        merged,checks=merge_native_model(model,['attention'])
        self.assertTrue(parametrize.is_parametrized(model.attention,'in_proj_weight'))
        self.assertFalse(parametrize.is_parametrized(merged.attention,'in_proj_weight'))
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in initial.items()))
        self.assertTrue(torch.equal(merged.head.weight,model.head.weight))
        self.assertTrue(checks[0]['key_projection_unchanged'])
        self.assertTrue(all(not p.requires_grad for p in merged.parameters()))
        x=torch.randn(2,5,8)
        with torch.no_grad():
            a=model.attention(x,x,x,need_weights=False)[0]
            b=merged.attention(x,x,x,need_weights=False)[0]
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
        with torch.no_grad():merged.head.weight.add_(1)
        self.assertTrue(torch.equal(model.head.weight,initial['head.weight']))

    def test_refuses_unparametrized_target(self):
        model=nn.Module();model.attention=nn.MultiheadAttention(8,2)
        with self.assertRaisesRegex(ValueError,'Missing LoRA'):merge_native_model(model,['attention'])

if __name__=='__main__':unittest.main()
