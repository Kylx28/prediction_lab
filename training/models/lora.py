"""Low-rank Q/V updates for the packed weights actually used by PyTorch MHA."""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class PackedQvLoRA(nn.Module):
    """W_eff = W_base + alpha/r * [Bq Aq; 0; Bv Av].

    This weight parametrization intentionally supports dropout zero only. Input
    activation dropout cannot be reproduced by dropping a weight matrix.
    """
    def __init__(self,weight,rank=4,alpha=8.):
        super().__init__()
        if weight.ndim!=2 or weight.shape[0]!=3*weight.shape[1] or not weight.is_floating_point():
            raise ValueError('Expected a floating packed (3*d, d) Q/K/V weight')
        dimension=weight.shape[1]
        if type(rank) is not int or not 1<=rank<=dimension:raise ValueError('Invalid LoRA rank')
        if type(alpha) not in (int,float) or not math.isfinite(alpha) or alpha<=0:raise ValueError('Invalid LoRA alpha')
        self.dimension,self.rank,self.alpha=dimension,rank,float(alpha)
        self.scale=self.alpha/rank
        self.q_A=nn.Parameter(weight.new_empty(rank,dimension))
        self.q_B=nn.Parameter(weight.new_zeros(dimension,rank))
        self.v_A=nn.Parameter(weight.new_empty(rank,dimension))
        self.v_B=nn.Parameter(weight.new_zeros(dimension,rank))
        nn.init.kaiming_uniform_(self.q_A,a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.v_A,a=math.sqrt(5))

    def delta(self):
        query=self.q_B@self.q_A;value=self.v_B@self.v_A
        return torch.cat((query,torch.zeros_like(query),value),dim=0)*self.scale

    def forward(self,weight):return weight+self.delta()


def install_qv_lora(attention,*,rank=4,alpha=8.):
    if not isinstance(attention,nn.MultiheadAttention):raise ValueError('LoRA target must be MultiheadAttention')
    if not attention._qkv_same_embed_dim or attention.in_proj_weight is None:
        raise ValueError('Separate-dimension Q/K/V attention is not supported')
    if parametrize.is_parametrized(attention,'in_proj_weight'):
        raise ValueError('Attention projection already has a parametrization')
    update=PackedQvLoRA(attention.in_proj_weight,rank,alpha)
    attention.in_proj_weight.requires_grad_(False)
    parametrize.register_parametrization(attention,'in_proj_weight',update)
    return update
