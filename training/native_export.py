"""Copy-on-merge conversion of packed LoRA weights into the native SIMPL model."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils import parametrize


def merge_native_model(model,targets):
    """Return a separate eval model; never modify the source model or checkpoint."""
    merged=deepcopy(model).eval()
    checks=[]
    with torch.no_grad():
        for name in targets:
            module=merged.get_submodule(name)
            if not parametrize.is_parametrized(module,'in_proj_weight'):
                raise ValueError(f'Missing LoRA projection: {name}')
            effective=module.in_proj_weight.detach().clone()
            base=module.parametrizations.in_proj_weight.original.detach().clone()
            dimension=base.shape[1]
            # Parametrized classes can be shared by deepcopy. Removing their
            # descriptors can invalidate the source object: replace this child
            # with a fresh native MHA instead of removing parametrizations.
            native=nn.MultiheadAttention(module.embed_dim,module.num_heads,
                dropout=module.dropout,bias=module.in_proj_bias is not None,
                add_bias_kv=module.bias_k is not None,add_zero_attn=module.add_zero_attn,
                kdim=module.kdim,vdim=module.vdim,batch_first=module.batch_first,
                device=effective.device,dtype=effective.dtype).eval()
            state={key:value.detach().clone() for key,value in module.state_dict().items()
                   if not key.startswith('parametrizations.')}
            state['in_proj_weight']=effective
            native.load_state_dict(state,strict=True)
            parent,_,child=name.rpartition('.')
            setattr(merged.get_submodule(parent) if parent else merged,child,native)
            module=native
            if not torch.equal(module.in_proj_weight,effective):raise AssertionError('Merge changed effective projection')
            if not torch.equal(module.in_proj_weight[dimension:2*dimension],base[dimension:2*dimension]):
                raise AssertionError('Merge changed key weights')
            checks.append(dict(module=name,effective_projection_exact=True,key_projection_unchanged=True))
    if any('parametrizations.' in name for name in merged.state_dict()):raise ValueError('Unmerged parametrizations remain')
    merged.requires_grad_(False)
    return merged,checks
