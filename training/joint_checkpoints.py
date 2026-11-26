"""Checksummed joint checkpoints and model-specific frozen-state verification."""
from copy import deepcopy
import hashlib
from pathlib import Path

import torch

from .data.scene_dataset import file_hash
from .models.joint import JointOriginalSimpl


MODEL_TYPE='original_simpl_lora'


def parameter_manifest(adapter):
    adapter.assert_trainability()
    parameters=dict(adapter.model.named_parameters())
    return dict(mode=adapter.trainable_mode,roles=adapter.parameter_roles(),
        trainable_names=sorted(name for name,p in parameters.items() if p.requires_grad),
        tensors={name:dict(shape=list(value.shape),dtype=str(value.dtype))
                 for name,value in adapter.model.state_dict().items()})


def frozen_state_hash(model,trainable_names):
    excluded=set(trainable_names);digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name in excluded:continue
        tensor=value.detach().cpu().contiguous()
        digest.update(str((name,list(tensor.shape),str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_joint_checkpoint(path):
    path=Path(path);sidecar=path.with_suffix(path.suffix+'.sha256')
    if not sidecar.is_file() or file_hash(path)!=sidecar.read_text().strip():
        raise ValueError('Joint checkpoint hash verification failed')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if (payload.get('schema_version')!=2 or payload.get('model_type')!=MODEL_TYPE
            or payload.get('artifact_kind') not in {'resume','best_model'}):
        raise ValueError('Unsupported joint checkpoint')
    required={'state_dict','parameter_manifest','frozen_state_sha256','config','model_settings',
              'base_checkpoint_sha256','upstream_commit','signature','smoke'}
    if not required<=payload.keys():raise ValueError('Incomplete joint checkpoint metadata')
    return payload


def verify_and_load_state(adapter,state,manifest,expected_frozen):
    if parameter_manifest(adapter)!=manifest:raise ValueError('Checkpoint parameter policy or model dimensions differ')
    current=adapter.model.state_dict()
    if set(current)!=set(state):raise ValueError('Checkpoint state keys differ')
    for name,value in state.items():
        if (not isinstance(value,torch.Tensor) or value.shape!=current[name].shape
                or value.dtype!=current[name].dtype or not bool(torch.isfinite(value).all())):
            raise ValueError(f'Invalid checkpoint tensor: {name}')
    adapter.model.load_state_dict(state,strict=True)
    if frozen_state_hash(adapter.model,manifest['trainable_names'])!=expected_frozen:
        raise ValueError('Checkpoint changed frozen base weights or buffers')
    adapter.assert_trainability()


def restore_joint_adapter(checkpoint,*,device='cpu',adapter_factory=JointOriginalSimpl):
    """Reconstruct LoRA before loading. Evaluation may choose another device."""
    config=deepcopy(checkpoint['config']);config['device']=device
    adapter=adapter_factory(checkpoint['model_settings'],experiment=config,device=device,
                            trainable=config['adaptation']['mode'])
    if (adapter.settings['checkpoint_sha256']!=checkpoint['base_checkpoint_sha256']
            or adapter.settings['upstream_commit']!=checkpoint['upstream_commit']):
        raise ValueError('Joint checkpoint pretrained source differs')
    frozen=frozen_state_hash(adapter.model,parameter_manifest(adapter)['trainable_names'])
    if frozen!=checkpoint['frozen_state_sha256']:raise ValueError('Joint checkpoint frozen-source fingerprint differs')
    verify_and_load_state(adapter,checkpoint['state_dict'],checkpoint['parameter_manifest'],frozen)
    return adapter.eval()
