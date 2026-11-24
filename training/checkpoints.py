"""Portable, hash-checked checkpoints and epoch-boundary RNG restoration."""
import hashlib
import os
from pathlib import Path
import random

import numpy as np
import torch

from .data.scene_dataset import file_hash


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def rng_state():
    state=np.random.get_state()
    return dict(python=random.getstate(),numpy=dict(generator=state[0],keys=state[1].tolist(),
        position=state[2],has_gauss=state[3],cached_gaussian=state[4]),torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state['python']);n=state['numpy']
    np.random.set_state((n['generator'],np.array(n['keys'],dtype=np.uint32),n['position'],n['has_gauss'],n['cached_gaussian']))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None:
        if not torch.cuda.is_available():raise ValueError('Checkpoint requires CUDA RNG restoration')
        torch.cuda.set_rng_state_all(state['cuda'])


def cpu_state(model):return {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}


def frozen_hash(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith('pred_net.cls.'):continue
        tensor=value.detach().cpu().contiguous()
        digest.update(str((name,list(tensor.shape),str(tensor.dtype))).encode());digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temporary);os.replace(temporary,path)
    checksum=file_hash(path)
    sidecar=path.with_suffix(path.suffix+'.sha256');temp_hash=sidecar.with_suffix(sidecar.suffix+'.tmp')
    temp_hash.write_text(checksum+'\n');os.replace(temp_hash,sidecar)
    return checksum


def load_checkpoint(path):
    path=Path(path)
    sidecar=path.with_suffix(path.suffix+'.sha256')
    if not sidecar.is_file() or file_hash(path)!=sidecar.read_text().strip():raise ValueError('Checkpoint hash verification failed')
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('schema_version')!=1 or 'state_dict' not in payload:raise ValueError('Unsupported training checkpoint')
    return payload
