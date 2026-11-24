"""Gradient-enabled original SIMPL with observed-only features and separate labels.

The upstream checkout stays clean. A temporary hook exposes logits before the
existing softmax without copying or changing the decoder's forward function.
"""
from dataclasses import dataclass
from copy import deepcopy
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from benchmark.original_simpl import PINNED_COMMIT,load_upstream,source_manifest
from benchmark.project_paths import PROJECT_ROOT,model_settings
from training.data.scene_dataset import file_hash
from training.data.bag_reader import input_digest,load_config,ros_modules


def _anchors(points,centers,vectors,rotation,origin):
    if points.ndim not in (3,4) or points.shape[-1]!=2:
        raise ValueError('Points must be actor x time x xy, optionally with a mode axis')
    n=points.shape[0]
    centers,vectors,rotation,origin=[torch.as_tensor(x,dtype=points.dtype,device=points.device)
                                    for x in (centers,vectors,rotation,origin)]
    if centers.shape!=(n,2) or vectors.shape!=(n,2) or rotation.shape!=(2,2) or origin.shape!=(2,):
        raise ValueError('Coordinate anchor dimensions differ')
    if not all(torch.isfinite(x).all() for x in (points,centers,vectors,rotation,origin)):
        raise ValueError('Coordinates and anchors must be finite')
    if torch.any(torch.linalg.vector_norm(vectors,dim=-1)<1e-8):raise ValueError('Zero actor direction')
    angle=torch.atan2(vectors[:,1],vectors[:,0]);c,s=torch.cos(angle),torch.sin(angle)
    actor_rotation=torch.stack((torch.stack((c,-s),-1),torch.stack((s,c),-1)),-2)
    actor_rotation=actor_rotation.reshape(n,*([1]*(points.ndim-3)),2,2)
    centers=centers.reshape(n,*([1]*(points.ndim-2)),2)
    return centers,actor_rotation,rotation,origin


def world_to_actor(points,centers,vectors,rotation,origin):
    """Inverse of the production actor-local -> scene -> working-frame transform."""
    centers,actor_rotation,rotation,origin=_anchors(points,centers,vectors,rotation,origin)
    scene=(points-origin)@rotation
    return (scene-centers)@actor_rotation


def actor_to_world(points,centers,vectors,rotation,origin):
    centers,actor_rotation,rotation,origin=_anchors(points,centers,vectors,rotation,origin)
    return (points@actor_rotation.transpose(-1,-2)+centers)@rotation.T+origin


def attach_targets(sample,scene):
    """Join by track ID after feature construction; labels cannot enter encoders."""
    trajectories=sample['TRAJS'];ids=list(trajectories['TRAJS_TID'])
    declared=scene['targets']['actor_track_ids']
    rows=scene['targets']['actors']
    target_by_id={row['track_id']:row for row in rows}
    if len(target_by_id)!=len(rows) or declared!=ids or set(target_by_id)!=set(ids):
        raise ValueError('Supervised actor identities/order do not match native preprocessing')
    expected=np.arange(1,61)*.1
    if scene['targets']['frame_id']!=scene['input']['frame_id'] or not np.allclose(
            scene['targets']['offsets_s'],expected,rtol=0,atol=1e-9):
        raise ValueError('Target frame or six-second time grid differs')
    ordered=[target_by_id[key] for key in ids]
    valid=torch.as_tensor([row['valid'] for row in ordered],dtype=torch.bool)
    world=torch.as_tensor([row['xy_m'] for row in ordered],dtype=torch.float64)
    train=torch.as_tensor([row['train_mask'] for row in ordered],dtype=torch.bool)
    if world.shape!=(len(ids),60,2) or valid.shape!=(len(ids),60):raise ValueError('Invalid target dimensions')
    if not torch.isfinite(world[valid]).all():raise ValueError('Valid future labels must be finite')
    if any(key=='AV' and bool(train[i]) for i,key in enumerate(ids)):raise ValueError('Ego must remain context-only')
    if torch.any(train & ~valid.any(dim=1)):raise ValueError('Supervised actors require valid future labels')
    weights=torch.as_tensor([row.get('sample_weight',1.) for row in ordered],dtype=torch.float32)
    if not torch.isfinite(weights).all() or torch.any(weights<0) or torch.any(train & (weights<=0)):
        raise ValueError('Supervised sample weights must be finite and positive')
    # Remove masked NaNs before transforming; invalid placeholders remain zero in
    # both coordinate systems and are excluded from every supervised objective.
    world=torch.where(valid[...,None],world,torch.zeros_like(world))
    local=world_to_actor(world,trajectories['TRAJS_CTRS'],trajectories['TRAJS_VECS'],sample['ROT'],sample['ORIG'])
    local=torch.where(valid[...,None],local,torch.zeros_like(local)).float()
    trajectories.update(TRAJS_POS_FUT=local,PAD_FUT=valid,TRAIN_MASK=train,
        SAMPLE_WEIGHT=torch.where(train,weights,torch.zeros_like(weights)),
        TRAJS_POS_FUT_WORLD=world,
        TRAJS_ANG_FUT=torch.zeros((len(ids),60,2),dtype=torch.float32),
        TRAJS_VEL_FUT=torch.zeros((len(ids),60,2),dtype=torch.float32),
        YAW_LOSS_MASK=torch.zeros(len(ids),dtype=torch.bool))
    return sample


class OriginalSceneCollator:
    """Ragged native collation with no checkpoint/model held by the collator."""
    def __init__(self,helper=None,*,reader_config=None,upstream=None):
        self.reader_config=deepcopy(reader_config or load_config())
        self.upstream=Path(upstream or PROJECT_ROOT/'external/SIMPL')
        self.helper=helper;self.native=None

    def __getstate__(self):
        state=dict(self.__dict__);state.update(helper=None,native=None)
        return state

    def _ensure_native(self):
        if self.native is None:
            if self.helper is None:
                source_manifest(self.upstream)
                _,dataset,preprocess,_=load_upstream(self.upstream)
                self.helper=SimpleNamespace(dataset_class=dataset,preproc_class=preprocess)
            modules=ros_modules(self.reader_config)
            self.native=modules['preprocessing'].NativePreprocessor(
                self.helper,max_scene_tokens=self.reader_config['max_scene_tokens'])

    def prepare_scene(self,scene):
        if input_digest(scene['input'])!=scene['input_sha256']:raise ValueError('Observed scene input changed')
        self._ensure_native()
        prepared=self.native.prepare(scene['input'])
        contract=scene.get('feature_contract')
        if contract and (contract['actor_track_ids']!=prepared.actor_track_ids
                or contract['actor_shape']!=list(prepared.batch['ACTORS'].shape)
                or contract['lane_shape']!=list(prepared.batch['LANES'].shape)):
            raise ValueError('Prepared native features differ from dataset contract')
        keys=('SEQ_ID','CITY_NAME','ORIG','ROT','TRAJS','LANE_GRAPH','RPE')
        sample={key:prepared.batch[key][0] for key in keys}
        attach_targets(sample,scene)
        sample['TRAINING_META']=dict(scene_id=scene['scene_id'],bag_id=scene['bag_id'],
                                    split=scene['split'],input_sha256=scene['input_sha256'])
        return sample

    def __call__(self,scenes):
        if not scenes:raise ValueError('Cannot collate an empty batch')
        samples=[self.prepare_scene(scene) for scene in scenes]
        return self.native.dataset.collate_fn(samples)


@dataclass
class TrainingOutput:
    probabilities: list
    trajectories: list
    auxiliary: list
    logits: list

    @property
    def native(self):return self.probabilities,self.trajectories,self.auxiliary


class TrainableOriginalSimpl(nn.Module):
    def __init__(self,settings=None,*,device='cpu',trainable='score_head'):
        super().__init__()
        self.settings=model_settings(settings or json.loads((PROJECT_ROOT/'config/original_model.json').read_text()))
        if device not in {'cpu','cuda'}:raise ValueError('Choose cpu or cuda explicitly')
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable; no silent fallback')
        self.device=torch.device(device)
        if self.settings.get('upstream_commit')!=PINNED_COMMIT:raise ValueError('Unsupported upstream revision')
        native_options={'native_observed_steps':50,'native_encoder_steps':48,'forecast_steps':60,'dt_s':.1,
                        'history_ablation':False,'history_steps':48,'map_features':'full',
                        'map_construction':'native','token_padding':'none','history_encoding':'native'}
        if any(key in self.settings and self.settings[key]!=value for key,value in native_options.items()):
            raise ValueError('Training adapter requires native original-model features without input ablations')
        if any(value is not None for value in self.settings.get('context_limits',{}).values()):
            raise ValueError('Context ablations are not supported by the native training adapter')
        self.provenance=source_manifest(self.settings['upstream'])
        if file_hash(self.settings['checkpoint'])!=self.settings['checkpoint_sha256']:raise ValueError('Checkpoint hash mismatch')
        torch.set_num_threads(1);torch.manual_seed(self.settings.get('seed',0))
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        network,dataset,preprocess,self.net_config=load_upstream(self.settings['upstream'])
        self.helper=SimpleNamespace(dataset_class=dataset,preproc_class=preprocess)
        self.model=network(self.net_config,self.device).to(self.device)
        # Only load an explicitly configured, hash-verified local checkpoint.
        checkpoint=torch.load(self.settings['checkpoint'],map_location='cpu',weights_only=False)
        self.model.load_state_dict(checkpoint['state_dict'],strict=True)
        self.source_epoch=checkpoint.get('epoch')
        self.eval();self.set_trainable(trainable)

    def set_trainable(self,mode):
        if mode not in {'frozen','score_head','full'}:raise ValueError('Unsupported trainable mode')
        self.trainable_mode=mode
        for name,parameter in self.model.named_parameters():
            parameter.requires_grad_(mode=='full' or (mode=='score_head' and name.startswith('pred_net.cls.')))
        self.train(self.training)
        return self

    def train(self,mode=True):
        if not isinstance(mode,bool):raise ValueError('Training mode must be boolean')
        if getattr(self,'trainable_mode','frozen')=='full':
            return super().train(mode)
        # Keep all frozen dropout/normalization behavior at inference settings,
        # including when a training loop calls adapter.train() each epoch.
        super().train(False)
        self.training=mode
        if getattr(self,'trainable_mode','frozen')=='score_head':self.model.pred_net.cls.train(mode)
        return self

    def forward(self,batch):
        captured=[]
        handle=self.model.pred_net.cls.register_forward_hook(lambda module,args,output:captured.append(output))
        try:raw=self.model(self.model.pre_process(batch))
        finally:handle.remove()
        if len(captured)!=1:raise RuntimeError('Expected exactly one scorer invocation')
        all_logits=captured[0][...,0].transpose(0,1)
        logits=[all_logits[indices.to(all_logits.device)] for indices in batch['ACTOR_IDCS']]
        return TrainingOutput(raw[0],raw[1],raw[2],logits)

    def world_predictions(self,output,batch):
        return [actor_to_world(paths,batch['TRAJS'][i]['TRAJS_CTRS'],batch['TRAJS'][i]['TRAJS_VECS'],
                               batch['ROT'][i],batch['ORIG'][i]) for i,paths in enumerate(output.trajectories)]

    def parameter_report(self):
        return dict(mode=self.trainable_mode,total=sum(p.numel() for p in self.model.parameters()),
                    trainable=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                    trainable_names=[name for name,p in self.model.named_parameters() if p.requires_grad])

    def native_smoke_loss(self,output,batch):
        """Original masked loss, yaw disabled; diagnostic only, not the step-5 objective.

        Native loss does not apply SAMPLE_WEIGHT. Step 5 must implement the
        chosen weighted ranking objective explicitly, using the exposed logits.
        """
        if not any(bool(t['TRAIN_MASK'].any()) for t in batch['TRAJS']):raise ValueError('No supervised actors')
        cfg=importlib.import_module('_original_av2_config').AdvCfg().get_loss_cfg()
        cfg['yaw_loss']=False
        loss_class=importlib.import_module('simpl.av2_loss_fn').LossFunc
        return loss_class(cfg,self.device)(output.native,batch)
