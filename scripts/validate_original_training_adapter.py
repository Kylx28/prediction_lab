#!/usr/bin/env python3
"""Audit training adapter parity and gradients; no fine-tuning run or saved weights."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import importlib
import io
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F

from benchmark.original_simpl import OriginalSimplPredictor
from benchmark.project_paths import PROJECT_ROOT,project_path
from training.data.bag_reader import load_config,ros_modules
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.models.original import OriginalSceneCollator,TrainableOriginalSimpl,actor_to_world


def assert_close(actual,expected,tolerance):
    expected=torch.as_tensor(expected,device=actual.device,dtype=actual.dtype)
    difference=float((actual-expected).abs().max().detach().cpu())
    if difference>tolerance:raise AssertionError(f'Max difference {difference} exceeds {tolerance}')
    return difference


def compare_features(batch,reference):
    for key in ('ACTORS','LANES'):
        if not torch.equal(batch[key],reference[key]):raise AssertionError(f'Input features differ: {key}')
    for key in ('ORIG','ROT'):
        if not torch.equal(batch[key][0],reference[key][0]):raise AssertionError(f'Coordinate anchor differs: {key}')
    for key in batch['RPE'][0]:
        a,b=batch['RPE'][0][key],reference['RPE'][0][key]
        if a is None and b is None:continue
        if not torch.equal(a,b):raise AssertionError(f'RPE differs: {key}')


def diagnostic_ranking_loss(output,batch):
    """Hard best-ADE CE solely to exercise scorer gradients, not the step-5 loss."""
    logits,labels=[],[]
    for i,paths in enumerate(output.trajectories):
        data=batch['TRAJS'][i];mask=data['TRAIN_MASK'].to(paths.device)
        valid=data['PAD_FUT'].to(paths.device)
        target=data['TRAJS_POS_FUT'].to(paths.device)
        errors=torch.linalg.vector_norm(paths.detach()-target[:,None],dim=-1)
        ade=(errors*valid[:,None]).sum(-1)/valid.sum(-1).clamp_min(1)[:,None]
        logits.append(output.logits[i][mask]);labels.append(ade.argmin(-1)[mask])
    return F.cross_entropy(torch.cat(logits),torch.cat(labels))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=PROJECT_ROOT/'config/training/original_adapter.json')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--output')
    parser.add_argument('--allow-unreviewed',action='store_true',help='Explicit development smoke test on unassigned scenes, never validation metrics')
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if config['schema_version']!=1 or config['samples_per_bag']<1:parser.error('Invalid adapter validation config')
    output=project_path(args.output or config['output'])
    if output.exists():parser.error('Use a new report path')
    device=args.device or config['device']
    dataset=SceneDataset(project_path(config['dataset']),None,allow_unreviewed_for_smoke=args.allow_unreviewed)
    selected=[];by_bag={}
    # Reviewed corpora use training scenes for gradient tests. The current
    # unassigned corpus is allowed only by the explicit development flag.
    for scene in dataset:
        if dataset.manifest['training_ready'] and scene['split']!='train':continue
        if by_bag.get(scene['bag_id'],0)>=config['samples_per_bag']:continue
        selected.append(scene);by_bag[scene['bag_id']]=by_bag.get(scene['bag_id'],0)+1
        expected=[bag for bag,value in dataset.manifest['bag_assignments'].items()
                  if not dataset.manifest['training_ready'] or value['split']=='train']
        if len(by_bag)==len(expected) and min(by_bag.values())>=config['samples_per_bag']:break
    if not selected:raise ValueError('No suitable scenes for adapter validation')
    settings=json.loads(project_path(config['model_config']).read_text())
    adapter=TrainableOriginalSimpl(settings,device=device,trainable='frozen')
    reference=OriginalSimplPredictor(settings,device=device)
    reader_config=load_config(project_path(config['reader_config']))
    collator=OriginalSceneCollator(adapter.helper,reader_config=reader_config,upstream=adapter.settings['upstream'])
    modules=ros_modules(reader_config)
    production=importlib.import_module('simpl_original.inference')
    production_preprocessor=modules['preprocessing'].NativePreprocessor(reference,max_scene_tokens=reader_config['max_scene_tokens'])
    production_engine=production.NativeInference(reference)
    results=[];single_outputs=[]
    with torch.no_grad():
        for scene in selected:
            batch=collator([scene]);out=adapter(batch);single_outputs.append(out)
            official=reference.prepare(scene['input']);compare_features(batch,official)
            raw=reference.model(reference.model.pre_process(official))
            probability_diff=assert_close(out.probabilities[0],raw[0][0],1e-6)
            local_diff=assert_close(out.trajectories[0],raw[1][0],5e-5)
            assert_close(out.logits[0].softmax(-1),out.probabilities[0],1e-7)
            forecast=production_engine.infer(production_preprocessor.prepare(scene['input']))
            world=adapter.world_predictions(out,batch)[0]
            world_diff=assert_close(world,forecast.xy_m,2e-3)
            data=batch['TRAJS'][0]
            restored=actor_to_world(data['TRAJS_POS_FUT'].double(),data['TRAJS_CTRS'],data['TRAJS_VECS'],batch['ROT'][0],batch['ORIG'][0])
            roundtrip=assert_close(restored[data['PAD_FUT']],data['TRAJS_POS_FUT_WORLD'][data['PAD_FUT']],2e-4)
            results.append(dict(scene_id=scene['scene_id'],bag_id=scene['bag_id'],actors=len(data['TRAJS_TID']),
                supervised_actors=int(data['TRAIN_MASK'].sum()),actor_shape=list(batch['ACTORS'].shape),
                lane_shape=list(batch['LANES'].shape),probability_max_difference=probability_diff,
                local_path_max_difference_m=local_diff,production_world_max_difference_m=world_diff,
                target_coordinate_roundtrip_max_difference_m=roundtrip))
            print(f"Verified frozen parity and labels: {scene['bag_id']}",flush=True)
        batch=collator(selected);combined=adapter(batch)
        for i,single in enumerate(single_outputs):
            assert_close(combined.probabilities[i],single.probabilities[0],1e-5)
            assert_close(combined.trajectories[i],single.trajectories[0],1e-4)
    original={name:value.detach().clone() for name,value in adapter.model.state_dict().items()}
    adapter.set_trainable('score_head').train()
    if adapter.model.actor_net.training or adapter.model.fusion_net.training or adapter.model.pred_net.reg.training:
        raise AssertionError('Frozen backbone/decoder entered training mode')
    optimizer=torch.optim.SGD([p for p in adapter.parameters() if p.requires_grad],lr=config['smoke_learning_rate'])
    optimizer.zero_grad(set_to_none=True)
    out=adapter(batch);loss=diagnostic_ranking_loss(out,batch)
    if not torch.isfinite(loss):raise AssertionError('Nonfinite smoke loss')
    loss.backward()
    gradients=[name for name,p in adapter.model.named_parameters() if p.grad is not None and bool(p.grad.abs().max()>0)]
    if not gradients or any(not name.startswith('pred_net.cls.') for name in gradients):raise AssertionError('Scorer gradient boundary violated')
    if any(not torch.isfinite(p.grad).all() for p in adapter.parameters() if p.grad is not None):raise AssertionError('Nonfinite scorer gradients')
    optimizer.step();adapter.eval()
    changed=[name for name,value in adapter.model.state_dict().items() if not torch.equal(value,original[name])]
    if not changed or any(not name.startswith('pred_net.cls.') for name in changed):raise AssertionError('Scorer update changed frozen state')
    with torch.no_grad():
        updated=adapter(batch)
        for i in range(len(selected)):assert_close(updated.trajectories[i],combined.trajectories[i],0.)
    buffer=io.BytesIO();torch.save({'state_dict':adapter.model.state_dict()},buffer);buffer.seek(0)
    reloaded=TrainableOriginalSimpl(settings,device=device,trainable='frozen')
    reloaded.model.load_state_dict(torch.load(buffer,map_location=device,weights_only=True)['state_dict'],strict=True)
    with torch.no_grad():
        replay=reloaded(batch)
        for i in range(len(selected)):
            assert_close(replay.probabilities[i],updated.probabilities[i],0.)
            assert_close(replay.trajectories[i],updated.trajectories[i],0.)
    adapter.model.load_state_dict(original,strict=True)
    adapter.set_trainable('full').eval();adapter.zero_grad(set_to_none=True)
    native_loss=adapter.native_smoke_loss(adapter(batch),batch)
    if not all(torch.isfinite(value) for value in native_loss.values()):raise AssertionError('Nonfinite native masked loss')
    native_loss['loss'].backward()
    full_gradients=[name for name,p in adapter.model.named_parameters() if p.grad is not None and bool(p.grad.abs().max()>0)]
    if not any(name.startswith('actor_net.') for name in full_gradients) or not any(name.startswith('pred_net.reg.') for name in full_gradients):
        raise AssertionError('Native regression loss did not reach encoder and decoder')
    if any(not torch.isfinite(p.grad).all() for p in adapter.parameters() if p.grad is not None):raise AssertionError('Nonfinite native gradients')
    adapter.model.load_state_dict(original,strict=True);adapter.set_trainable('frozen').eval()
    if file_hash(adapter.settings['checkpoint'])!=adapter.settings['checkpoint_sha256']:raise AssertionError('Source weights changed')
    report=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),config=config,device=device,
        dataset_id=dataset.manifest['dataset_id'],dataset_training_ready=dataset.manifest['training_ready'],
        unreviewed_smoke_explicitly_allowed=args.allow_unreviewed,single_scene_parity=results,
        ragged_batch_size=len(selected),scorer_smoke_loss=float(loss.detach().cpu()),
        scorer_updated_parameters=changed,scorer_paths_unchanged=True,in_memory_checkpoint_reload='exact',
        full_backward_parameters_with_nonzero_gradients=len(full_gradients),
        native_masked_smoke_loss={k:float(v.detach().cpu()) for k,v in native_loss.items()},
        source_checkpoint_sha256=adapter.settings['checkpoint_sha256'],source_checkpoint_unchanged=True,
        fine_tuning_run=False,adapted_checkpoint_saved=False,
        scope='Frozen inference parity, target transforms, ragged batching, one temporary scorer optimizer step and full-model backward; no validation accuracy claims',
        source_sha256={str(path):file_hash(path) for path in (Path(__file__).resolve(),PROJECT_ROOT/'training/models/original.py',PROJECT_ROOT/'training/data/torch_dataset.py')})
    write_json(output,report);print(f'Passed adapter audit: {output}',flush=True)


if __name__=='__main__':main()
