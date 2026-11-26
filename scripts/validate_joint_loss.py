#!/usr/bin/env python3
"""Exercise the actual joint objective on training scenes without a fine-tuning run."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from benchmark.project_paths import PROJECT_ROOT,project_path
from scripts.validate_joint_adapter import gradient_report
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.joint_config import load_joint_config
from training.joint_losses import JointLoss
from training.models.joint import JointOriginalSimpl
from training.models.original import OriginalSceneCollator,TrainableOriginalSimpl


def gradient_norms(adapter):
    parameters=dict(adapter.model.named_parameters())
    return {role:float(torch.sqrt(sum((parameters[name].grad.detach().float().square().sum()
        for name in names if parameters[name].grad is not None),torch.zeros((),device=adapter.device))))
        for role,names in adapter.parameter_roles().items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--scenes',type=int,default=3,help='One scene per distinct training bag')
    parser.add_argument('--output',default='reports/joint_loss/validation.json')
    args=parser.parse_args();config=load_joint_config(args.config)
    if args.scenes<1:parser.error('--scenes must be positive')
    path=project_path(args.output)
    if path.exists():parser.error('Use a new report path')
    dataset=SceneDataset(project_path(config['dataset']),'train')
    scenes=[];bags=set()
    for scene in dataset:
        if scene['bag_id'] in bags:continue
        scenes.append(scene);bags.add(scene['bag_id'])
        if len(scenes)==args.scenes:break
    if len(scenes)!=args.scenes:raise ValueError('Not enough distinct training bags')
    adapter=JointOriginalSimpl(experiment=config,device=args.device,trainable='lora_joint')
    collator=OriginalSceneCollator(adapter.helper,reader_config=dataset.manifest['reader_config'],upstream=adapter.settings['upstream'])
    batch=collator(scenes)
    # Always exercise the default teacher-free objective first. The enabled
    # teacher path is a separate diagnostic, not an automatic training setting.
    default_config=deepcopy(config);default_config['loss']['preservation'].update(enabled=False,coefficient=0.)
    criterion=JointLoss(default_config)
    initial={name:value.detach().clone() for name,value in adapter.model.state_dict().items()}
    components={}
    adapter.train()
    for name in ('scoring','regression'):
        adapter.zero_grad(set_to_none=True)
        result=criterion.compute(adapter(batch),batch)
        if not result.stats['components'][name]['normalizer']:raise AssertionError('No eligible component targets')
        result.components[name].backward();gradients=gradient_report(adapter)
        if not gradients['lora']:raise AssertionError(f'{name} did not reach fusion LoRA')
        if name=='scoring' and (not gradients['score_head'] or gradients['regression_head']):
            raise AssertionError('Scoring gradient boundary differs')
        if name=='regression' and (not gradients['regression_head'] or gradients['score_head']):
            raise AssertionError('Regression gradient boundary differs')
        components[name]=dict(stats=result.stats['components'][name],nonzero_gradients=gradients,
                              gradient_norms=gradient_norms(adapter))
        print(f'{name}: loss={components[name]["stats"]["loss"]:.6f}; gradient norms={components[name]["gradient_norms"]}',flush=True)
    adapter.zero_grad(set_to_none=True);before=adapter(batch)
    result=criterion.compute(before,batch);result.loss.backward();gradient_report(adapter)
    optimizer=torch.optim.SGD([p for p in adapter.parameters() if p.requires_grad],lr=.0001)
    optimizer.step();adapter.eval();adapter.assert_trainability()
    allowed=set(adapter.parameter_report()['trainable_names'])
    changed=[name for name,value in adapter.model.state_dict().items() if not torch.equal(value,initial[name])]
    if not changed or not set(changed)<=allowed:raise AssertionError('Joint loss update changed frozen state')
    with torch.no_grad():after=adapter(batch)
    if not any(not torch.equal(a,b) for a,b in zip(before.trajectories,after.trajectories)):
        raise AssertionError('Joint objective update did not change candidate paths')
    teacher=TrainableOriginalSimpl(adapter.settings,device=args.device,trainable='frozen').eval()
    with torch.no_grad():teacher_output=teacher(batch)
    preserving=deepcopy(config);preserving['loss']['preservation'].update(enabled=True,coefficient=.05)
    adapter.zero_grad(set_to_none=True)
    preserved=JointLoss(preserving).compute(adapter(batch),batch,teacher_output)
    if not preserved.stats['teacher_used'] or preserved.stats['components']['preservation']['loss']<=0:
        raise AssertionError('Preservation diagnostic did not measure the changed paths')
    preserved.components['preservation'].backward();preserve_gradients=gradient_report(adapter)
    if not preserve_gradients['lora'] or not preserve_gradients['regression_head'] or preserve_gradients['score_head']:
        raise AssertionError('Preservation gradient boundary differs')
    if any(p.grad is not None for p in teacher.parameters()):raise AssertionError('Teacher received gradients')
    if file_hash(adapter.settings['checkpoint'])!=adapter.settings['checkpoint_sha256']:
        raise AssertionError('Original checkpoint changed')
    sources=[Path(__file__),PROJECT_ROOT/'training/joint_losses.py',PROJECT_ROOT/'training/joint_config.py']
    report=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),device=args.device,
        dataset_id=dataset.manifest['dataset_id'],partition='train',scene_ids=[s['scene_id'] for s in scenes],
        parameter_report=adapter.parameter_report(),default_loss=result.stats,component_diagnostics=components,
        preservation_diagnostic=preserved.stats['components']['preservation'],
        preservation_gradient_norms=gradient_norms(adapter),teacher_gradients_absent=True,
        frozen_state_unchanged=True,updated_parameters=changed,source_checkpoint_unchanged=True,
        source_sha256={str(p.resolve()):file_hash(p) for p in sources},
        fine_tuning_run=False,adapted_checkpoint_saved=False,test_accuracy_evaluated=False,
        scope='Actual joint loss and temporary in-memory update on training scenes; no training-runner integration or held-out accuracy evaluation')
    write_json(path,report);print(f'Passed joint loss audit: {path}',flush=True)


if __name__=='__main__':main()
