#!/usr/bin/env python3
"""Check joint-adapter parity and gradients on training scenes, without a training run."""
import argparse
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

from benchmark.project_paths import PROJECT_ROOT,project_path
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.joint_config import load_joint_config
from training.losses import RankingLoss
from training.models.joint import JointOriginalSimpl
from training.models.original import OriginalSceneCollator,TrainableOriginalSimpl


def compare_outputs(actual,expected):
    maximum=dict(probability=0.,local_path_m=0.)
    for key,left,right,tolerance in (
        ('probability',actual.probabilities,expected.probabilities,1e-6),
        ('local_path_m',actual.trajectories,expected.trajectories,5e-5)):
        if len(left)!=len(right):raise AssertionError('Output scene counts differ')
        for a,b in zip(left,right):
            if a.shape!=b.shape:raise AssertionError('Output dimensions differ')
            difference=float((a-b).abs().max())
            if not torch.isfinite(a).all() or difference>tolerance:
                raise AssertionError(f'{key} difference {difference} exceeds {tolerance}')
            maximum[key]=max(maximum[key],difference)
    return maximum


def gradient_report(adapter):
    roles=adapter.parameter_roles();parameters=dict(adapter.model.named_parameters())
    allowed={name for names in roles.values() for name in names}
    for name,p in parameters.items():
        if p.grad is not None and (name not in allowed or not torch.isfinite(p.grad).all()):
            raise AssertionError(f'Unexpected or nonfinite gradient: {name}')
    return {role:[name for name in names if parameters[name].grad is not None
                  and bool(parameters[name].grad.abs().max()>0)] for role,names in roles.items()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--scenes',type=int,default=3,help='One scene per distinct training bag')
    parser.add_argument('--output',default='reports/joint_adapter/validation.json')
    args=parser.parse_args();config=load_joint_config(args.config)
    if args.scenes<1:parser.error('--scenes must be positive')
    output_path=project_path(args.output)
    if output_path.exists():parser.error('Use a new report path')
    dataset=SceneDataset(project_path(config['dataset']),'train')
    selected=[];bags=set()
    for scene in dataset:
        if scene['bag_id'] in bags:continue
        selected.append(scene);bags.add(scene['bag_id'])
        if len(selected)==args.scenes:break
    if len(selected)!=args.scenes:raise ValueError('Not enough distinct training bags')
    settings=json.loads(project_path(config['model_config']).read_text())
    adapter=JointOriginalSimpl(settings,experiment=config,device=args.device,trainable='lora_joint')
    reference=TrainableOriginalSimpl(settings,device=args.device,trainable='frozen').eval()
    collator=OriginalSceneCollator(adapter.helper,reader_config=dataset.manifest['reader_config'],upstream=adapter.settings['upstream'])
    parity=[]
    with torch.no_grad():
        for scene in selected:
            batch=collator([scene]);actual=adapter(batch);expected=reference(batch)
            differences=compare_outputs(actual,expected)
            parity.append(dict(scene_id=scene['scene_id'],bag_id=scene['bag_id'],
                actors=len(batch['TRAJS'][0]['TRAJS_TID']),**differences))
            print(f'Zero-LoRA parity: {scene["bag_id"]}; {differences}',flush=True)
        batch=collator(selected);compare_outputs(adapter(batch),reference(batch))
    initial={name:value.detach().clone() for name,value in adapter.model.state_dict().items()}
    scoring=RankingLoss({k:v for k,v in config['loss']['scoring'].items() if k!='coefficient'})
    adapter.train();adapter.zero_grad(set_to_none=True)
    classification,stats=scoring(adapter(batch),batch)
    if not stats['has_supervision']:raise AssertionError('No diagnostic ranking targets')
    classification.backward();score_gradients=gradient_report(adapter)
    if not score_gradients['lora'] or not score_gradients['score_head'] or score_gradients['regression_head']:
        raise AssertionError('Scoring gradient boundary is incorrect')
    adapter.zero_grad(set_to_none=True)
    regression=adapter.native_smoke_loss(adapter(batch),batch)['reg_loss']
    if not torch.isfinite(regression):raise AssertionError('Nonfinite diagnostic regression loss')
    regression.backward();regression_gradients=gradient_report(adapter)
    if not regression_gradients['lora'] or not regression_gradients['regression_head'] or regression_gradients['score_head']:
        raise AssertionError('Regression gradient boundary is incorrect')
    adapter.zero_grad(set_to_none=True);out=adapter(batch)
    classification,_=scoring(out,batch)
    regression=adapter.native_smoke_loss(out,batch)['reg_loss']
    diagnostic=classification+regression
    if not torch.isfinite(diagnostic):raise AssertionError('Nonfinite diagnostic loss')
    diagnostic.backward();gradient_report(adapter)
    optimizer=torch.optim.SGD([p for p in adapter.parameters() if p.requires_grad],lr=.0001)
    optimizer.step();adapter.eval();adapter.assert_trainability()
    allowed=set(adapter.parameter_report()['trainable_names'])
    changed=[name for name,value in adapter.model.state_dict().items() if not torch.equal(value,initial[name])]
    if not changed or not set(changed)<=allowed:raise AssertionError('Update changed frozen state')
    with torch.no_grad():updated=adapter(batch)
    paths_changed=any(not torch.equal(a,b) for a,b in zip(out.trajectories,updated.trajectories))
    if not paths_changed:raise AssertionError('Diagnostic update did not exercise trajectory changes')
    buffer=io.BytesIO();torch.save(adapter.model.state_dict(),buffer);buffer.seek(0)
    restored=JointOriginalSimpl(settings,experiment=config,device=args.device)
    restored.model.load_state_dict(torch.load(buffer,map_location=args.device,weights_only=True),strict=True)
    restored.eval()
    with torch.no_grad():reload_difference=compare_outputs(restored(batch),updated)
    if any(reload_difference.values()):raise AssertionError('Reload did not reproduce exact outputs')
    if file_hash(adapter.settings['checkpoint'])!=adapter.settings['checkpoint_sha256']:
        raise AssertionError('Source checkpoint changed')
    sources=[Path(__file__),PROJECT_ROOT/'training/models/joint.py',PROJECT_ROOT/'training/models/lora.py',
             PROJECT_ROOT/'training/joint_config.py',PROJECT_ROOT/'training/models/original.py']
    report=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),device=args.device,
        dataset_id=dataset.manifest['dataset_id'],partition='train',scenes=parity,ragged_batch_scenes=len(selected),
        parameter_report=adapter.parameter_report(),scoring_nonzero_gradient_parameters=score_gradients,
        regression_nonzero_gradient_parameters=regression_gradients,
        diagnostic_ranking_loss=float(classification.detach()),diagnostic_native_regression_loss=float(regression.detach()),
        updated_parameters=changed,frozen_weights_and_buffers_unchanged=True,candidate_paths_changed=True,
        parametrized_reload='exact',source_checkpoint_unchanged=True,upstream_commit=adapter.settings['upstream_commit'],
        source_sha256={str(p.resolve()):file_hash(p) for p in sources},fine_tuning_run=False,adapted_checkpoint_saved=False,
        scope='Zero-LoRA parity and temporary gradient/update checks on training scenes; native regression is diagnostic, not the planned step-3 joint objective; no held-out accuracy evaluation')
    write_json(output_path,report);print(f'Passed joint adapter audit: {output_path}',flush=True)


if __name__=='__main__':main()
