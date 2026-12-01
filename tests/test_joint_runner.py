"""Joint-loop integration on synthetic data; no real held-out scenes are optimized."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import torch
from torch import nn

from training.checkpoints import save_checkpoint
from training.data.bag_reader import input_digest,load_config
from training.data.scene_dataset import SceneWriter,file_hash,write_json
from training.data.targets import digest
from training.evaluation import collate_training
from training.joint_checkpoints import load_joint_checkpoint,restore_joint_adapter
from training.joint_config import load_joint_config
from training.joint_evaluation import ComponentTotals
from training.joint_losses import JointLoss
from training.joint_runner import build_optimizer,joint_smoke_subset,run_joint_training,train_joint_epoch
from training.models.original import TrainingOutput
from tests.test_joint_losses import fixture


class ToyJoint(nn.Module):
    """Small three-role fixture; actual attention adapters are tested separately."""
    def __init__(self,settings,*,experiment=None,device='cpu',trainable='lora_joint'):
        super().__init__();self.settings=settings;self.helper=None;self.device=torch.device(device)
        self.model=nn.Module();self.model.fixed=nn.Parameter(torch.tensor(.123),requires_grad=False)
        self.model.register_buffer('running',torch.tensor(7.))
        self.model.lora=nn.Parameter(torch.zeros(6))
        self.model.pred_net=nn.Module();self.model.pred_net.cls=nn.Linear(1,6,bias=False)
        self.model.pred_net.reg=nn.Linear(1,6,bias=False)
        with torch.no_grad():
            self.model.pred_net.cls.weight.copy_(torch.arange(6)[:,None]*.001)
            self.model.pred_net.reg.weight.fill_(.1)
        self.trainable_mode=trainable;self.seen=[]
        if trainable!='lora_joint':self.model.pred_net.reg.requires_grad_(False)

    def parameter_roles(self):
        return dict(lora=['lora'],score_head=['pred_net.cls.weight'],
                    regression_head=['pred_net.reg.weight'] if self.trainable_mode=='lora_joint' else [])

    def assert_trainability(self):
        actual={n for n,p in self.model.named_parameters() if p.requires_grad}
        if actual!={n for names in self.parameter_roles().values() for n in names}:raise AssertionError('Unexpected trainability')

    def parameter_report(self):
        parameters=dict(self.model.named_parameters());roles=self.parameter_roles()
        return dict(mode=self.trainable_mode,total=sum(p.numel() for p in parameters.values()),
            trainable=sum(p.numel() for p in parameters.values() if p.requires_grad),
            trainable_names=[n for n,p in parameters.items() if p.requires_grad],
            groups={role:dict(names=names,parameters=sum(parameters[n].numel() for n in names)) for role,names in roles.items()})

    def forward(self,batch):
        self.seen.append((self.training,[item['split'] for item in batch['TRAINING_META']]))
        logits=self.model.pred_net.cls.weight[:,0]+self.model.lora
        x=torch.arange(6,dtype=logits.dtype)+self.model.pred_net.reg.weight[:,0]+.1*self.model.lora
        paths=torch.stack((x,torch.zeros_like(x)),-1)[None,:,None,:].expand(1,6,60,2)
        return TrainingOutput([logits[None].softmax(-1) for _ in batch['TRAJS']],
            [paths for _ in batch['TRAJS']],[None for _ in batch['TRAJS']],
            [logits[None] for _ in batch['TRAJS']])


class ToyTeacher(nn.Module):
    def __init__(self,settings,**kwargs):
        super().__init__();self.settings=settings;self.model=nn.Linear(1,1,bias=False)
        with torch.no_grad():self.model.weight.fill_(1.)
        self.requires_grad_(False)

    def forward(self,batch):
        path=torch.stack((torch.arange(6,dtype=torch.float32)+.1,torch.zeros(6)),-1)[None,:,None,:].expand(1,6,60,2)
        return TrainingOutput([], [path for _ in batch['TRAJS']],[],[])


class ToyCollator:
    def __init__(self,*args,**kwargs):pass
    def __call__(self,scenes):
        return dict(TRAJS=[dict(TRAJS_TID=['7'],TRAJS_POS_FUT=torch.tensor([s['targets']['actors'][0]['xy_m']]),
            PAD_FUT=torch.tensor([s['targets']['actors'][0]['valid']]),
            TRAIN_MASK=torch.tensor([s['targets']['actors'][0]['train_mask']]),SAMPLE_WEIGHT=torch.ones(1)) for s in scenes],
            TRAINING_META=[dict(scene_id=s['scene_id'],bag_id=s['bag_id'],split=s['split']) for s in scenes])


def scene(index,split,target=0.):
    inputs=dict(frame_id='odom',actors=[],map_geometry={'lane_segments':{}})
    return dict(scene_id=str(index),bag_id='toy_'+split,session_group='toy_'+split,split=split,
        input=inputs,input_sha256=input_digest(inputs),targets={'actors':[dict(track_id='7',class_id='car',
            quality={'motion_bucket':'moving'},encounter_id=split,xy_m=[[float(target),0.]]*60,
            valid=[True]*60,train_mask=True)]})


def dataset(root,train_target=0.):
    writer=SceneWriter(root,2)
    for index,split in enumerate(('train','train','val','test')):
        writer.add(scene(index,split,train_target if split=='train' else (1000. if split=='test' else 0.)))
    writer.flush();write_json(root/'sampling.json',{'weights':{}})
    manifest=dict(schema_version=1,dataset_id='synthetic-joint-runner-fixture',training_ready=True,
        split_plan={'reviewed':True},counts={'split:train':2,'split:val':1,'split:test':1},reader_config=load_config(),
        preparation_validation={'status':'passed'},shards=writer.shards,maps=writer.maps,
        sampling_sha256=file_hash(root/'sampling.json'),validation_scope='same_drive_temporal_holdout',independent_validation=False,
        bag_assignments={'toy_'+s:dict(session_group='toy_'+s,split=s) for s in ('train','val','test')})
    manifest['manifest_sha256']=digest(manifest);write_json(root/'manifest.json',manifest)


class JointRunnerTests(unittest.TestCase):
    def config(self,root,output,epochs=3):
        config=load_joint_config();config.update(dataset=str(root),output=str(output),device='cpu',epochs=epochs,
            batch_size=1,shuffle_buffer=2,early_stopping_patience=10)
        config['optimizer']['learning_rates']={role:.05 for role in config['optimizer']['learning_rates']}
        config['optimizer']['weight_decay']=0.;config['scheduler']['patience']=0
        return config

    def train(self,config,**kwargs):
        return run_joint_training(config,adapter_factory=ToyJoint,collator_factory=ToyCollator,
            teacher_factory=kwargs.pop('teacher_factory',ToyTeacher),progress=lambda message:None,**kwargs)

    def test_exact_resume_restores_all_groups_scheduler_and_best_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data')
            full=self.train(self.config(root/'data',root/'full',3))
            self.train(self.config(root/'data',root/'resumed',1))
            resumed=self.train(self.config(root/'data',root/'resumed',3),resume=root/'resumed/last.pt')
            a=load_joint_checkpoint(root/'full/last.pt');b=load_joint_checkpoint(root/'resumed/last.pt')
            self.assertEqual(full['global_step'],resumed['global_step'])
            self.assertEqual(a['scheduler'],b['scheduler']);self.assertEqual(a['best_key'],b['best_key'])
            self.assertEqual(a['best_epoch'],b['best_epoch'])
            for name in a['state_dict']:self.assertTrue(torch.equal(a['state_dict'][name],b['state_dict'][name]))
            self.assertEqual(a['optimizer']['param_groups'],b['optimizer']['param_groups'])
            for index,values in a['optimizer']['state'].items():
                for key,value in values.items():self.assertTrue(torch.equal(value,b['optimizer']['state'][index][key]))
            loaded=restore_joint_adapter(load_joint_checkpoint(root/'resumed/best.pt'),adapter_factory=ToyJoint)
            self.assertFalse(loaded.training)

    def test_top1_loss_training_checkpoint_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data')
            def configured(output,epochs):
                cfg=self.config(root/'data',output,epochs)
                cfg['loss']['top1']=dict(enabled=True,objective='ade_fde',coefficient=1.,horizon_s=6.,
                    ade_weight=.5,fde_weight=.5,detach_selection=True,require_complete_horizon=True)
                cfg['selection']['metrics']=['mean_ade_m','mean_fde_m','miss_rate']
                return cfg
            full=self.train(configured(root/'full',2))
            self.train(configured(root/'resumed',1))
            resumed=self.train(configured(root/'resumed',2),resume=root/'resumed/last.pt')
            a=load_joint_checkpoint(root/'full/last.pt');b=load_joint_checkpoint(root/'resumed/last.pt')
            for name in a['state_dict']:self.assertTrue(torch.equal(a['state_dict'][name],b['state_dict'][name]))
            self.assertEqual(a['best_key'],b['best_key'])
            self.assertIn('top1',resumed['best_validation']['loss_components'])
            self.assertIn('top1',full['history'][0]['training']['loss_components'])
    def test_resume_after_verified_package_relocation_matches_uninterrupted_training(self):
        from training.checkpoints import save_checkpoint
        from training.data.targets import digest
        from training.source_relocation import BEFORE_RUNNER_SHA,NEW,OLD
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data')
            self.train(self.config(root/'data',root/'full',2))
            self.train(self.config(root/'data',root/'resumed',1))
            record=json.loads((root/'resumed/run.json').read_text())
            legacy=deepcopy(record['identity'])
            code={k.replace(NEW,OLD):v for k,v in legacy['code_sha256'].items() if not k.endswith('/training/source_relocation.py')}
            key=next(k for k in code if k.endswith('/training/joint_runner.py'))
            code[key]=BEFORE_RUNNER_SHA;legacy['code_sha256']=code
            record.update(identity=legacy,signature=digest(legacy))
            (root/'resumed/run.json').write_text(json.dumps(record))
            checkpoint=load_joint_checkpoint(root/'resumed/last.pt')
            checkpoint['signature']=record['signature']
            save_checkpoint(root/'resumed/last.pt',checkpoint)
            self.train(self.config(root/'data',root/'resumed',2),resume=root/'resumed/last.pt')
            full=load_joint_checkpoint(root/'full/last.pt');resumed=load_joint_checkpoint(root/'resumed/last.pt')
            self.assertEqual(full['signature'],resumed['signature'])
            for name in full['state_dict']:self.assertTrue(torch.equal(full['state_dict'][name],resumed['state_dict'][name]))
            self.assertIn('relocation',json.loads((root/'resumed/run.json').read_text()))
    def test_optimizer_groups_cover_exact_roles_and_learning_rates(self):
        config=load_joint_config();adapter=ToyJoint({})
        optimizer=build_optimizer(adapter,config)
        self.assertEqual({g['name']:g['lr'] for g in optimizer.param_groups},config['optimizer']['learning_rates'])
        actual={id(p) for g in optimizer.param_groups for p in g['params']}
        self.assertEqual(actual,{id(p) for p in adapter.parameters() if p.requires_grad})

    def test_frozen_baseline_wins_and_patience_stops_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data',train_target=10.)
            config=self.config(root/'data',root/'run',5);config['early_stopping_patience']=1
            result=self.train(config)
            self.assertEqual(result['best_epoch'],0);self.assertEqual(result['epochs_completed'],1)
            self.assertTrue(result['early_stopped'])
            best=load_joint_checkpoint(root/'run/best.pt')
            self.assertEqual(best['epoch'],0)
            self.assertTrue(torch.equal(best['state_dict']['pred_net.reg.weight'],torch.full((6,1),.1)))

    def test_disabled_stopping_runs_to_limit_and_preserves_best_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data',train_target=10.)
            config=self.config(root/'data',root/'run',3);config['early_stopping_patience']=None
            result=self.train(config)
            self.assertEqual(result['epochs_completed'],3)
            self.assertFalse(result['early_stopped'])
            self.assertEqual(result['best_epoch'],0)
            best=load_joint_checkpoint(root/'run/best.pt')
            self.assertEqual(best['epoch'],0)
            self.assertEqual(load_joint_checkpoint(root/'run/last.pt')['epoch'],3)
            config['epochs']=5
            resumed=self.train(config,resume=root/'run/last.pt')
            self.assertEqual(resumed['epochs_completed'],5)
            self.assertFalse(resumed['early_stopped'])
            restored=load_joint_checkpoint(root/'run/best.pt')
            self.assertEqual(restored['epoch'],best['epoch'])
            for name,value in best['state_dict'].items():
                self.assertTrue(torch.equal(value,restored['state_dict'][name]))

    def test_training_and_validation_never_use_test_and_teacher_is_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data');created=[]
            def factory(*args,**kwargs):
                adapter=ToyJoint(*args,**kwargs);created.append(adapter);return adapter
            unused=Mock(side_effect=AssertionError('Disabled teacher constructed'))
            result=run_joint_training(self.config(root/'data',root/'run',1),adapter_factory=factory,
                collator_factory=ToyCollator,teacher_factory=unused,progress=lambda message:None)
            unused.assert_not_called();self.assertFalse(result['preservation_teacher_used'])
            for training,splits in created[0].seen:
                self.assertTrue(all(s==('train' if training else 'val') for s in splits))
            self.assertEqual(result['best_validation']['scenes'],1)
            self.assertFalse(result['independent_validation'])

    def test_enabled_teacher_stays_frozen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data');teachers=[]
            def factory(*args,**kwargs):
                teacher=ToyTeacher(*args,**kwargs);teachers.append(teacher);return teacher
            config=self.config(root/'data',root/'run',1)
            config['loss']['preservation'].update(enabled=True,coefficient=.05)
            result=self.train(config,teacher_factory=factory)
            self.assertTrue(result['preservation_teacher_used']);self.assertEqual(len(teachers),1)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in teachers[0].parameters()))

    def test_smoke_does_not_touch_val_or_test_or_save_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data');config=self.config(root/'data',root/'run')
            config['smoke'].update(scenes=2,epochs=1)
            self.assertTrue(all(s['split']=='train' for s in joint_smoke_subset(root/'data',2)))
            result=self.train(config,smoke=True)
            self.assertFalse(result['held_out_metrics_available']);self.assertIsNone(result['best_checkpoint'])
            self.assertFalse((root/'run/best.pt').exists())
            self.assertTrue(load_joint_checkpoint(root/'run/smoke_last.pt')['smoke'])

    def test_resume_rejects_changed_protocol_and_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data');config=self.config(root/'data',root/'run',1)
            self.train(config);changed=deepcopy(config);changed['loss']['regression']['coefficient']=.5
            with self.assertRaisesRegex(ValueError,'identical'):self.train(changed,resume=root/'run/last.pt')
            with self.assertRaisesRegex(ValueError,'joint last'):self.train(config,resume=root/'run/best.pt')

    def test_checkpoint_frozen_tampering_policy_changes_and_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data');config=self.config(root/'data',root/'run',1)
            self.train(config);original=load_joint_checkpoint(root/'run/last.pt')
            for kind in ('weight','buffer','policy','nan'):
                value=deepcopy(original)
                if kind=='weight':value['state_dict']['fixed']+=1
                if kind=='buffer':value['state_dict']['running']+=1
                if kind=='policy':value['parameter_manifest']['trainable_names'].append('fixed')
                if kind=='nan':value['state_dict']['lora'][0]=float('nan')
                path=root/(kind+'.pt');save_checkpoint(path,value)
                changed=self.config(root/'data',root/kind,2)
                with self.subTest(kind=kind),self.assertRaises(ValueError):self.train(changed,resume=path)
            path=root/'run/last.pt'
            with path.open('ab') as stream:stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'hash'):load_joint_checkpoint(path)

    def test_unsupervised_batch_does_not_apply_weight_decay(self):
        config=load_joint_config();config['batch_size']=1;config['device']='cpu'
        masked=scene(0,'train');masked['targets']['actors'][0]['train_mask']=False
        eligible=scene(1,'train')
        a=ToyJoint({});b=ToyJoint({})
        first=train_joint_epoch(a,[masked,eligible],ToyCollator(),build_optimizer(a,config),JointLoss(config),config)
        second=train_joint_epoch(b,[eligible],ToyCollator(),build_optimizer(b,config),JointLoss(config),config)
        self.assertEqual(first['skipped_batches'],1);self.assertEqual(first['optimizer_steps'],1)
        for name,value in a.model.state_dict().items():self.assertTrue(torch.equal(value,b.model.state_dict()[name]))

    def test_component_totals_use_independent_actor_denominators(self):
        config=load_joint_config()
        config['loss']['scoring']['horizon_s']=5.
        config['selection']['horizon_s']=5.
        config['evaluation']['horizons_s']=[5.,6.]
        totals=ComponentTotals(config['loss']);loss_fn=JointLoss(config)
        for weights,steps in [((1.,),50),((3.,1.,2.),60)]:
            output,batch=fixture(weights,valid_steps=steps)
            _,stats=loss_fn(output,batch);totals.update(stats)
        report=totals.report()
        self.assertAlmostEqual(report['ranking_loss'],7*math.log(6)/4,places=5)
        self.assertAlmostEqual(report['loss_components']['regression']['loss'],3.,places=5)
        self.assertEqual(report['loss_components']['scoring']['normalizer'],4)
        self.assertEqual(report['loss_components']['regression']['normalizer'],3)

    def test_existing_outputs_and_unreviewed_data_are_protected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset(root/'data');output=root/'run';output.mkdir()
            sentinel=output/'keep.txt';sentinel.write_text('existing run')
            with self.assertRaisesRegex(ValueError,'new output'):self.train(self.config(root/'data',output,1))
            self.assertEqual(sentinel.read_text(),'existing run')
            manifest=json.loads((root/'data/manifest.json').read_text())
            manifest['training_ready']=False;manifest['split_plan']['reviewed']=False
            manifest['manifest_sha256']=digest({k:v for k,v in manifest.items() if k!='manifest_sha256'})
            write_json(root/'data/manifest.json',manifest)
            with self.assertRaisesRegex(ValueError,'reviewed'):self.train(self.config(root/'data',root/'blocked',1))
            self.assertFalse((root/'blocked').exists())


if __name__=='__main__':unittest.main()
