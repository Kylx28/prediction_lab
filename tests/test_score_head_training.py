"""Ranking gradients, top-1 selection, checkpoint integrity and deterministic resume."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from benchmark.project_paths import PROJECT_ROOT
from training.checkpoints import load_checkpoint
from training.data.bag_reader import input_digest,load_config
from training.data.scene_dataset import SceneWriter,file_hash,write_json
from training.data.targets import digest
from training.evaluation import Metrics,selection_key
from training.losses import RankingLoss,RankingLossConfig
from training.models.original import TrainingOutput
from training.runner import check_reviewed_splits,load_training_config,run_training,shuffled,smoke_subset


def loss_case(weights=(1.,),valid_steps=60):
    n=len(weights)
    paths=torch.zeros(n,6,60,2,requires_grad=True)
    with torch.no_grad():paths[:,:,:,0]=torch.arange(6)[None,:,None]
    logits=torch.zeros(n,6,requires_grad=True)
    valid=torch.arange(60)[None].expand(n,-1)<valid_steps
    data=dict(TRAJS_POS_FUT=torch.zeros(n,60,2),PAD_FUT=valid,TRAIN_MASK=torch.ones(n,dtype=torch.bool),
              SAMPLE_WEIGHT=torch.tensor(weights),TRAJS_TID=[str(i) for i in range(n)])
    return TrainingOutput([logits.softmax(-1)],[paths],[None],[logits]),{'TRAJS':[data]}


class RankingLossTests(unittest.TestCase):
    def test_soft_teacher_and_weight_gradient_direction(self):
        output,batch=loss_case((4.,))
        loss,stats=RankingLoss()(output,batch)
        self.assertAlmostEqual(float(loss.detach()),4*math.log(6),places=5)
        loss.backward()
        self.assertLess(float(output.logits[0].grad[0,0]),0)
        self.assertGreater(float(output.logits[0].grad[0,-1]),0)
        self.assertIsNone(output.trajectories[0].grad)
        self.assertEqual(stats['eligible_actors'],1)

    def test_each_objective_has_finite_score_gradients(self):
        for name in ('soft_error_ce','hard_best_ce','expected_error','native_margin'):
            output,batch=loss_case()
            loss,stats=RankingLoss(dict(objective=name))(output,batch)
            self.assertTrue(torch.isfinite(loss));self.assertTrue(stats['has_supervision'])
            loss.backward();self.assertTrue(torch.isfinite(output.logits[0].grad).all())

    def test_native_margin_matches_uniform_pair_mean_and_gate(self):
        output,batch=loss_case()
        loss,stats=RankingLoss(dict(objective='native_margin'))(output,batch)
        self.assertAlmostEqual(float(loss.detach()),.2,places=6);self.assertEqual(stats['normalizer'],5)
        output.trajectories[0].data+=10
        loss,stats=RankingLoss(dict(objective='native_margin'))(output,batch)
        self.assertFalse(stats['has_supervision']);self.assertEqual(float(loss),0.)

    def test_missing_points_and_actor_masks_are_respected(self):
        output,batch=loss_case((1.,),valid_steps=30)
        batch['TRAJS'][0]['TRAJS_POS_FUT'][:,30:]=float('nan')
        loss,stats=RankingLoss()(output,batch)
        self.assertFalse(stats['has_supervision']);self.assertEqual(float(loss),0.)
        loss,stats=RankingLoss(dict(require_complete_horizon=False))(output,batch)
        self.assertTrue(stats['has_supervision']);self.assertTrue(torch.isfinite(loss))
        batch['TRAJS'][0]['TRAIN_MASK'][:]=False
        _,stats=RankingLoss(dict(require_complete_horizon=False))(output,batch)
        self.assertFalse(stats['has_supervision'])

    def test_bad_loss_configuration_is_rejected(self):
        for kwargs in ({'temperature_m':0.},{'ade_weight':0.,'fde_weight':0.},{'horizon_s':8.},{'objective':'unknown'}):
            with self.assertRaises(ValueError):RankingLossConfig(**kwargs)


class EvaluationTests(unittest.TestCase):
    def test_metrics_use_highest_probability_and_oracle_separately(self):
        output,batch=loss_case()
        output.probabilities[0]=torch.tensor([[.01,.02,.03,.9,.02,.02]])
        batch['SUPERVISION_META']=[{'0':dict(class_id='car',motion='moving')}]
        batch['TRAINING_META']=[{'bag_id':'toy'}]
        metric=Metrics();metric.update(output,batch)
        report={'metrics':metric.report()}
        key=selection_key(report,dict(horizon_s=6.,metrics=['miss_rate','mean_fde_m','mean_ade_m']))
        self.assertEqual(key,(1.,3.,3.))
        row=next(r for r in report['metrics'] if r['scope']=='all' and r['class_id']=='all' and r['motion']=='all' and r['horizon_s']==6.)
        self.assertEqual(row['mean_min_fde_m'],0.);self.assertEqual(row['top1_misses_recovered'],1.)

    def test_partial_targets_do_not_get_reported_as_complete_horizons(self):
        output,batch=loss_case(valid_steps=30)
        batch['SUPERVISION_META']=[{'0':dict(class_id='car',motion='moving')}]
        batch['TRAINING_META']=[{'bag_id':'toy'}]
        metrics=Metrics(horizons=(1.,3.,5.,6.));metrics.update(output,batch)
        self.assertEqual({r['horizon_s'] for r in metrics.report()},{1.,3.})

    def test_bounded_shuffle_is_reproducible_and_preserves_examples(self):
        a=list(shuffled(range(20),4,9));b=list(shuffled(range(20),4,9))
        self.assertEqual(a,b);self.assertEqual(sorted(a),list(range(20)))
        self.assertNotEqual(a,list(shuffled(range(20),4,10)))


class ToyAdapter(nn.Module):
    """Small synthetic scorer used only to exercise orchestration, never real data."""
    def __init__(self,settings,device='cpu',trainable='score_head'):
        super().__init__();self.settings=settings;self.helper=None;self.device=torch.device(device)
        self.model=nn.Module();self.model.pred_net=nn.Module()
        self.model.pred_net.cls=nn.Linear(1,6,bias=False)
        with torch.no_grad():self.model.pred_net.cls.weight.copy_(torch.arange(6)[:,None]*.001)
        candidates=torch.zeros(6,60,2);candidates[:,:,0]=torch.arange(6)[:,None]
        self.model.register_buffer('candidate_paths',candidates)

    def forward(self,batch):
        logits=[self.model.pred_net.cls(torch.ones(len(t['TRAJS_TID']),1)) for t in batch['TRAJS']]
        paths=[self.model.candidate_paths[None].expand(len(t['TRAJS_TID']),-1,-1,-1) for t in batch['TRAJS']]
        return TrainingOutput([l.softmax(-1) for l in logits],paths,[None]*len(paths),logits)

    def parameter_report(self):return dict(mode='score_head',trainable=6,total=6)


class ToyCollator:
    def __init__(self,*args,**kwargs):pass
    def __call__(self,scenes):
        return dict(TRAJS=[dict(TRAJS_TID=['7'],TRAJS_POS_FUT=torch.tensor([s['targets']['actors'][0]['xy_m']]),
                    PAD_FUT=torch.ones(1,60,dtype=torch.bool),TRAIN_MASK=torch.ones(1,dtype=torch.bool),
                    SAMPLE_WEIGHT=torch.ones(1)) for s in scenes],
                    TRAINING_META=[dict(scene_id=s['scene_id'],bag_id=s['bag_id']) for s in scenes])


def toy_dataset(root,train_target=0.):
    writer=SceneWriter(root,2)
    for i,bag in enumerate(('toy_train','toy_train','toy_val')):
        inputs=dict(frame_id='odom',actors=[],map_geometry={'lane_segments':{}})
        scene=dict(scene_id=str(i),bag_id=bag,session_group=bag,split='train' if bag=='toy_train' else 'val',
                   input=inputs,input_sha256=input_digest(inputs),targets={'actors':[
                   dict(track_id='7',class_id='car',quality={'motion_bucket':'moving'},encounter_id=bag,
                        xy_m=[[train_target if bag=='toy_train' else 0.,0.]]*60,valid=[True]*60,train_mask=True)]})
        writer.add(scene)
    writer.flush();write_json(root/'sampling.json',{'weights':{}})
    manifest=dict(schema_version=1,dataset_id='synthetic-unit-fixture-only',training_ready=True,
        split_plan={'reviewed':True},counts={'split:train':2,'split:val':1},reader_config=load_config(),
        preparation_validation={'status':'passed'},shards=writer.shards,maps=writer.maps,
        sampling_sha256=file_hash(root/'sampling.json'),bag_assignments={
            'toy_train':dict(session_group='toy_train',split='train'),'toy_val':dict(session_group='toy_val',split='val')})
    manifest['manifest_sha256']=digest(manifest);write_json(root/'manifest.json',manifest)


class RunnerTests(unittest.TestCase):
    def config(self,root,out,epochs):
        config=load_training_config();config.update(dataset=str(root),output=str(out),device='cpu',epochs=epochs,
            batch_size=1,shuffle_buffer=2,learning_rate=.05,weight_decay=0.,early_stopping_patience=10)
        config['scheduler']['patience']=0
        return config

    def train(self,config,**kwargs):
        return run_training(config,adapter_factory=ToyAdapter,collator_factory=ToyCollator,progress=lambda text:None,**kwargs)

    def test_epoch_boundary_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);toy_dataset(root/'data')
            continuous=self.train(self.config(root/'data',root/'continuous',3))
            self.train(self.config(root/'data',root/'resume',1))
            resumed=self.train(self.config(root/'data',root/'resume',3),resume=root/'resume/last.pt')
            a=load_checkpoint(root/'continuous/last.pt');b=load_checkpoint(root/'resume/last.pt')
            self.assertEqual(continuous['global_step'],resumed['global_step'])
            self.assertEqual(a['best_key'],b['best_key']);self.assertEqual(a['scheduler'],b['scheduler'])
            for name in a['state_dict']:self.assertTrue(torch.equal(a['state_dict'][name],b['state_dict'][name]))
            self.assertEqual(a['optimizer']['param_groups'],b['optimizer']['param_groups'])
            for idx,state in a['optimizer']['state'].items():
                for name,value in state.items():
                    self.assertTrue(torch.equal(value,b['optimizer']['state'][idx][name]))
            self.assertEqual(resumed['best_epoch'],continuous['best_epoch'])
            self.assertGreater(resumed['best_epoch'],0)

    def test_baseline_remains_best_and_early_stopping_uses_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);toy_dataset(root/'data',train_target=5.)
            config=self.config(root/'data',root/'run',5);config['early_stopping_patience']=1
            result=self.train(config)
            self.assertEqual(result['epochs_completed'],1);self.assertEqual(result['best_epoch'],0)
            best=load_checkpoint(root/'run/best.pt')
            torch.testing.assert_close(best['state_dict']['pred_net.cls.weight'],torch.arange(6)[:,None]*.001)

    def test_resume_rejects_changed_protocol_and_checkpoint_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);toy_dataset(root/'data');config=self.config(root/'data',root/'run',1)
            self.train(config);changed=deepcopy(config);changed['loss']['temperature_m']=2.
            with self.assertRaises(ValueError):self.train(changed,resume=root/'run/last.pt')
            checkpoint=root/'run/last.pt'
            with checkpoint.open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):load_checkpoint(checkpoint)

    def test_smoke_never_optimizes_heldout_scenes_or_creates_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);toy_dataset(root/'data');config=self.config(root/'data',root/'smoke',1)
            config['smoke']['epochs']=1
            self.assertTrue(all(s['split']=='train' for s in smoke_subset(root/'data',6)))
            result=self.train(config,smoke=True)
            self.assertFalse(result['held_out_metrics_available']);self.assertIsNone(result['best_checkpoint'])
            self.assertFalse((root/'smoke/best.pt').exists())
            self.assertTrue(load_checkpoint(root/'smoke/smoke_last.pt')['smoke'])

    def test_current_manual_corpus_stays_blocked_for_normal_training(self):
        manifest=dict(training_ready=False,split_plan={'reviewed':False})
        with self.assertRaisesRegex(ValueError,'reviewed train/validation'):check_reviewed_splits(manifest)

    def test_progress_reports_phases_without_changing_training_or_resume(self):
        from contextlib import redirect_stderr
        from io import StringIO
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);toy_dataset(root/'data')
            quiet=self.train(self.config(root/'data',root/'quiet',2))
            captured=StringIO()
            with redirect_stderr(captured):
                self.train(self.config(root/'data',root/'visible',1),show_progress=True)
            text=captured.getvalue()
            for phase in ('Baseline validation','Train 1/1','Validate 1/1','2/2','1/1','loss='):
                self.assertIn(phase,text)
            # The presentation switch is deliberately absent from resume identity.
            resumed=self.train(self.config(root/'data',root/'visible',2),resume=root/'visible/last.pt',show_progress=False)
            self.assertEqual(quiet['global_step'],resumed['global_step'])
            a=load_checkpoint(root/'quiet/last.pt');b=load_checkpoint(root/'visible/last.pt')
            for name in a['state_dict']:self.assertTrue(torch.equal(a['state_dict'][name],b['state_dict'][name]))


if __name__=='__main__':unittest.main()
