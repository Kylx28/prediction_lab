"""Unweighted top-1 metrics on complete target horizons, with oracle diagnostics."""
from collections import defaultdict
import math

import torch
from tqdm import tqdm

from .losses import mode_errors


def collate_training(scenes,collator):
    batch=collator(scenes)
    batch['SUPERVISION_META']=[{a['track_id']:dict(class_id=a['class_id'],
        motion=a['quality']['motion_bucket'],encounter_id=a['encounter_id']) for a in s['targets']['actors']} for s in scenes]
    return batch


def batches(scenes,batch_size):
    batch=[]
    for scene in scenes:
        batch.append(scene)
        if len(batch)==batch_size:yield batch;batch=[]
    if batch:yield batch


class Metrics:
    def __init__(self,horizons=(1.,3.,5.,6.),miss_threshold_m=2.):
        if not horizons or any(not math.isfinite(h) or not 0<h<=6 or abs(h*10-round(h*10))>1e-8 for h in horizons):
            raise ValueError('Evaluation horizons must lie on the 0.1s grid')
        if not math.isfinite(miss_threshold_m) or miss_threshold_m<=0:raise ValueError('Invalid miss threshold')
        self.horizons,self.threshold=horizons,miss_threshold_m
        self.groups=defaultdict(lambda:defaultdict(float))

    def update(self,output,batch):
        for i,(paths,probabilities,data) in enumerate(zip(output.trajectories,output.probabilities,batch['TRAJS'])):
            valid=data['PAD_FUT'].to(paths.device).bool();target=data['TRAJS_POS_FUT'].to(paths.device)
            train=data['TRAIN_MASK'].to(paths.device).bool()
            ids=data['TRAJS_TID'];meta=batch['SUPERVISION_META'][i];bag=batch['TRAINING_META'][i]['bag_id']
            for horizon in self.horizons:
                steps=round(horizon*10)
                ade,fde,counts,_=mode_errors(paths,target,valid,steps)
                keep=torch.where(train & (counts==steps))[0]
                for at in keep.tolist():
                    p=probabilities[at];top=int(p.argmax());best=int(fde[at].argmin())
                    item=meta[ids[at]];cls,motion=item['class_id'],item['motion']
                    a,f=float(ade[at,top]),float(fde[at,top]);ma,mf=float(ade[at].min()),float(fde[at].min())
                    for scope in ('all','bag:'+bag):
                        for klass,movement in {('all','all'),(cls,'all'),('all',motion),(cls,motion)}:
                            g=self.groups[scope,float(horizon),klass,movement]
                            g['forecasts']+=1;g['ade']+=a;g['fde']+=f;g['min_ade']+=ma;g['min_fde']+=mf
                            g['miss']+=f>self.threshold;g['best_miss']+=mf>self.threshold
                            g['recoveries']+=(f>self.threshold and mf<=self.threshold)
                            g['top_is_best']+=top==best;g['best_probability']+=float(p[best])
                            g['best_probability_below_1pct']+=float(p[best])<.01

    def report(self):
        result=[]
        for (scope,horizon,cls,motion),g in sorted(self.groups.items()):
            n=int(g['forecasts'])
            result.append(dict(scope=scope,horizon_s=horizon,class_id=cls,motion=motion,forecasts=n,
                mean_ade_m=g['ade']/n,mean_fde_m=g['fde']/n,miss_rate=g['miss']/n,
                mean_min_ade_m=g['min_ade']/n,mean_min_fde_m=g['min_fde']/n,best_mode_miss_rate=g['best_miss']/n,
                top1_misses_recovered=g['recoveries']/g['miss'] if g['miss'] else None,
                fraction_top1_is_best_fde=g['top_is_best']/n,mean_best_fde_probability=g['best_probability']/n,
                best_fde_probability_below_1pct_fraction=g['best_probability_below_1pct']/n))
        return result


def evaluate(adapter,scenes,collator,loss_fn,*,batch_size,horizons,miss_threshold_m,
             show_progress=False,total_batches=None,description='Evaluation'):
    adapter.eval();metrics=Metrics(horizons,miss_threshold_m)
    loss_sum=0.;normalizer=0;scene_count=0
    with torch.no_grad(), tqdm(batches(scenes,batch_size),total=total_batches,desc=description,
                              unit='batch',dynamic_ncols=True,mininterval=.5,disable=not show_progress) as bar:
        for rows in bar:
            batch=collate_training(rows,collator);output=adapter(batch)
            _,stats=loss_fn(output,batch)
            loss_sum+=stats['weighted_loss_sum'];normalizer+=stats['normalizer'];scene_count+=len(rows)
            metrics.update(output,batch)
            if show_progress:bar.set_postfix(loss=f'{loss_sum/normalizer:.4f}' if normalizer else 'n/a',refresh=False)
    if not scene_count:raise ValueError('Evaluation partition contains no scenes')
    return dict(scenes=scene_count,ranking_loss=loss_sum/normalizer if normalizer else None,
                loss_normalizer=normalizer,metrics=metrics.report(),
                protocol='Unweighted supervised-actor-window metrics on complete horizons; quality-filtered dataset cohort, not all bag forecasts; 0.1s targets; highest-probability mode; independent oracle minima')


def selection_key(report,selection):
    row=next((r for r in report['metrics'] if r['scope']=='all' and r['class_id']==selection.get('class_id','all')
              and r['motion']==selection.get('motion','all') and r['horizon_s']==selection['horizon_s']),None)
    if row is None:raise ValueError('No complete validation targets at checkpoint-selection horizon')
    key=tuple(row[name] for name in selection['metrics'])
    if not all(math.isfinite(x) for x in key):raise ValueError('Nonfinite checkpoint-selection metric')
    return key
