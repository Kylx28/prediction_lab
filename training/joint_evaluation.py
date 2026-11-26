"""Joint component accounting and validation on the existing forecast metric protocol."""
from copy import deepcopy

import torch
from tqdm import tqdm

from .evaluation import Metrics,batches,collate_training


class ComponentTotals:
    def __init__(self,loss_config):
        self.config=deepcopy(loss_config)
        self.sums={name:0. for name in loss_config};self.counts={name:0 for name in loss_config}
        self.weights={name:0. for name in loss_config};self.winners=[0]*6
        self.supervised_batches=0

    def update(self,stats):
        for name,component in stats['components'].items():
            self.sums[name]+=component['weighted_loss_sum']
            self.counts[name]+=component['normalizer'];self.weights[name]+=component['weight_sum']
        self.winners=[a+b for a,b in zip(self.winners,stats['winner_counts'])]
        self.supervised_batches+=int(stats['has_supervision'])

    def report(self):
        components={name:dict(loss=self.sums[name]/self.counts[name] if self.counts[name] else None,
            weighted_loss_sum=self.sums[name],normalizer=self.counts[name],weight_sum=self.weights[name],
            coefficient=value['coefficient'],contribution=value['coefficient']*self.sums[name]/self.counts[name]
                if self.counts[name] else 0.) for name,value in self.config.items()}
        return dict(loss=sum(c['contribution'] for c in components.values()),loss_components=components,
            ranking_loss=components['scoring']['loss'],winner_counts=self.winners,
            supervised_batches=self.supervised_batches)


def teacher_predictions(teacher,batch):
    if teacher is None:return None
    teacher.eval()
    with torch.no_grad():return teacher(batch)


def evaluate_joint(adapter,scenes,collator,loss_fn,*,teacher=None,batch_size,horizons,miss_threshold_m,
                   show_progress=False,total_batches=None,description='Validation'):
    adapter.eval();metrics=Metrics(horizons,miss_threshold_m);totals=ComponentTotals(loss_fn.config)
    scene_count=0
    with torch.no_grad(),tqdm(batches(scenes,batch_size),total=total_batches,desc=description,unit='batch',
                              dynamic_ncols=True,mininterval=.5,disable=not show_progress) as bar:
        for rows in bar:
            batch=collate_training(rows,collator);output=adapter(batch)
            _,stats=loss_fn(output,batch,teacher_predictions(teacher,batch))
            totals.update(stats);metrics.update(output,batch);scene_count+=len(rows)
            if show_progress:bar.set_postfix(loss=f'{totals.report()["loss"]:.4f}',refresh=False)
    if not scene_count:raise ValueError('Evaluation partition contains no scenes')
    return dict(scenes=scene_count,**totals.report(),metrics=metrics.report(),
        protocol='Unweighted supervised-actor-window top-1 metrics; complete horizons; future tracker reference; 0.1s grid; independent oracle minima. Joint losses use separate component denominators.')
