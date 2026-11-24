"""Masked, actor-weighted objectives for ranking fixed trajectory candidates."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RankingLossConfig:
    objective: str = 'soft_error_ce'
    horizon_s: float = 5.
    ade_weight: float = .5
    fde_weight: float = .5
    temperature_m: float = 1.
    require_complete_horizon: bool = True
    margin: float = .2
    classification_threshold_m: float = 2.
    ignore_difference_m: float = .2

    def __post_init__(self):
        if self.objective not in {'soft_error_ce','hard_best_ce','expected_error','native_margin'}:
            raise ValueError('Unknown ranking objective')
        values=(self.horizon_s,self.ade_weight,self.fde_weight,self.temperature_m,self.margin,
                self.classification_threshold_m,self.ignore_difference_m)
        if not all(math.isfinite(v) for v in values):raise ValueError('Loss settings must be finite')
        if not 0<self.horizon_s<=6 or abs(self.horizon_s*10-round(self.horizon_s*10))>1e-8:
            raise ValueError('Loss horizon must be on the 0.1 s grid within six seconds')
        if min(self.ade_weight,self.fde_weight)<0 or self.ade_weight+self.fde_weight<=0:
            raise ValueError('ADE/FDE weights must be nonnegative with a positive sum')
        if min(self.temperature_m,self.margin,self.classification_threshold_m)<=0 or self.ignore_difference_m<0:
            raise ValueError('Invalid temperature or ranking margin settings')
        if type(self.require_complete_horizon) is not bool:raise ValueError('Completeness flag must be boolean')


def mode_errors(paths,target,valid,steps):
    """Per-mode ADE and endpoint error. Missing endpoints are never extrapolated."""
    if paths.ndim!=4 or paths.shape[1:]!=(6,60,2) or target.shape!=(len(paths),60,2) or valid.shape!=(len(paths),60):
        raise ValueError('Invalid six-mode trajectory/target dimensions')
    valid=valid[:,:steps].bool()
    clean=torch.where(valid[...,None],target[:,:steps],torch.zeros_like(target[:,:steps]))
    if not torch.isfinite(clean).all() or not torch.isfinite(paths[:,:,:steps]).all():
        raise ValueError('Valid targets and predictions must be finite')
    distance=torch.linalg.vector_norm(paths[:,:,:steps]-clean[:,None],dim=-1)
    counts=valid.sum(-1)
    ade=torch.where(valid[:,None],distance,torch.zeros_like(distance)).sum(-1)/counts.clamp_min(1)[:,None]
    last=torch.where(valid,torch.arange(steps,device=valid.device)[None],-1).max(-1).values
    fde=distance.gather(2,last.clamp_min(0)[:,None,None].expand(-1,6,1)).squeeze(-1)
    return ade,fde,counts,last


class RankingLoss:
    def __init__(self,config=None):
        self.config=config if isinstance(config,RankingLossConfig) else RankingLossConfig(**(config or {}))

    def __call__(self,output,batch):
        if not output.logits or not len(output.logits)==len(output.trajectories)==len(batch['TRAJS']):
            raise ValueError('Output and target scene counts differ')
        cfg=self.config;steps=round(cfg.horizon_s*10)
        numerator=output.logits[0].sum()*0.;normalizer=0;weight_sum=0.;eligible_count=0
        for logits,paths,data in zip(output.logits,output.trajectories,batch['TRAJS']):
            device=logits.device
            valid=data['PAD_FUT'].to(device).bool()
            target=data['TRAJS_POS_FUT'].to(device)
            # Candidate quality is a detached teacher, including in future LoRA
            # experiments: this objective trains scores, not regression directly.
            with torch.no_grad():ade,fde,counts,last=mode_errors(paths.detach(),target,valid,steps)
            keep=data['TRAIN_MASK'].to(device).bool() & (counts>0)
            if cfg.require_complete_horizon:keep &= counts==steps
            weights=data['SAMPLE_WEIGHT'].to(device)[keep]
            if not torch.isfinite(weights).all() or torch.any(weights<=0):raise ValueError('Invalid supervised weights')
            score=logits[keep];a,f=ade[keep],fde[keep]
            n=len(score)
            if not n:continue
            eligible_count+=n;weight_sum+=float(weights.sum().detach())
            if not torch.isfinite(score).all():raise ValueError('Nonfinite scorer logits')
            cost=(cfg.ade_weight*a+cfg.fde_weight*f)/(cfg.ade_weight+cfg.fde_weight)
            if cfg.objective=='soft_error_ce':
                teacher=F.softmax(-cost/cfg.temperature_m,dim=-1).detach()
                per_actor=-(teacher*F.log_softmax(score,dim=-1)).sum(-1)
            elif cfg.objective=='hard_best_ce':
                per_actor=F.cross_entropy(score,cost.argmin(-1),reduction='none')
            elif cfg.objective=='expected_error':
                per_actor=(F.softmax(score,dim=-1)*cost).sum(-1)
            else:
                # Match upstream pair selection and probability-margin behavior;
                # unit actor weights reproduce its unscaled classification term.
                probabilities=F.softmax(score,dim=-1)
                best_error,best=f.min(-1)
                margin=probabilities.gather(1,best[:,None])-probabilities
                pairs=(best_error[:,None]<cfg.classification_threshold_m) & (f-best_error[:,None]>cfg.ignore_difference_m)
                pairs &= margin<cfg.margin
                numerator=numerator+((cfg.margin-margin)*pairs*weights[:,None]).sum()
                normalizer+=int(pairs.sum())
                continue
            numerator=numerator+(per_actor*weights).sum();normalizer+=n
        # Prepared training weights have global mean one. Normalize by actor
        # count, NOT minibatch weight sum, so rare-actor weights still matter
        # when a minibatch contains only one supervised actor.
        loss=numerator/max(normalizer,1)
        return loss,dict(eligible_actors=eligible_count,normalizer=normalizer,weight_sum=weight_sum,
                         weighted_loss_sum=float(numerator.detach()),has_supervision=normalizer>0)
