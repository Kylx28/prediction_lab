"""Actor-weighted scoring, winner regression and optional trajectory preservation."""
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .joint_config import load_joint_config,validate_joint_config
from .losses import mode_errors


@dataclass
class JointLossResult:
    loss: torch.Tensor
    components: dict
    winners: list
    stats: dict


def _mask(value,shape,device,name):
    value=torch.as_tensor(value,device=device).detach()
    if value.shape!=shape or not bool(((value==0)|(value==1)).all()):
        raise ValueError(f'{name} must be a binary mask with shape {shape}')
    return value.bool()


def _finite(value,name):
    if not bool(torch.isfinite(value).all()):raise ValueError(f'Nonfinite {name}')


def _smooth_per_actor(prediction,target,valid,beta):
    """Sum xy errors, then mean valid waypoints for one chosen path per actor."""
    target=torch.where(valid[...,None],target,torch.zeros_like(target))
    errors=F.smooth_l1_loss(prediction,target,reduction='none',beta=beta).sum(-1)
    errors=torch.where(valid,errors,torch.zeros_like(errors))
    return errors.sum(-1)/valid.sum(-1).clamp_min(1)


class JointLoss:
    """Teacher output must come from the SAME batch in unsorted native mode order.

    No model is constructed here. Disabled preservation never accesses a teacher.
    Each component averages actor-weighted losses by its eligible actor count,
    not the sum of weights. Components can have different horizon coverage.
    """
    def __init__(self,experiment=None):
        config=deepcopy(experiment) if experiment is not None else load_joint_config()
        validate_joint_config(config)
        self.config=config['loss']
        self.steps={name:round(value['horizon_s']*10) for name,value in self.config.items()}

    def __call__(self,output,batch,teacher_output=None):
        result=self.compute(output,batch,teacher_output)
        return result.loss,result.stats

    def compute(self,output,batch,teacher_output=None):
        data_rows=batch['TRAJS']
        if not output.logits or not len(output.logits)==len(output.trajectories)==len(data_rows):
            raise ValueError('Joint outputs and target scene counts differ')
        if not output.logits[0].is_floating_point():raise ValueError('Scorer logits must be floating point')
        zero=output.logits[0].new_zeros(())
        sums={name:zero for name in self.config};counts={name:0 for name in self.config}
        weight_sums={name:0. for name in self.config}
        winners=[];winner_counts=[0]*6;teacher_used=False
        scoring,regression,preservation=(self.config[n] for n in ('scoring','regression','preservation'))
        score_steps,reg_steps,preserve_steps=(self.steps[n] for n in ('scoring','regression','preservation'))

        def accumulate(name,values,weights):
            sums[name]=sums[name]+(values*weights).sum()
            counts[name]+=len(values);weight_sums[name]+=float(weights.sum().detach())

        for scene_index,(logits,paths,data) in enumerate(zip(output.logits,output.trajectories,data_rows)):
            n=len(paths);device=paths.device
            if (paths.shape!=(n,6,60,2) or logits.shape!=(n,6) or logits.device!=device
                    or not paths.is_floating_point() or not logits.is_floating_point()):
                raise ValueError('Expected aligned floating N x 6 logits and N x 6 x 60 x 2 paths')
            valid=_mask(data['PAD_FUT'],(n,60),device,'PAD_FUT')
            train=_mask(data['TRAIN_MASK'],(n,),device,'TRAIN_MASK')
            ids=data['TRAJS_TID']
            if len(ids)!=n or len(set(ids))!=n:raise ValueError('Actor identity dimensions or uniqueness differ')
            if any(key=='AV' and bool(train[i]) for i,key in enumerate(ids)):
                raise ValueError('Ego must remain context-only')
            target=torch.as_tensor(data['TRAJS_POS_FUT'],device=device,dtype=paths.dtype).detach()
            weights=torch.as_tensor(data['SAMPLE_WEIGHT'],device=device,dtype=paths.dtype).detach()
            if target.shape!=(n,60,2) or weights.shape!=(n,):raise ValueError('Target or actor-weight shape differs')
            score_keep=train & valid[:,:score_steps].all(-1)
            reg_keep=score_keep & valid[:,:reg_steps].all(-1)
            preserve_keep=train & valid[:,:preserve_steps].all(-1) if preservation['enabled'] else torch.zeros_like(train)
            top1=self.config.get('top1')
            top_steps=self.steps.get('top1',60)
            top_keep=train & valid[:,:top_steps].all(-1) if top1 and top1['enabled'] else torch.zeros_like(train)
            active=score_keep|reg_keep|preserve_keep|top_keep
            _finite(weights[active],'supervised weights')
            if bool((weights[active]<=0).any()):raise ValueError('Supervised weights must be positive')
            winner=torch.full((n,),-1,device=device,dtype=torch.long)

            if bool(score_keep.any()):
                score_paths=paths[score_keep]
                score_target=target[score_keep]
                # No gradient through quality measurement or the discrete winner.
                with torch.no_grad():
                    ade,fde,_,_=mode_errors(score_paths.detach(),score_target,valid[score_keep],score_steps)
                    cost=(scoring['ade_weight']*ade+scoring['fde_weight']*fde)/(scoring['ade_weight']+scoring['fde_weight'])
                    _finite(cost,'mode-selection costs')
                    winner[score_keep]=cost.argmin(-1)
                _finite(logits[score_keep],'eligible scorer logits')
                per_actor=F.cross_entropy(logits[score_keep],winner[score_keep],reduction='none')
                accumulate('scoring',per_actor,weights[score_keep].to(logits.dtype))
                histogram=torch.bincount(winner[score_keep],minlength=6).tolist()
                winner_counts=[a+b for a,b in zip(winner_counts,histogram)]
            winners.append(winner)

            if bool(reg_keep.any()):
                prediction=paths[reg_keep,:,:reg_steps]
                _finite(prediction,'eligible regression paths')
                selected=prediction[torch.arange(len(prediction),device=device),winner[reg_keep]]
                target_reg=target[reg_keep,:reg_steps]
                _finite(target_reg,'valid regression targets')
                per_actor=_smooth_per_actor(selected,target_reg,valid[reg_keep,:reg_steps],regression['beta_m'])
                accumulate('regression',per_actor,weights[reg_keep])

            if bool(top_keep.any()):
                # Match evaluation's highest-probability choice. Argmax has no
                # gradient; CE still trains the scorer toward the best path.
                score=logits[top_keep];_finite(score,'top1 selection logits')
                chosen=score.detach().argmax(-1)
                prediction=paths[top_keep,:,:top_steps]
                selected=prediction[torch.arange(len(prediction),device=device),chosen]
                reference=target[top_keep,:top_steps]
                _finite(selected,'selected top1 paths');_finite(reference,'top1 targets')
                error=torch.linalg.vector_norm(selected-reference,dim=-1)
                per_actor=(top1['ade_weight']*error.mean(-1)+top1['fde_weight']*error[:,-1])/(top1['ade_weight']+top1['fde_weight'])
                accumulate('top1',per_actor,weights[top_keep])

            if bool(preserve_keep.any()):
                if teacher_output is None:raise ValueError('Enabled preservation requires frozen teacher output')
                if teacher_output is output:raise ValueError('Preservation teacher must be a separate frozen model')
                if len(teacher_output.trajectories)!=len(data_rows):raise ValueError('Teacher scene count differs')
                teacher=teacher_output.trajectories[scene_index].detach().to(device=device,dtype=paths.dtype)
                if teacher.shape!=paths.shape:raise ValueError('Teacher native mode/actor/path dimensions differ')
                prediction=paths[preserve_keep,:,:preserve_steps]
                reference=teacher[preserve_keep,:,:preserve_steps]
                _finite(prediction,'eligible preservation paths');_finite(reference,'eligible teacher paths')
                # Same native mode index, all six modes, no probability sorting.
                difference=F.smooth_l1_loss(prediction,reference,reduction='none',beta=preservation['beta_m']).sum(-1)
                per_actor=difference.mean((1,2))
                accumulate('preservation',per_actor,weights[preserve_keep]);teacher_used=True

        components={name:sums[name]/max(counts[name],1) for name in self.config}
        total=sum(self.config[name]['coefficient']*value for name,value in components.items())
        supervised=any(counts.values())
        if not supervised:
            # Empty slices produce a connected zero even if ignored context has
            # NaN placeholders. The runner must skip optimizer steps in this case.
            total=sum(x.reshape(-1)[:0].sum() for x in (*output.logits,*output.trajectories))
        _finite(total,'joint loss')
        stats=dict(loss=float(total.detach()),has_supervision=supervised,teacher_used=teacher_used,
            winner_counts=winner_counts,components={name:dict(loss=float(components[name].detach()),
                weighted_loss_sum=float(sums[name].detach()),normalizer=counts[name],
                weight_sum=weight_sums[name],coefficient=self.config[name]['coefficient'],
                contribution=float((self.config[name]['coefficient']*components[name]).detach()))
                for name in self.config})
        return JointLossResult(total,components,winners,stats)
