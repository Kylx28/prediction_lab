"""Validated experiment definition for planned joint adaptation; no training implementation."""
from copy import deepcopy
import json
import math
from pathlib import Path

from benchmark.project_paths import PROJECT_ROOT

FUSION_TARGETS=tuple(f'fusion_net.fuse_scene.fusion.{i}.multihead_attn' for i in range(4))
DEFAULT_CONFIG=PROJECT_ROOT/'config/training/joint_adaptation.json'


def _keys(value,expected,where):
    if not isinstance(value,dict) or set(value)!=set(expected):
        raise ValueError(f'{where}: expected fields {sorted(expected)}')


def _number(value,where,*,positive=True):
    if type(value) not in (int,float) or not math.isfinite(value) or (value<=0 if positive else value<0):
        raise ValueError(f'{where}: expected a finite {"positive" if positive else "nonnegative"} number')


def _horizon(value,where):
    _number(value,where)
    if value>6 or abs(value*10-round(value*10))>1e-8:
        raise ValueError(f'{where}: horizon must be on the native 0.1 s grid within six seconds')


def validate_joint_config(config):
    _keys(config,('schema_version','experiment_type','dataset','model_config','output','device','seed','epochs',
        'batch_size','shuffle_buffer','gradient_clip_norm','early_stopping_patience','scheduler','adaptation',
        'optimizer','loss','evaluation','selection','smoke'),'joint experiment')
    if config['schema_version']!=2 or config['experiment_type']!='joint_adaptation':
        raise ValueError('Joint adaptation requires schema_version 2 and experiment_type joint_adaptation')
    for key in ('dataset','model_config','output'):
        if not isinstance(config[key],str) or not config[key].strip():raise ValueError(f'Invalid {key} path')
    adaptation=config['adaptation']
    _keys(adaptation,('mode','initialization','freeze_unlisted_parameters','frozen_modules_eval',
                     'score_head','regression_head','lora'),'adaptation')
    if adaptation['mode'] not in {'lora_score','lora_joint'} or adaptation['initialization']!='original_pretrained':
        raise ValueError('Joint adapter requires lora_score or lora_joint from original_pretrained')
    if adaptation['freeze_unlisted_parameters'] is not True or adaptation['frozen_modules_eval'] is not True:
        raise ValueError('Unlisted parameters must stay frozen and frozen modules must stay in eval mode')
    if adaptation['score_head']!='pred_net.cls' or adaptation['regression_head'] not in {'pred_net.reg.6','pred_net.reg'}:
        raise ValueError('Joint experiment requires pred_net.cls and either pred_net.reg.6 or the entire pred_net.reg MLP')
    lora=adaptation['lora']
    _keys(lora,('rank','alpha','dropout','initialization','freeze_base','projections','target_modules'),'LoRA')
    if type(lora['rank']) is not int or not 1<=lora['rank']<=128:raise ValueError('LoRA rank must be an integer from 1 to 128')
    _number(lora['alpha'],'LoRA alpha');_number(lora['dropout'],'LoRA dropout',positive=False)
    if lora['dropout']!=0:raise ValueError('Packed-weight LoRA currently requires dropout zero')
    if lora['initialization']!='zero_update' or lora['freeze_base'] is not True:
        raise ValueError('LoRA must start at zero update with frozen base weights')
    if lora['projections']!=['q','v']:raise ValueError('Initial LoRA targets must be query/value projections')
    targets=lora['target_modules']
    if not isinstance(targets,list) or not targets or any(t not in FUSION_TARGETS for t in targets) or len(set(targets))!=len(targets):
        raise ValueError('LoRA target modules must be distinct supported scene-fusion attention modules')
    optimizer=config['optimizer']
    _keys(optimizer,('name','weight_decay','learning_rates'),'optimizer')
    if optimizer['name']!='adamw':raise ValueError('Joint experiment requires AdamW')
    _number(optimizer['weight_decay'],'weight decay',positive=False)
    _keys(optimizer['learning_rates'],('lora','score_head','regression_head'),'optimizer learning rates')
    for name,value in optimizer['learning_rates'].items():_number(value,f'{name} learning rate')
    loss=config['loss'];_keys(loss,('scoring','regression','preservation',*(['top1'] if 'top1' in loss else [])),'joint loss')
    scoring=loss['scoring'];regression=loss['regression'];preservation=loss['preservation']
    _keys(scoring,('objective','coefficient','horizon_s','ade_weight','fde_weight','require_complete_horizon'),'scoring loss')
    if scoring['objective']!='hard_best_ce':raise ValueError('Initial joint scoring objective must be hard_best_ce')
    _number(scoring['coefficient'],'scoring coefficient')
    _horizon(scoring['horizon_s'],'scoring horizon')
    for key in ('ade_weight','fde_weight'):_number(scoring[key],f'scoring {key}',positive=False)
    _keys(regression,('objective','coefficient','horizon_s','beta_m','winner_source','detach_winner',
                      'require_complete_horizon'),'regression loss')
    if regression['objective']!='winner_smooth_l1' or regression['winner_source']!='scoring_cost' or regression['detach_winner'] is not True:
        raise ValueError('Regression must use a detached scoring-cost winner and winner_smooth_l1')
    for key in ('coefficient','beta_m'):_number(regression[key],f'regression {key}')
    _horizon(regression['horizon_s'],'regression horizon')
    if regression['require_complete_horizon'] is not True or scoring['require_complete_horizon'] is not True:
        raise ValueError('Initial joint experiment requires complete supervised futures')
    if regression['horizon_s']<scoring['horizon_s']:raise ValueError('Regression must cover the scoring horizon')
    _keys(preservation,('enabled','objective','coefficient','horizon_s','beta_m','teacher','mode_matching','detach_teacher'),'preservation loss')
    if type(preservation['enabled']) is not bool:raise ValueError('Preservation enabled must be boolean')
    _number(preservation['coefficient'],'preservation coefficient',positive=False)
    _number(preservation['beta_m'],'preservation beta');_horizon(preservation['horizon_s'],'preservation horizon')
    if preservation['objective']!='smooth_l1' or preservation['teacher']!='original_pretrained' or preservation['mode_matching']!='native_index' or preservation['detach_teacher'] is not True:
        raise ValueError('Preservation requires a detached original teacher with native-index Smooth L1 matching')
    if preservation['enabled']!=(preservation['coefficient']>0):
        raise ValueError('Preservation enabled/coefficient disagree; disable with coefficient zero')
    if preservation['enabled'] and preservation['horizon_s']<regression['horizon_s']:
        raise ValueError('Preservation must cover the regression horizon')
    if config['selection']['horizon_s']!=scoring['horizon_s']:
        raise ValueError('Scoring and checkpoint-selection horizons must match')
    if 'top1' in loss:
        top1=loss['top1']
        _keys(top1,('enabled','objective','coefficient','horizon_s','ade_weight','fde_weight',
                    'detach_selection','require_complete_horizon'),'top1 loss')
        if type(top1['enabled']) is not bool:raise ValueError('Top1 enabled must be boolean')
        if top1['objective']!='ade_fde' or top1['detach_selection'] is not True or top1['require_complete_horizon'] is not True:
            raise ValueError('Top1 requires ADE/FDE with detached argmax and complete targets')
        _number(top1['coefficient'],'top1 coefficient',positive=False)
        if top1['enabled']!=(top1['coefficient']>0):raise ValueError('Top1 enabled/coefficient disagree')
        for key in ('ade_weight','fde_weight'):_number(top1[key],f'top1 {key}',positive=False)
        if top1['ade_weight']+top1['fde_weight']<=0:raise ValueError('Top1 ADE/FDE weights must have positive sum')
        _horizon(top1['horizon_s'],'top1 horizon')
        if top1['enabled'] and top1['horizon_s']!=config['selection']['horizon_s']:
            raise ValueError('Top1 and checkpoint-selection horizons must match')
    # Reuse existing validation for unchanged batching, metrics and stopping rules.
    # Schema 2 remains rejected by the scorer-only training entry point.
    from .runner import validate_config
    base={key:deepcopy(value) for key,value in config.items() if key not in {'experiment_type','adaptation','optimizer','loss'}}
    base.update(schema_version=1,learning_rate=optimizer['learning_rates']['score_head'],
        weight_decay=optimizer['weight_decay'],loss={k:v for k,v in scoring.items() if k!='coefficient'})
    # Null explicitly disables early stopping in the joint runner. The legacy
    # scorer-only validator still requires a positive patience value.
    if base['early_stopping_patience'] is None:base['early_stopping_patience']=1
    validate_config(base)


def load_joint_config(path=None):
    config=json.loads(Path(path or DEFAULT_CONFIG).read_text())
    validate_joint_config(config)
    return config
