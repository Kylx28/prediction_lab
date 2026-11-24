"""Scoring-head-only optimization with held-out selection and explicit smoke mode."""
from collections import defaultdict
from copy import deepcopy
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import random

import torch
from tqdm import tqdm

from benchmark.project_paths import PROJECT_ROOT,model_settings,project_path
from .checkpoints import cpu_state,frozen_hash,load_checkpoint,restore_rng,rng_state,save_checkpoint,seed_all
from .data.scene_dataset import file_hash,read_manifest,write_json
from .data.targets import digest
from .data.torch_dataset import SceneDataset
from .evaluation import batches,collate_training,evaluate,selection_key
from .losses import RankingLoss,RankingLossConfig
from .models.original import OriginalSceneCollator,TrainableOriginalSimpl


def load_training_config(path=None):
    config=json.loads(Path(path or PROJECT_ROOT/'config/training/score_head.json').read_text())
    validate_config(config);return config


def validate_config(config):
    if config.get('schema_version')!=1:raise ValueError('Unsupported training config')
    if config['device'] not in {'cpu','cuda'}:raise ValueError('Choose cpu or cuda')
    for key in ('epochs','batch_size','shuffle_buffer','early_stopping_patience'):
        if type(config[key]) is not int or config[key]<1:raise ValueError(f'Invalid {key}')
    if type(config['seed']) is not int or not 0<=config['seed']<2**32:raise ValueError('Invalid seed')
    for key in ('learning_rate','gradient_clip_norm'):
        if not math.isfinite(config[key]) or config[key]<=0:raise ValueError(f'Invalid {key}')
    if not math.isfinite(config['weight_decay']) or config['weight_decay']<0:raise ValueError('Invalid weight decay')
    if not 0<config['scheduler']['factor']<1 or type(config['scheduler']['patience']) is not int or config['scheduler']['patience']<0:
        raise ValueError('Invalid plateau scheduler')
    RankingLossConfig(**config['loss'])
    from .evaluation import Metrics
    Metrics(config['evaluation']['horizons_s'],config['evaluation']['miss_threshold_m'])
    if config['selection']['horizon_s'] not in config['evaluation']['horizons_s']:raise ValueError('Selection horizon is not evaluated')
    if not config['selection']['metrics'] or any(k not in {'miss_rate','mean_fde_m','mean_ade_m'} for k in config['selection']['metrics']):
        raise ValueError('Checkpoint selection must use top-1 metrics')
    if config['selection'].get('motion','all') not in {'all','moving','stationary','unknown'}:raise ValueError('Invalid selection motion subset')
    if type(config['smoke']['scenes']) is not int or config['smoke']['scenes']<1 or type(config['smoke']['epochs']) is not int or config['smoke']['epochs']<1:
        raise ValueError('Invalid smoke limits')


def check_reviewed_splits(manifest):
    if not manifest['training_ready'] or not manifest['split_plan']['reviewed']:
        raise ValueError('Normal training requires reviewed train/validation splits. Current scenes remain unassigned; use --smoke only for implementation checks.')
    groups=defaultdict(set)
    for assigned in manifest['bag_assignments'].values():groups[assigned['session_group']].add(assigned['split'])
    if any(len(s)>1 for s in groups.values()):raise ValueError('A session crosses partitions')
    if not manifest['counts'].get('split:train',0) or not manifest['counts'].get('split:val',0) or manifest['counts'].get('split:unassigned',0):
        raise ValueError('Training and validation must be nonempty with no unassigned scenes')


def shuffled(scenes,buffer_size,seed):
    rng=random.Random(seed);buffer=[]
    for scene in scenes:
        if len(buffer)<buffer_size:buffer.append(scene);continue
        at=rng.randrange(len(buffer));yield buffer[at];buffer[at]=scene
    rng.shuffle(buffer);yield from buffer


def smoke_subset(root,limit):
    manifest=read_manifest(root)
    bag_ids=[bag for bag,value in manifest['bag_assignments'].items() if value['split'] in {'train','unassigned'}]
    if not bag_ids:raise ValueError('No training/unassigned bags for smoke mode; held-out partitions are never optimized')
    per_bag=max(1,math.ceil(limit/len(bag_ids)));selected=defaultdict(list)
    for scene in SceneDataset(root,None,allow_unreviewed_for_smoke=True):
        if scene['bag_id'] not in bag_ids:continue
        if len(selected[scene['bag_id']])<per_bag:selected[scene['bag_id']].append(scene)
        if all(len(selected[bag])>=per_bag for bag in bag_ids):break
    # Round-robin includes multiple bags even for a small smoke budget.
    result=[]
    for i in range(per_bag):
        for bag in bag_ids:
            if i<len(selected[bag]):result.append(selected[bag][i])
    if not result:raise ValueError('No smoke scenes')
    return result[:limit]


def train_epoch(adapter,scenes,collator,optimizer,loss_fn,config,*,show_progress=False,total_batches=None,description='Training'):
    adapter.train();numerator=0.;normalizer=0;steps=0;eligible=0;skipped=0
    with tqdm(batches(scenes,config['batch_size']),total=total_batches,desc=description,
              unit='batch',dynamic_ncols=True,mininterval=.5,disable=not show_progress) as bar:
        for rows in bar:
            batch=collate_training(rows,collator);optimizer.zero_grad(set_to_none=True)
            loss,stats=loss_fn(adapter(batch),batch)
            numerator+=stats['weighted_loss_sum'];normalizer+=stats['normalizer'];eligible+=stats['eligible_actors']
            if show_progress:bar.set_postfix(loss=f'{numerator/normalizer:.4f}' if normalizer else 'n/a',refresh=False)
            if not stats['has_supervision']:skipped+=1;continue
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in adapter.parameters() if p.grad is not None):raise ValueError('Nonfinite training gradient')
            torch.nn.utils.clip_grad_norm_([p for p in adapter.parameters() if p.requires_grad],config['gradient_clip_norm'])
            optimizer.step();steps+=1
    if not eligible:raise ValueError('No eligible ranking targets at the training horizon')
    return dict(ranking_loss=numerator/normalizer if normalizer else 0.,loss_normalizer=normalizer,
                eligible_actors=eligible,optimizer_steps=steps,skipped_batches=skipped)


def run_training(config,*,smoke=False,resume=None,adapter_factory=TrainableOriginalSimpl,
                 collator_factory=OriginalSceneCollator,progress=print,show_progress=False):
    validate_config(config)
    root=project_path(config['dataset']);dataset=read_manifest(root)
    if not smoke:check_reviewed_splits(dataset)
    output=project_path(config['output'])
    if output.exists() and any(output.iterdir()) and resume is None:raise ValueError('Use a new output directory or explicitly --resume')
    source_files=[Path(__file__),PROJECT_ROOT/'training/losses.py',PROJECT_ROOT/'training/evaluation.py',
                  PROJECT_ROOT/'training/checkpoints.py',PROJECT_ROOT/'training/models/original.py',
                  PROJECT_ROOT/'training/data/torch_dataset.py',PROJECT_ROOT/'training/data/scene_dataset.py']
    code={str(p.resolve()):file_hash(p) for p in source_files}
    protocol={k:v for k,v in config.items() if k not in {'output','epochs'}}
    protocol=deepcopy(protocol);protocol['smoke'].pop('epochs')
    model_config=model_settings(json.loads(project_path(config['model_config']).read_text()))
    identity=dict(protocol=protocol,smoke=smoke,dataset_manifest_sha256=file_hash(root/'manifest.json'),
                  model_config=model_config,code_sha256=code)
    signature=digest(identity)
    restored=load_checkpoint(resume) if resume else None
    if restored and (restored.get('artifact_kind')!='resume' or restored['signature']!=signature):
        raise ValueError('Resume requires a last checkpoint with identical dataset, loss, seed, device and source code')
    if output.exists() and (output/'run.json').exists():
        previous=json.loads((output/'run.json').read_text())
        if previous['signature']!=signature:raise ValueError('Output belongs to a different run')
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'run.json',dict(status='running',signature=signature,identity=identity,config=config,
        started_utc=datetime.now(timezone.utc).isoformat(),smoke=smoke,
        independent_validation=not smoke and dataset.get('independent_validation',True),
        validation_scope=dataset.get('validation_scope','independent_sessions'),dataset_training_ready=dataset['training_ready']))
    try:
        seed_all(config['seed'])
        adapter=adapter_factory(model_config,device=config['device'],trainable='score_head')
        collator=collator_factory(adapter.helper,reader_config=dataset['reader_config'],upstream=adapter.settings['upstream'])
        optimizer=torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad],
                                   lr=config['learning_rate'],weight_decay=config['weight_decay'])
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=config['scheduler']['factor'],
                                                           patience=config['scheduler']['patience'])
        loss_fn=RankingLoss(config['loss']);frozen=frozen_hash(adapter.model)
        subset=smoke_subset(root,config['smoke']['scenes']) if smoke else None
        train_batches=math.ceil((len(subset) if smoke else dataset['counts']['split:train'])/config['batch_size'])
        validation_batches=math.ceil((len(subset) if smoke else dataset['counts']['split:val'])/config['batch_size'])
        def training_scenes():return iter(subset) if smoke else iter(SceneDataset(root,'train'))
        def evaluation_scenes():return iter(subset) if smoke else iter(SceneDataset(root,'val'))
        def measure(description):return evaluate(adapter,evaluation_scenes(),collator,loss_fn,batch_size=config['batch_size'],
            horizons=config['evaluation']['horizons_s'],miss_threshold_m=config['evaluation']['miss_threshold_m'],
            show_progress=show_progress,total_batches=validation_batches,description=description)
        last_path=output/('smoke_last.pt' if smoke else 'last.pt')
        history=[];best_key=None;best_state=None;best_epoch=0;best_evaluation=None;bad_epochs=0;global_step=0;epoch=0
        baseline=None
        if restored:
            adapter.model.load_state_dict(restored['state_dict'],strict=True)
            optimizer.load_state_dict(restored['optimizer']);scheduler.load_state_dict(restored['scheduler'])
            epoch=restored['epoch'];global_step=restored['global_step'];history=restored['history']
            best_key=tuple(restored['best_key']) if restored['best_key'] is not None else None
            best_state=restored['best_state_dict'];best_epoch=restored['best_epoch']
            best_evaluation=restored['best_evaluation'];bad_epochs=restored['bad_epochs'];baseline=restored['baseline']
            if frozen_hash(adapter.model)!=frozen:raise ValueError('Checkpoint changed frozen backbone/regression state')
            restore_rng(restored['rng'])
        else:
            baseline=measure('Smoke initial evaluation' if smoke else 'Baseline validation')
            if not smoke:
                best_key=selection_key(baseline,config['selection']);best_state=cpu_state(adapter.model);best_evaluation=baseline
            write_json(output/('smoke_initial_in_sample.json' if smoke else 'baseline_validation.json'),baseline)

        def save_last():
            payload=dict(schema_version=1,artifact_kind='resume',signature=signature,smoke=smoke,
                epoch=epoch,state_dict=cpu_state(adapter.model),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(),
                global_step=global_step,history=history,best_key=best_key,best_state_dict=best_state,best_epoch=best_epoch,
                best_evaluation=best_evaluation,bad_epochs=bad_epochs,baseline=baseline,
                base_checkpoint_sha256=adapter.settings['checkpoint_sha256'],upstream_commit=adapter.settings['upstream_commit'],
                dataset_id=dataset['dataset_id'],frozen_state_sha256=frozen,config=config)
            save_checkpoint(last_path,payload)
            if not smoke:
                save_checkpoint(output/'best.pt',dict(schema_version=1,artifact_kind='best_model',signature=signature,
                    smoke=False,epoch=best_epoch,state_dict=best_state,evaluation=best_evaluation,
                    base_checkpoint_sha256=adapter.settings['checkpoint_sha256'],upstream_commit=adapter.settings['upstream_commit'],
                    dataset_id=dataset['dataset_id'],frozen_state_sha256=frozen))
            write_json(output/'history.json',history)

        save_last()
        epochs=config['smoke']['epochs'] if smoke else config['epochs']
        if epochs<epoch:raise ValueError('Requested epoch limit precedes the resumed checkpoint')
        for current in range(epoch+1,epochs+1):
            if not smoke and bad_epochs>=config['early_stopping_patience']:break
            training=train_epoch(adapter,shuffled(training_scenes(),config['shuffle_buffer'],config['seed']+current),
                                 collator,optimizer,loss_fn,config,show_progress=show_progress,
                                 total_batches=train_batches,description=f'Train {current}/{epochs}')
            global_step+=training['optimizer_steps'];evaluation=measure(f'Validate {current}/{epochs}');epoch=current
            if frozen_hash(adapter.model)!=frozen:raise AssertionError('Scoring-only training changed frozen weights or buffers')
            improved=False
            if not smoke:
                key=selection_key(evaluation,config['selection']);improved=key<best_key
                scheduler.step(key[0])
                if improved:best_key=key;best_state=cpu_state(adapter.model);best_epoch=epoch;best_evaluation=evaluation;bad_epochs=0
                else:bad_epochs+=1
            record=dict(epoch=epoch,global_step=global_step,training=training,learning_rate=optimizer.param_groups[0]['lr'],
                        **({'smoke_in_sample_debug':evaluation} if smoke else {'validation':evaluation,'new_best':improved}))
            history.append(record);save_last()
            progress(f"Epoch {epoch}: ranking_loss={training['ranking_loss']:.6f}; steps={training['optimizer_steps']}; "
                     +('smoke in-sample debug only' if smoke else f'validation selection={key}; best_epoch={best_epoch}'))
        result=dict(status='passed' if smoke else 'complete',smoke=smoke,epochs_completed=epoch,global_step=global_step,
            baseline=baseline,history=history,best_epoch=None if smoke else best_epoch,best_key=best_key,
            best_validation=None if smoke else best_evaluation,held_out_metrics_available=not smoke,
            independent_validation=not smoke and dataset.get('independent_validation',True),
            validation_scope=dataset.get('validation_scope','independent_sessions'),
            last_checkpoint=str(last_path),best_checkpoint=None if smoke else str(output/'best.pt'),
            parameter_report=adapter.parameter_report(),frozen_state_unchanged=True,
            base_checkpoint_unchanged=file_hash(adapter.settings['checkpoint'])==adapter.settings['checkpoint_sha256'],
            note='Smoke checkpoints are development artifacts, not validated adapted models' if smoke else 'Best checkpoint competes with the frozen baseline; test partition never used for selection')
        write_json(output/'summary.json',result)
        write_json(output/'run.json',dict(status=result['status'],signature=signature,identity=identity,config=config,smoke=smoke,
                                          independent_validation=not smoke and dataset.get('independent_validation',True),
                                          validation_scope=dataset.get('validation_scope','independent_sessions')))
        return result
    except BaseException:
        write_json(output/'run.json',dict(status='failed',signature=signature,identity=identity,config=config,smoke=smoke))
        raise
