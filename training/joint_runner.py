"""LoRA joint training with reviewed partitions, epoch-boundary resume and validation selection."""
from copy import deepcopy
from datetime import datetime,timezone
import math
import json
from pathlib import Path

import torch
from tqdm import tqdm

from benchmark.project_paths import PROJECT_ROOT,model_settings,project_path
from .checkpoints import cpu_state,rng_state,restore_rng,save_checkpoint,seed_all
from .data.scene_dataset import file_hash,read_manifest,write_json
from .data.targets import digest
from .data.torch_dataset import SceneDataset
from .evaluation import batches,collate_training,selection_key
from .joint_checkpoints import MODEL_TYPE,load_joint_checkpoint,parameter_manifest,frozen_state_hash,verify_and_load_state
from .joint_config import validate_joint_config
from .joint_evaluation import ComponentTotals,evaluate_joint,teacher_predictions
from .joint_losses import JointLoss
from .models.joint import JointOriginalSimpl
from .models.original import OriginalSceneCollator,TrainableOriginalSimpl
from .runner import check_reviewed_splits,shuffled


def joint_smoke_subset(root,limit):
    manifest=read_manifest(root)
    eligible=[bag for bag,value in manifest['bag_assignments'].items() if value['split'] in {'train','unassigned'}]
    selected_bags=eligible[:min(limit,len(eligible))]
    if not selected_bags:raise ValueError('No training/unassigned bags for smoke mode')
    per_bag=math.ceil(limit/len(selected_bags));selected={bag:[] for bag in selected_bags}
    partition='train' if all(manifest['bag_assignments'][bag]['split']=='train' for bag in selected_bags) else None
    for scene in SceneDataset(root,partition,allow_unreviewed_for_smoke=True):
        bag=scene['bag_id']
        if bag in selected and len(selected[bag])<per_bag:selected[bag].append(scene)
        if all(len(rows)>=per_bag for rows in selected.values()):break
    result=[selected[bag][i] for i in range(per_bag) for bag in selected_bags if i<len(selected[bag])]
    if not result:raise ValueError('No usable smoke scenes')
    return result[:limit]


def build_optimizer(adapter,config):
    adapter.assert_trainability();parameters=dict(adapter.model.named_parameters());groups=[];seen=set()
    for role,names in adapter.parameter_roles().items():
        if not names:continue
        if seen.intersection(names):raise ValueError('Optimizer parameter roles overlap')
        seen.update(names)
        groups.append(dict(name=role,params=[parameters[name] for name in names],
                           lr=config['optimizer']['learning_rates'][role]))
    if seen!={name for name,p in parameters.items() if p.requires_grad}:
        raise ValueError('Optimizer does not cover exactly the trainable parameters')
    return torch.optim.AdamW(groups,weight_decay=config['optimizer']['weight_decay'])


def train_joint_epoch(adapter,scenes,collator,optimizer,loss_fn,config,*,teacher=None,
                      show_progress=False,total_batches=None,description='Training'):
    adapter.train();adapter.assert_trainability();totals=ComponentTotals(loss_fn.config)
    steps=skipped=scene_count=0;norm_sum=norm_max=0.
    with tqdm(batches(scenes,config['batch_size']),total=total_batches,desc=description,unit='batch',
              dynamic_ncols=True,mininterval=.5,disable=not show_progress) as bar:
        for rows in bar:
            batch=collate_training(rows,collator);optimizer.zero_grad(set_to_none=True)
            loss,stats=loss_fn(adapter(batch),batch,teacher_predictions(teacher,batch))
            totals.update(stats);scene_count+=len(rows)
            if show_progress:
                report=totals.report()
                bar.set_postfix(loss=f'{report["loss"]:.4f}',cls=f'{report["ranking_loss"] or 0:.4f}',
                    reg=f'{report["loss_components"]["regression"]["loss"] or 0:.4f}',
                    **({"top1":f'{report["loss_components"]["top1"]["loss"] or 0:.4f}'} if "top1" in report["loss_components"] else {}),refresh=False)
            if not stats['has_supervision']:skipped+=1;continue
            loss.backward()
            for name,p in adapter.model.named_parameters():
                if p.grad is not None and (not p.requires_grad or not bool(torch.isfinite(p.grad).all())):
                    raise ValueError(f'Unexpected or nonfinite gradient: {name}')
            norm=float(torch.nn.utils.clip_grad_norm_([p for p in adapter.parameters() if p.requires_grad],
                config['gradient_clip_norm'],error_if_nonfinite=True))
            norm_sum+=norm;norm_max=max(norm_max,norm);optimizer.step();steps+=1
    if not totals.supervised_batches:raise ValueError('No eligible joint targets at the training horizons')
    return dict(scenes=scene_count,**totals.report(),optimizer_steps=steps,skipped_batches=skipped,
                gradient_norm_mean=norm_sum/steps if steps else None,gradient_norm_max=norm_max)


def _identity(config,dataset,root,smoke,model_config):
    protocol=deepcopy(config)
    for name in ('output','epochs'):protocol.pop(name)
    protocol['smoke'].pop('epochs')
    files=['training/joint_runner.py','training/joint_checkpoints.py','training/joint_evaluation.py',
        'training/joint_losses.py','training/source_relocation.py','training/joint_config.py','training/models/joint.py','training/models/lora.py',
        'training/models/original.py','training/losses.py','training/evaluation.py','training/checkpoints.py',
        'training/runner.py','training/data/torch_dataset.py','training/data/scene_dataset.py',
        'training/data/targets.py','scripts/train_joint_simpl.py']
    paths=[PROJECT_ROOT/name for name in files]
    ros_root=project_path(dataset['reader_config']['ros_package'])/'simpl_original'
    paths += [ros_root/name for name in ('preprocessing.py','map_features.py','history.py','lanelet_map.py','geometry.py')]
    return dict(protocol=protocol,smoke=smoke,dataset_manifest_sha256=file_hash(root/'manifest.json'),
        model_config=model_config,model_config_file_sha256=file_hash(project_path(config['model_config'])),
        code_sha256={str(path.resolve()):file_hash(path) for path in paths})


def run_joint_training(config,*,smoke=False,resume=None,adapter_factory=JointOriginalSimpl,
                       collator_factory=OriginalSceneCollator,teacher_factory=TrainableOriginalSimpl,
                       progress=print,show_progress=False):
    validate_joint_config(config)
    root=project_path(config['dataset']);dataset=read_manifest(root)
    if not smoke:check_reviewed_splits(dataset)
    output=project_path(config['output'])
    if output.exists() and any(output.iterdir()) and resume is None:raise ValueError('Use a new output directory or explicitly --resume')
    model_config=model_settings(json.loads(project_path(config['model_config']).read_text()))
    identity=_identity(config,dataset,root,smoke,model_config);signature=digest(identity)
    restored=load_joint_checkpoint(resume) if resume else None
    previous=json.loads((output/'run.json').read_text()) if (output/'run.json').exists() else None
    relocation=None
    if restored and restored['signature']!=signature and previous:
        from .source_relocation import equivalent_relocated_identity
        candidates=[dict(identity=previous['identity'],signature=previous['signature'])]
        if previous.get('relocation'):candidates.append(previous['relocation']['source'])
        for candidate in candidates:
            if (candidate['signature']==restored['signature'] and digest(candidate['identity'])==candidate['signature']
                    and equivalent_relocated_identity(candidate['identity'],identity)):
                relocation=dict(source=candidate,destination_signature=signature,
                    note='Only ROS package source paths and the pinned relocation-validation code changed; training math/data/state unchanged')
                break
    if restored and (restored['artifact_kind']!='resume' or (restored['signature']!=signature and relocation is None)):
        raise ValueError('Resume requires joint last.pt with identical data, objective, adaptation, seed, device and code')
    if previous and previous['signature']!=signature and relocation is None:
        raise ValueError('Output belongs to a different joint run')
    epochs=config['smoke']['epochs'] if smoke else config['epochs']
    if restored and epochs<restored['epoch']:raise ValueError('Requested epoch limit precedes the resumed checkpoint')
    output.mkdir(parents=True,exist_ok=True)
    metadata=dict(signature=signature,identity=identity,config=config,smoke=smoke,
        independent_validation=not smoke and dataset.get('independent_validation',True),
        validation_scope=dataset.get('validation_scope','independent_sessions'),
        started_utc=datetime.now(timezone.utc).isoformat())
    if relocation is not None:metadata['relocation']=relocation
    write_json(output/'run.json',dict(status='running',**metadata))
    try:
        seed_all(config['seed'])
        if config['device']=='cuda' and torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
        adapter=adapter_factory(model_config,experiment=config,device=config['device'],trainable=config['adaptation']['mode'])
        policy=parameter_manifest(adapter);frozen=frozen_state_hash(adapter.model,policy['trainable_names'])
        teacher=None;teacher_hash=None
        if config['loss']['preservation']['enabled']:
            teacher=teacher_factory(model_config,device=config['device'],trainable='frozen').eval()
            if any(p.requires_grad for p in teacher.parameters()):raise ValueError('Preservation teacher must be frozen')
            if (teacher.settings['checkpoint_sha256']!=adapter.settings['checkpoint_sha256']
                    or teacher.settings['upstream_commit']!=adapter.settings['upstream_commit']):
                raise ValueError('Preservation teacher must use the same original pretrained source')
            teacher_hash=frozen_state_hash(teacher.model,[])
        collator=collator_factory(adapter.helper,reader_config=dataset['reader_config'],upstream=adapter.settings['upstream'])
        optimizer=build_optimizer(adapter,config)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',
            factor=config['scheduler']['factor'],patience=config['scheduler']['patience'])
        loss_fn=JointLoss(config)
        subset=joint_smoke_subset(root,config['smoke']['scenes']) if smoke else None
        train_count=len(subset) if smoke else dataset['counts']['split:train']
        val_count=len(subset) if smoke else dataset['counts']['split:val']
        def training_scenes():return iter(subset) if smoke else iter(SceneDataset(root,'train'))
        def validation_scenes():return iter(subset) if smoke else iter(SceneDataset(root,'val'))
        def measure(description):return evaluate_joint(adapter,validation_scenes(),collator,loss_fn,teacher=teacher,
            batch_size=config['batch_size'],horizons=config['evaluation']['horizons_s'],
            miss_threshold_m=config['evaluation']['miss_threshold_m'],show_progress=show_progress,
            total_batches=math.ceil(val_count/config['batch_size']),description=description)
        history=[];epoch=global_step=bad_epochs=0;best_key=None;best_state=None;best_epoch=0;best_evaluation=None
        if restored:
            if restored['frozen_state_sha256']!=frozen:raise ValueError('Frozen pretrained source differs')
            verify_and_load_state(adapter,restored['state_dict'],restored['parameter_manifest'],frozen)
            if restored['best_state_dict'] is not None:
                verify_and_load_state(adapter,restored['best_state_dict'],policy,frozen)
                verify_and_load_state(adapter,restored['state_dict'],policy,frozen)
            optimizer.load_state_dict(restored['optimizer']);scheduler.load_state_dict(restored['scheduler'])
            epoch=restored['epoch'];global_step=restored['global_step'];history=restored['history']
            bad_epochs=restored['bad_epochs'];best_key=tuple(restored['best_key']) if restored['best_key'] is not None else None
            best_state=restored['best_state_dict'];best_epoch=restored['best_epoch'];best_evaluation=restored['best_evaluation']
            baseline=restored['baseline'];restore_rng(restored['rng'])
        else:
            baseline=measure('Smoke initial evaluation' if smoke else 'Baseline validation')
            if not smoke:
                best_key=selection_key(baseline,config['selection']);best_state=cpu_state(adapter.model);best_evaluation=baseline
        write_json(output/('smoke_initial_in_sample.json' if smoke else 'baseline_validation.json'),baseline)
        last_path=output/('smoke_last.pt' if smoke else 'last.pt')

        def check_frozen():
            adapter.assert_trainability()
            if parameter_manifest(adapter)!=policy or frozen_state_hash(adapter.model,policy['trainable_names'])!=frozen:
                raise AssertionError('Joint training changed the trainability policy or frozen state')
            if teacher is not None and (any(p.grad is not None or p.requires_grad for p in teacher.parameters())
                    or frozen_state_hash(teacher.model,[])!=teacher_hash):
                raise AssertionError('Preservation teacher changed or received gradients')

        def save_last():
            common=dict(schema_version=2,model_type=MODEL_TYPE,signature=signature,smoke=smoke,
                config=config,model_settings=adapter.settings,parameter_manifest=policy,frozen_state_sha256=frozen,
                base_checkpoint_sha256=adapter.settings['checkpoint_sha256'],upstream_commit=adapter.settings['upstream_commit'],
                dataset_id=dataset['dataset_id'],validation_scope=metadata['validation_scope'])
            save_checkpoint(last_path,dict(**common,artifact_kind='resume',epoch=epoch,state_dict=cpu_state(adapter.model),
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(),global_step=global_step,
                history=history,bad_epochs=bad_epochs,best_key=best_key,best_state_dict=best_state,best_epoch=best_epoch,
                best_evaluation=best_evaluation,baseline=baseline))
            if not smoke:
                save_checkpoint(output/'best.pt',dict(**common,artifact_kind='best_model',epoch=best_epoch,
                    state_dict=best_state,evaluation=best_evaluation))
            write_json(output/'history.json',history)

        check_frozen();save_last()
        for current in range(epoch+1,epochs+1):
            if not smoke and config['early_stopping_patience'] is not None and bad_epochs>=config['early_stopping_patience']:break
            training=train_joint_epoch(adapter,shuffled(training_scenes(),config['shuffle_buffer'],config['seed']+current),
                collator,optimizer,loss_fn,config,teacher=teacher,show_progress=show_progress,
                total_batches=math.ceil(train_count/config['batch_size']),description=f'Train {current}/{epochs}')
            global_step+=training['optimizer_steps'];validation=measure(f'Validate {current}/{epochs}');epoch=current
            check_frozen();improved=False
            if not smoke:
                key=selection_key(validation,config['selection']);improved=key<best_key;scheduler.step(key[0])
                if improved:
                    best_key=key;best_state=cpu_state(adapter.model);best_epoch=epoch;best_evaluation=validation;bad_epochs=0
                else:bad_epochs+=1
            rates={group['name']:group['lr'] for group in optimizer.param_groups}
            history.append(dict(epoch=epoch,global_step=global_step,training=training,learning_rates=rates,
                **({'smoke_in_sample_debug':validation} if smoke else {'validation':validation,'new_best':improved})))
            save_last()
            progress(f'Epoch {epoch}: loss={training["loss"]:.6f}; cls={training["ranking_loss"]:.6f}; '
                f'reg={training["loss_components"]["regression"]["loss"] or 0:.6f}; '+
                (f'top1={training["loss_components"]["top1"]["loss"] or 0:.6f}; ' if 'top1' in training['loss_components'] else '')+
                f'steps={training["optimizer_steps"]}; '+
                ('smoke in-sample debug only' if smoke else f'validation selection={key}; best_epoch={best_epoch}'))
        check_frozen()
        if file_hash(adapter.settings['checkpoint'])!=adapter.settings['checkpoint_sha256']:
            raise AssertionError('Original source checkpoint changed')
        result=dict(status='passed' if smoke else 'complete',smoke=smoke,epochs_completed=epoch,global_step=global_step,
            baseline=baseline,history=history,best_epoch=None if smoke else best_epoch,best_key=best_key,
            best_validation=None if smoke else best_evaluation,held_out_metrics_available=not smoke,
            independent_validation=metadata['independent_validation'],validation_scope=metadata['validation_scope'],
            last_checkpoint=str(last_path),best_checkpoint=None if smoke else str(output/'best.pt'),
            parameter_report=adapter.parameter_report(),frozen_state_unchanged=True,base_checkpoint_unchanged=True,
            cuda_peak_memory_bytes=dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
                if config['device']=='cuda' else None,
            preservation_teacher_used=teacher is not None,early_stopped=not smoke and epoch<epochs and config['early_stopping_patience'] is not None and bad_epochs>=config['early_stopping_patience'],
            note='Development smoke artifacts; not a validated adapted model' if smoke else 'Best competes with original baseline; test split never used for training or selection')
        write_json(output/'summary.json',result);write_json(output/'run.json',dict(status=result['status'],**metadata))
        return result
    except BaseException as error:
        write_json(output/'run.json',dict(status='failed',error=f'{type(error).__name__}: {error}',**metadata))
        raise
