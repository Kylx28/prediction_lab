#!/usr/bin/env python3
"""Export a separate native ROS-compatible checkpoint and verify real-scene parity."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import shutil
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from training.checkpoints import cpu_state,save_checkpoint
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.joint_checkpoints import load_joint_checkpoint,restore_joint_adapter
from training.models.original import OriginalSceneCollator
from training.native_export import merge_native_model


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--scenes',type=int,default=3,help='Training scenes from distinct bags, plus a ragged batch')
    parser.add_argument('--devices',nargs='+',choices=['cpu','cuda'],default=['cpu','cuda'])
    args=parser.parse_args();source=args.checkpoint.resolve(strict=True);out=args.output_dir.resolve()
    if args.scenes<1:parser.error('--scenes must be positive')
    if out.exists():parser.error('Use a new output directory; exports are never overwritten')
    if out.is_relative_to(source.parent):parser.error('Export must be outside the training-run directory')
    checkpoint=load_joint_checkpoint(source)
    if checkpoint['smoke']:parser.error('Cannot export smoke weights for ROS use')
    before=file_hash(source);sidecar=source.with_suffix(source.suffix+'.sha256');sidecar_before=file_hash(sidecar)
    pretrained=Path(checkpoint['model_settings']['checkpoint'])
    if not pretrained.is_absolute():pretrained=ROOT/pretrained
    pretrained=pretrained.resolve(strict=True);pretrained_before=file_hash(pretrained)
    out.mkdir(parents=True)
    # Preserve a byte-identical copy BEFORE constructing or merging any model.
    backup=out/'source_best.pt';shutil.copy2(source,backup)
    shutil.copy2(sidecar,backup.with_suffix('.pt.sha256'))
    assert file_hash(backup)==before
    source_stat=source.stat()
    write_json(out/'source_preservation.json',dict(source=str(source),sha256=before,backup=str(backup),
        backup_sha256=file_hash(backup),source_mtime_ns=source_stat.st_mtime_ns))
    print('Source preserved before merge:',backup,'SHA256:',before,flush=True)
    try:
        adapter=restore_joint_adapter(checkpoint,device='cpu')
        merged,checks=merge_native_model(adapter.model,checkpoint['config']['adaptation']['lora']['target_modules'])
        merged_state=cpu_state(merged)
        # Verify all non-attention tensors, including the two fine-tuned MLPs, survive exactly.
        original_state=adapter.model.state_dict()
        for name,value in merged_state.items():
            if name in original_state:assert torch.equal(value,original_state[name]),name
        exported=out/'model.pt'
        exported_hash=save_checkpoint(exported,dict(state_dict=merged_state,epoch=checkpoint.get('epoch'),
            export_type='original_simpl_native_merged',source_checkpoint_sha256=before,
            upstream_commit=checkpoint['upstream_commit'],base_checkpoint_sha256=checkpoint['base_checkpoint_sha256']))
        reader=SceneDataset(ROOT/checkpoint['config']['dataset'],'train')
        scenes=[];bags=set()
        for scene in reader:
            if scene['bag_id'] in bags:continue
            scenes.append(scene);bags.add(scene['bag_id'])
            if len(scenes)==args.scenes:break
        if len(scenes)!=args.scenes:raise ValueError('Insufficient distinct training bags for verification')
        ros_package=Path(reader.manifest['reader_config']['ros_package'])
        if not ros_package.is_absolute():ros_package=ROOT/ros_package
        sys.path.insert(0,str(ros_package.resolve()))
        from simpl_original.model_loader import ModelConfig,load_predictor
        records=[]
        for device in args.devices:
            if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('Requested CUDA verification but CUDA is unavailable')
            reference=restore_joint_adapter(checkpoint,device=device)
            # Exercise the ACTUAL ROS model loader, not just a local load_state_dict.
            native=load_predictor(ModelConfig(str(ROOT),str(reference.settings['upstream']),str(exported),
                checkpoint_sha256=exported_hash,device=device))
            assert set(native.model.state_dict())==set(merged_state)
            collator=OriginalSceneCollator(reference.helper,reader_config=reader.manifest['reader_config'],upstream=reference.settings['upstream'])
            for selected in [[s] for s in scenes]+[scenes]:
                batch=collator(selected)
                with torch.no_grad():
                    expected=reference(batch)
                    actual=native.model(native.model.pre_process(batch))
                    expected_world=reference.world_predictions(expected,batch)
                    # Same actor-local -> working-frame transform used by the native adapter.
                    from training.models.original import actor_to_world
                    actual_world=[actor_to_world(paths,batch['TRAJS'][i]['TRAJS_CTRS'],batch['TRAJS'][i]['TRAJS_VECS'],batch['ROT'][i],batch['ORIG'][i]) for i,paths in enumerate(actual[1])]
                def max_delta(left,right):return max(float((a-b).abs().max()) for a,b in zip(left,right))
                p=max_delta(expected.probabilities,actual[0]);local=max_delta(expected.trajectories,actual[1]);world=max_delta(expected_world,actual_world)
                assert p<=2e-6 and local<=2e-4 and world<=1e-3,(p,local,world)
                assert all(torch.isfinite(t).all() for group in [actual[0],actual[1],actual_world] for t in group)
                assert all(torch.equal(a.argmax(-1),b.argmax(-1)) for a,b in zip(expected.probabilities,actual[0]))
                records.append(dict(device=device,scene_ids=[s['scene_id'] for s in selected],
                    actors=sum(len(t['TRAJS_TID']) for t in batch['TRAJS']),probability_max_abs=p,
                    local_path_max_abs_m=local,world_path_max_abs_m=world,top1_identical=True))
                print('Parity:',records[-1],flush=True)
            del reference,native
            if device=='cuda':torch.cuda.empty_cache()
        write_json(out/'verification.json',dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),
            epoch=checkpoint.get('epoch'),source_checkpoint=str(source),source_sha256=before,backup_sha256=file_hash(backup),
            exported_checkpoint=str(exported),exported_sha256=exported_hash,merge_checks=checks,prediction_checks=records,
            all_other_native_tensors_exact=True,ros_model_loader_verified=True,
            source_checkpoint_unchanged=file_hash(source)==before and file_hash(sidecar)==sidecar_before,
            pretrained_checkpoint_unchanged=file_hash(pretrained)==pretrained_before,
            verification_scope='Training scenes from distinct bags, individual and ragged batches; all six modes and all actors; no test-set selection'))
        (out/'launch_finetuned.sh').write_text('\n'.join([
            '#!/usr/bin/env bash',
            'ros2 launch simpl_original simpl_original.launch.py ' + chr(92),
            '  checkpoint_path:="'+str(exported)+'" ' + chr(92),
            '  checkpoint_sha256:="'+exported_hash+'" ' + chr(92),
            '  use_sim_time:=true "$@"', '']).replace('\\n','\n'))
        print('Verified export:',exported,'SHA256:',exported_hash,flush=True)
    finally:
        assert file_hash(source)==before,'SOURCE CHECKPOINT CHANGED'
        assert file_hash(sidecar)==sidecar_before,'SOURCE SIDECAR CHANGED'
        assert file_hash(backup)==before,'BACKUP CHANGED'
        assert file_hash(pretrained)==pretrained_before,'PRETRAINED CHECKPOINT CHANGED'

if __name__=='__main__':main()
