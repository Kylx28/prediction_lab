#!/usr/bin/env python3
"""Evaluate a parametrized joint checkpoint after reconstructing its LoRA graph."""
import argparse
from itertools import islice
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.project_paths import project_path
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.joint_checkpoints import load_joint_checkpoint,restore_joint_adapter
from training.joint_evaluation import evaluate_joint
from training.joint_losses import JointLoss
from training.models.original import OriginalSceneCollator,TrainableOriginalSimpl


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--dataset',type=Path,help='Evaluate on another prepared dataset without changing checkpoint settings')
    parser.add_argument('--split',choices=('train','val','test'),default='val')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',required=True)
    parser.add_argument('--horizons-s',type=float,nargs='+',default=[6.0],
                        help='Metric horizons in seconds (default: 6), including for historical checkpoints')
    parser.add_argument('--smoke-inspection',action='store_true')
    parser.add_argument('--max-scenes',type=int,help='Development inspection only')
    args=parser.parse_args();output=project_path(args.output)
    if output.exists():parser.error('Use a new output file')
    if args.max_scenes is not None and (not args.smoke_inspection or args.max_scenes<1):
        parser.error('--max-scenes requires --smoke-inspection and a positive limit')
    checkpoint=load_joint_checkpoint(args.checkpoint)
    if checkpoint['smoke'] and not args.smoke_inspection:parser.error('Smoke weights require --smoke-inspection')
    config=checkpoint['config']
    dataset=SceneDataset(project_path(args.dataset or config['dataset']),args.split,allow_unreviewed_for_smoke=args.smoke_inspection)
    adapter=restore_joint_adapter(checkpoint,device=args.device)
    teacher=None
    if config['loss']['preservation']['enabled']:
        teacher=TrainableOriginalSimpl(checkpoint['model_settings'],device=args.device,trainable='frozen').eval()
    collator=OriginalSceneCollator(adapter.helper,reader_config=dataset.manifest['reader_config'],upstream=adapter.settings['upstream'])
    rows=islice(dataset,args.max_scenes) if args.max_scenes is not None else dataset
    report=evaluate_joint(adapter,rows,collator,JointLoss(config),teacher=teacher,batch_size=config['batch_size'],
        horizons=args.horizons_s,miss_threshold_m=config['evaluation']['miss_threshold_m'])
    report.update(dataset_id=dataset.manifest['dataset_id'],dataset_manifest_sha256=file_hash(dataset.root/'manifest.json'),
        training_dataset=config['dataset'],dataset_root=str(dataset.root),
        checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=file_hash(args.checkpoint),split=args.split,
        evaluation_horizons_s=args.horizons_s,development_inspection=args.smoke_inspection,scene_limit=args.max_scenes,
        validation_scope=dataset.manifest.get('validation_scope','independent_sessions'),
        independent_validation=not args.smoke_inspection and dataset.manifest.get('independent_validation',True))
    write_json(output,report);print(f'Saved {output}')


if __name__=='__main__':main()
