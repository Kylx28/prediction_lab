#!/usr/bin/env python3
"""Evaluate baseline or adapted Original SIMPL on a prepared scene partition."""
import argparse
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.project_paths import project_path
from training.checkpoints import frozen_hash,load_checkpoint
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.evaluation import evaluate
from training.losses import RankingLoss
from training.models.original import OriginalSceneCollator,TrainableOriginalSimpl
from training.runner import load_training_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--dataset')
    parser.add_argument('--split',choices=('train','val','test','unassigned'),default='val')
    parser.add_argument('--checkpoint',type=Path,help='Omit for the frozen original baseline')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--horizons-s',type=float,nargs='+',default=[6.0],
                        help='Metric horizons in seconds (default: 6), including for historical checkpoints')
    parser.add_argument('--smoke-inspection',action='store_true',help='Explicitly allow unreviewed data/smoke weights; results are development diagnostics only')
    parser.add_argument('--max-scenes',type=int,help='Bound development inspection only; normal evaluation always covers the complete partition')
    args=parser.parse_args();config=load_training_config(args.config)
    if args.dataset:config['dataset']=args.dataset
    if args.device:config['device']=args.device
    output=project_path(args.output)
    if output.exists():parser.error('Use a new output file')
    if args.max_scenes is not None and (not args.smoke_inspection or args.max_scenes<1):
        parser.error('--max-scenes requires --smoke-inspection and a positive limit')
    dataset=SceneDataset(project_path(config['dataset']),args.split,allow_unreviewed_for_smoke=args.smoke_inspection)
    settings=json.loads(project_path(config['model_config']).read_text())
    adapter=TrainableOriginalSimpl(settings,device=config['device'],trainable='frozen')
    frozen=frozen_hash(adapter.model);checkpoint=None
    if args.checkpoint:
        checkpoint=load_checkpoint(args.checkpoint)
        if checkpoint['smoke'] and not args.smoke_inspection:parser.error('Smoke weights require explicit --smoke-inspection')
        if checkpoint['base_checkpoint_sha256']!=adapter.settings['checkpoint_sha256'] or checkpoint['upstream_commit']!=adapter.settings['upstream_commit']:
            raise ValueError('Checkpoint is based on a different pretrained model/upstream revision')
        adapter.model.load_state_dict(checkpoint['state_dict'],strict=True)
        if frozen_hash(adapter.model)!=frozen:raise ValueError('Checkpoint changes more than the scoring head')
    collator=OriginalSceneCollator(adapter.helper,reader_config=dataset.manifest['reader_config'],upstream=adapter.settings['upstream'])
    scenes=islice(dataset,args.max_scenes) if args.max_scenes is not None else dataset
    report=evaluate(adapter,scenes,collator,RankingLoss(config['loss']),batch_size=config['batch_size'],
        horizons=args.horizons_s,miss_threshold_m=config['evaluation']['miss_threshold_m'])
    report.update(dataset_id=dataset.manifest['dataset_id'],dataset_manifest_sha256=file_hash(dataset.root/'manifest.json'),
                  split=args.split,checkpoint=str(args.checkpoint) if args.checkpoint else 'original_pretrained',
                  checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else adapter.settings['checkpoint_sha256'],
                  evaluation_horizons_s=args.horizons_s,development_inspection=args.smoke_inspection,scene_limit=args.max_scenes,config=config,
                  validation_scope=dataset.manifest.get('validation_scope','independent_sessions'),
                  independent_validation=not args.smoke_inspection and dataset.manifest.get('independent_validation',True))
    write_json(output,report);print(f'Saved {output}')


if __name__=='__main__':main()
