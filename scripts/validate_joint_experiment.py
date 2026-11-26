#!/usr/bin/env python3
"""Validate the joint-adaptation definition without constructing or training a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.project_paths import project_path,model_settings
from training.joint_config import load_joint_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--check-resources',action='store_true',help='Also verify dataset readiness and the configured pretrained checkpoint hash')
    args=parser.parse_args();config=load_joint_config(args.config)
    report=dict(status='valid',model_adapter_implemented=True,joint_loss_implemented=True,
        training_implemented=True,experiment_type=config['experiment_type'],
        dataset=str(project_path(config['dataset'])),output=str(project_path(config['output'])),
        adaptation=config['adaptation'],optimizer=config['optimizer'],loss=config['loss'],
        selection=config['selection'],resources_checked=False)
    if args.check_resources:
        from training.data.scene_dataset import read_manifest,file_hash
        from training.runner import check_reviewed_splits
        manifest=read_manifest(project_path(config['dataset']));check_reviewed_splits(manifest)
        settings=model_settings(json.loads(project_path(config['model_config']).read_text()))
        if file_hash(settings['checkpoint'])!=settings['checkpoint_sha256']:
            raise ValueError('Configured original checkpoint hash differs')
        report.update(resources_checked=True,dataset_id=manifest['dataset_id'],
            split_scene_counts={key:value for key,value in manifest['counts'].items() if key.startswith('split:')},
            validation_scope=manifest.get('validation_scope','independent_sessions'),
            base_checkpoint_sha256=settings['checkpoint_sha256'])
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
