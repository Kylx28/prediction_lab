#!/usr/bin/env python3
"""Build immutable manual-driving scene shards, masked targets and split diagnostics."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.data.scene_builder import load_scene_config,prepare_dataset
from benchmark.project_paths import project_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',help='New empty dataset directory; existing datasets are never overwritten')
    args=parser.parse_args()
    config=load_scene_config(args.config)
    if args.output:config['output']=args.output
    result=prepare_dataset(config,progress=lambda value:print(value,flush=True))
    print(f"Saved {project_path(config['output'])/'manifest.json'}",flush=True)
    print(f"Scenes: {result['counts']['scenes']}; actor windows: {result['counts']['eligible_actor_windows']}")
    print(f"Training ready: {result['training_ready']}; {', '.join(result['blocking_reasons']) or 'reviewed splits validated'}")


if __name__=='__main__':main()
