#!/usr/bin/env python3
"""Train Original SIMPL fusion LoRA, scoring and configured regression parameters."""
from copy import deepcopy
import argparse
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.joint_checkpoints import load_joint_checkpoint
from training.joint_config import load_joint_config
from training.joint_runner import run_joint_training


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--output')
    parser.add_argument('--epochs',type=int,help='Total epoch limit, including resumed epochs')
    parser.add_argument('--resume',type=Path,help='Joint last.pt or smoke_last.pt; restores saved config when --config is omitted')
    parser.add_argument('--smoke',action='store_true',help='Small training-only development run; no best-model selection')
    parser.add_argument('--smoke-scenes',type=int,help='Override the development scene budget')
    display=parser.add_mutually_exclusive_group()
    display.add_argument('--progress',dest='show_progress',action='store_true')
    display.add_argument('--no-progress',dest='show_progress',action='store_false')
    parser.set_defaults(show_progress=None)
    args=parser.parse_args()
    checkpoint=load_joint_checkpoint(args.resume) if args.resume else None
    config=deepcopy(checkpoint['config']) if checkpoint is not None and args.config is None else load_joint_config(args.config)
    smoke=args.smoke or bool(checkpoint is not None and checkpoint['smoke'])
    if args.device:config['device']=args.device
    if args.output:config['output']=args.output
    elif args.resume:config['output']=str(args.resume.resolve().parent)
    elif smoke:config['output']+='_smoke'
    if args.smoke_scenes is not None:
        if not smoke:parser.error('--smoke-scenes requires --smoke')
        config['smoke']['scenes']=args.smoke_scenes
    if args.epochs is not None:
        if smoke:config['smoke']['epochs']=args.epochs
        else:config['epochs']=args.epochs
    show_progress=sys.stderr.isatty() if args.show_progress is None else args.show_progress
    result=run_joint_training(config,smoke=smoke,resume=args.resume,show_progress=show_progress,
        progress=tqdm.write if show_progress else lambda text:print(text,flush=True))
    print(f'Finished {result["epochs_completed"]} epochs; {result["global_step"]} optimizer steps')
    print('Smoke only; no held-out validation metrics.' if smoke else f'Best epoch: {result["best_epoch"]}; {result["best_checkpoint"]}')


if __name__=='__main__':main()
