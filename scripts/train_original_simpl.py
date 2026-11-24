#!/usr/bin/env python3
"""Fine-tune Original SIMPL's scorer, or run an explicitly marked development smoke test."""
import argparse
from pathlib import Path
import sys
from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.runner import load_training_config,run_training


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--epochs',type=int,help='Total epoch limit, including already completed epochs')
    parser.add_argument('--resume',type=Path,help='last.pt or smoke_last.pt; resume is at an epoch boundary')
    parser.add_argument('--smoke',action='store_true',help='Small unreviewed in-sample check; never an independent validation experiment')
    display=parser.add_mutually_exclusive_group()
    display.add_argument('--progress',dest='show_progress',action='store_true',help='Force progress bars, including redirected output')
    display.add_argument('--no-progress',dest='show_progress',action='store_false',help='Disable progress bars; retain epoch summaries')
    parser.set_defaults(show_progress=None)
    args=parser.parse_args();config=load_training_config(args.config)
    if args.device:config['device']=args.device
    if args.epochs is not None:
        if args.smoke:config['smoke']['epochs']=args.epochs
        else:config['epochs']=args.epochs
    if args.output:config['output']=args.output
    elif args.resume:config['output']=str(args.resume.resolve().parent)
    elif args.smoke:config['output']+='_smoke'
    show_progress=sys.stderr.isatty() if args.show_progress is None else args.show_progress
    result=run_training(config,smoke=args.smoke,resume=args.resume,show_progress=show_progress,
                        progress=tqdm.write if show_progress else lambda text:print(text,flush=True))
    print(f"Finished: {config['output']}; epochs={result['epochs_completed']}; optimizer_steps={result['global_step']}")
    print('Smoke artifacts only; no held-out validation metrics.' if args.smoke else f"Best epoch: {result['best_epoch']}; {result['best_checkpoint']}")


if __name__=='__main__':main()
