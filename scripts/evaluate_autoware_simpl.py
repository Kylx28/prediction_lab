#!/usr/bin/env python3
"""Evaluate Autoware SIMPL ONNX on the same prepared actor-window targets as training."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from tqdm import tqdm

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.adapters import adapt_map
from training.autoware_evaluation import prepare_request,PREPROCESS
from training.data.scene_dataset import file_hash,write_json
from training.data.torch_dataset import SceneDataset
from training.evaluation import Metrics
from training.models.original import TrainingOutput


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'datasets/manual_scenes_full_v1')
    parser.add_argument('--split',choices=['train','val','test'],default='val')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--onnx',type=Path)
    parser.add_argument('--reference-report',type=Path,help='Verify the same dataset and report full/paired coverage')
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output file')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'config/experiment.json').read_text())
    if args.onnx:config['paths']['onnx']=str(args.onnx.resolve())
    model=Path(config['paths']['onnx']);assert model.is_file()
    # Original tracker pose headings, native 0.7 s history, no parked override or score cutoff.
    config['simpl'].update(history_dt_s=.1,num_past=8,score_threshold=0.,output_crop_steps=60,
        pedestrian_heading='dataset_heading',stationary_override=False)
    exe=ROOT/'build/simpl_scene_adapter'
    if not exe.is_file():parser.error('Build simpl_scene_adapter first (see README)')
    dataset=SceneDataset(args.dataset,args.split)
    manifest_hash=file_hash(dataset.root/'manifest.json')
    reference=json.loads(args.reference_report.read_text()) if args.reference_report else None
    if reference:
        assert reference['dataset_manifest_sha256']==manifest_hash and reference['split']==args.split
    metric=Metrics((6.,),2.);coverage=Counter();maps={};scenes=0;parity=None
    excluded=[];paired_groups=Counter();started=time.perf_counter()
    env=os.environ.copy();env['LD_LIBRARY_PATH']=os.pathsep.join(config['runtime']['library_directories']+[env.get('LD_LIBRARY_PATH','')])
    predictions=args.output.with_suffix('.predictions.jsonl.gz')
    errors=args.output.with_suffix('.stderr.log')
    with tempfile.TemporaryDirectory(prefix='autoware-scenes-') as directory,errors.open('w') as stderr,gzip.open(predictions,'wt') as details:
      process=subprocess.Popen([str(exe)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,text=True,bufsize=1,cwd=directory,env=env)
      try:
        for scene in tqdm(dataset,total=dataset.manifest['counts']['split:'+args.split],desc='Autoware SIMPL',unit='scene',mininterval=1):
            if scene['map_ref'] not in maps:
                _,polylines,diagnostics=adapt_map(scene['input']['map_geometry'],config['adapters'])
                maps[scene['map_ref']]=polylines
            request=prepare_request(scene['input'],config,maps[scene['map_ref']])
            process.stdin.write(json.dumps(request,allow_nan=False)+'\n');process.stdin.flush()
            line=process.stdout.readline()
            if not line:raise RuntimeError('Autoware adapter terminated: '+errors.read_text()[-4000:])
            response=json.loads(line)
            assert response['scenario_id']==scene['input']['scenario_id'] and response['frame_id']==scene['input']['frame_id']
            assert response['status']=='ok' and response['dt_s']==.1 and response['start_offset_s']==.1
            if parity is None:
                # Independent check against the previously verified one-focal executable.
                old=subprocess.run([str(ROOT/'build/simpl_adapter')],input=json.dumps(request),text=True,
                    capture_output=True,cwd=directory,env=env,timeout=120,check=True)
                native=json.loads(old.stdout)
                focal=next(o for o in response['objects'] if o['track_id']==request['scenario']['target_track_id'])
                left=sorted(focal['modes'],key=lambda m:m['probability'],reverse=True)
                right=sorted(native['modes'],key=lambda m:m['probability'],reverse=True)
                delta=float(np.max(np.abs(np.asarray([m['xy_m'] for m in left])-np.asarray([m['xy_m'] for m in right]))))
                pdelta=float(np.max(np.abs(np.asarray([m['probability'] for m in left])-np.asarray([m['probability'] for m in right]))))
                assert delta<.001 and pdelta<1e-5,(delta,pdelta)
                parity=dict(scene_id=scene['scene_id'],max_world_path_delta_m=delta,max_probability_delta=pdelta)
            objects={o['track_id']:o for o in response['objects']}
            assert len(objects)==len(response['objects'])
            candidates=[r for r in scene['targets']['actors'] if r['train_mask'] and all(r['valid'])]
            selected={h['agent_id'] for h in request['adapted']['simpl']['agent_histories']}
            for row in candidates:
                coverage['eligible_actor_windows']+=1
                if row['track_id'] not in objects:
                    reason='outside_class_or_agent_capacity' if row['track_id'] not in selected else 'not_published'
                    coverage['excluded.'+reason]+=1
                    excluded.append(dict(scene_id=scene['scene_id'],track_id=row['track_id'],reason=reason))
            rows=[r for r in candidates if r['track_id'] in objects]
            if rows:
                paths=[];probs=[]
                for row in rows:
                    modes=sorted(objects[row['track_id']]['modes'],key=lambda m:m['probability'],reverse=True)
                    xy=np.asarray([m['xy_m'] for m in modes],dtype=np.float64)
                    p=np.asarray([m['probability'] for m in modes],dtype=np.float64)
                    assert xy.shape==(6,60,2) and np.isfinite(xy).all() and p.shape==(6,)
                    assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
                    paths.append(xy);probs.append(p)
                    details.write(json.dumps(dict(scene_id=scene['scene_id'],bag_id=scene['bag_id'],track_id=row['track_id'],
                        input_sha256=scene['input_sha256'],class_id=row['class_id'],motion=row['quality']['motion_bucket'],modes=modes),allow_nan=False)+'\n')
                ids=[r['track_id'] for r in rows];n=len(ids)
                batch=dict(TRAJS=[dict(TRAJS_TID=ids,TRAJS_POS_FUT=torch.tensor([r['xy_m'] for r in rows],dtype=torch.float64),
                    PAD_FUT=torch.ones(n,60,dtype=torch.bool),TRAIN_MASK=torch.ones(n,dtype=torch.bool))],
                    SUPERVISION_META=[{r['track_id']:dict(class_id=r['class_id'],motion=r['quality']['motion_bucket']) for r in rows}],
                    TRAINING_META=[dict(bag_id=scene['bag_id'])])
                metric.update(TrainingOutput([torch.tensor(np.stack(probs))],[torch.tensor(np.stack(paths))],[None],[None]),batch)
                coverage['predicted_actor_windows']+=n
            scenes+=1
        process.stdin.close();assert process.wait(timeout=30)==0
      finally:
        if process.poll() is None:process.terminate();process.wait(timeout=30)
    rows=metric.report()
    if reference and not excluded:
        key=lambda r:(r['scope'],r['horizon_s'],r['class_id'],r['motion'])
        assert {key(r):r['forecasts'] for r in rows}=={key(r):r['forecasts'] for r in reference['metrics']}
    sources={str(p.relative_to(ROOT)):file_hash(p) for p in [Path(__file__),ROOT/'training/autoware_evaluation.py',ROOT/'cpp/simpl_scene_adapter.cpp']}
    report=dict(model='simpl_autoware',split=args.split,scenes=scenes,metrics=rows,evaluation_horizons_s=[6.],
        dataset_id=dataset.manifest['dataset_id'],dataset_manifest_sha256=manifest_hash,checkpoint=str(model),checkpoint_sha256=file_hash(model),
        config=config,preprocess=PREPROCESS,coverage=dict(coverage),excluded_windows=excluded,
        exact_reference_cohort=not excluded if reference else None,adapter_parity=parity,
        source_sha256=sources,executable_sha256=file_hash(exe),
        protocol='Observed-only saved scenes; native C++ preprocessing, ONNX inference, postprocessing; 8 observations at 0.1 s; tracker pose headings; no stationary override; six unfiltered modes; six-second future tracker targets.',
        validation_scope=dataset.manifest['validation_scope'],independent_validation=False,wall_seconds=time.perf_counter()-started)
    write_json(args.output,report)
    print('Saved',args.output,'coverage:',dict(coverage),flush=True)

if __name__=='__main__':main()
