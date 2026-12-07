#!/usr/bin/env python3
"""Paired top-1 accuracy of baseline and fully optimized SIMPL publication."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate_history_selection import errors,write_csv
from verify_history_selection import sha

MODES=('baseline','optimized')
METRICS=('ade_m','fde_m','miss')


def summarize(rows):
    result=[]
    for scope in ['all']+sorted({r['bag'] for r in rows}):
        selected=[r for r in rows if scope=='all' or r['bag']==scope]
        cohorts=dict(all=selected,
            vehicles=[r for r in selected if r['class_id'] in ('car','truck')],
            moving_vehicles=[r for r in selected if r['class_id'] in ('car','truck') and r['motion']=='moving'],
            stationary_vehicles=[r for r in selected if r['class_id'] in ('car','truck') and r['motion']=='stationary'],
            pedestrians=[r for r in selected if r['class_id']=='pedestrian'])
        cohorts.update({'class:'+klass:[r for r in selected if r['class_id']==klass]
                        for klass in sorted({r['class_id'] for r in selected})})
        for cohort,group in cohorts.items():
            if not group:continue
            for mode in MODES:
                result.append(dict(scope=scope,cohort=cohort,configuration=mode,forecasts=len(group),
                    **{metric:sum(r[mode+'_'+metric] for r in group)/len(group) for metric in METRICS}))
    return result


def publication_top1(message):
    """Evaluate the actual message convention: index zero is the current state."""
    import numpy as np
    output={}
    for obj in message.objects:
        if not obj.trajectories:raise ValueError('Published object has no trajectories')
        path=max(obj.trajectories,key=lambda mode:mode.probability)
        if len(path.states)!=61 or abs(path.dt-.1)>1e-7:
            raise ValueError('Expected current state plus 60 future samples at 0.1s')
        output[str(obj.track_id)]=np.asarray([(p.x,p.y) for p in path.states[1:]],dtype=np.float32).astype(float)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bags',nargs='+',required=True,type=Path)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--reader-config',type=Path,default=ROOT/'config/training/manual_reader.json')
    p.add_argument('--quality-config',type=Path,default=ROOT/'config/training/manual_scenes.json')
    p.add_argument('--latency-report',type=Path,help='Use the live experiment common warm windows')
    p.add_argument('--stride',type=float,default=.5)
    p.add_argument('--tolerance',type=float,default=.001)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if not a.stride>0:p.error('stride must be positive')
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from training.data.bag_reader import BagEvents,CausalProcessor,load_config,ros_modules
    from training.data.scene_builder import load_scene_config
    from training.data.targets import ReferenceIndex,actor_target
    config=load_config(a.reader_config);config['origin_stride_ns']=round(a.stride*1e9)
    quality=load_scene_config(a.quality_config)['quality']
    ros_modules(config)
    from simpl_original.history import HistoryConfig,resample_capture
    from simpl_original.preprocessing import NativePreprocessor,build_payload,InputNotReady
    from simpl_original.velocity_heading import PedestrianHeadingHistory,apply_pedestrian_headings
    from simpl_original.parking import ParkingFilter,apply_parking_override
    from simpl_original.output import prediction_message
    from simpl_original.model_loader import ModelConfig,load_predictor
    from simpl_original.inference import NativeInference
    from benchmark_simpl import source_hashes
    HistoryConfig(sampling_mode='direct',direct_selection_tolerance_ns=round(a.tolerance*1e9))
    model_hash=sha(a.checkpoint);sources=source_hashes('simpl_original')
    engine=NativeInference(load_predictor(ModelConfig(checkpoint_path=str(a.checkpoint.resolve()),device=a.device)))
    windows={}
    if a.latency_report:
        # The benchmark marks replay completion just before writing its final
        # aggregate. Allow the queued accuracy driver to cross that short gap.
        for _ in range(100):
            if (a.latency_report/'summary.json').exists():break
            time.sleep(.1)
        live=json.loads((a.latency_report/'summary.json').read_text())
        env=json.loads((a.latency_report/'manifest.json').read_text())['environment']
        if env['checkpoint_sha256']!=model_hash or env['sources']!=sources:
            raise ValueError('Accuracy checkpoint/runtime differ from the live latency experiment')
        windows=live['common_windows_ns']
    all_rows,bag_reports=[],[]
    for bag in a.bags:
        bag=bag.resolve()
        entry=dict(uri=str(bag),files=[str(bag)],metadata=None,storage_id='mcap',bag_id=bag.stem)
        processor=CausalProcessor(bag.stem,config)
        headings=PedestrianHeadingHistory();parking=ParkingFilter(.5)
        preprocessors={m:NativePreprocessor(max_scene_tokens=512,max_lane_tokens=256) for m in MODES}
        pending,labels,counts=[],[],Counter()
        first=None;reset_index=0
        for event in BagEvents(entry,config):
            frame,new_labels=processor.consume(event);labels.extend(new_labels)
            if event.role!='tracking':continue
            epoch=int(event.message.header.stamp.sec)*1_000_000_000+int(event.message.header.stamp.nanosec)
            if epoch!=processor.store.epoch_ns:continue
            if processor.store.stats['history_resets']!=reset_index:
                headings.clear();parking.clear();reset_index=processor.store.stats['history_resets']
            hc=headings.capture(processor.store)
            parking.update(event.message,processor.store)
            if frame is None:continue
            first=frame.epoch_ns if first is None else first
            lo,hi=windows.get(str(bag),(first+8_000_000_000,2**63-1))
            if not lo<=frame.epoch_ns<=hi:continue
            capture=processor.store.capture(config['working_frame']);decisions=parking.capture()
            outputs,snapshots={},{}
            for mode in MODES:
                optimized=mode=='optimized'
                cfg=replace(capture['raw_history']['config'],sampling_mode='direct' if optimized else 'interpolate',
                            direct_selection_tolerance_ns=round(a.tolerance*1e9))
                detached=dict(capture,raw_history=dict(capture['raw_history'],config=cfg))
                snapshot=resample_capture(detached,preprocessing_optimizations=optimized,skip_inactive_history=optimized)
                try:
                    payload=build_payload(snapshot,frame.active_map,predict_all_supported_tracks=True)
                    apply_pedestrian_headings(payload,dict(hc,config=cfg))
                    scene=preprocessors[mode].prepare(payload)
                    forecast=engine.infer(scene)
                    message,_=prediction_message(forecast,snapshot,target_track_id=scene.target_track_id,
                        publish_all_actors=True,publish_top1_only=optimized,
                        parking_decisions=decisions if optimized else None)
                    if not optimized:apply_parking_override(message,decisions)
                    outputs[mode]=publication_top1(message);snapshots[mode]=snapshot
                except InputNotReady as error:
                    counts[mode+': '+str(error)]+=1
            if len(outputs)!=2:
                counts['unpaired_scenes']+=1;continue
            counts['paired_scenes']+=1
            counts['output_id_mismatch_scenes']+=outputs['baseline'].keys()!=outputs['optimized'].keys()
            metadata={v['track_id']:v for v in snapshots['baseline']['actors']}
            reference_frame=SimpleNamespace(bag_id=frame.bag_id,reset_index=frame.reset_index,epoch_ns=frame.epoch_ns)
            for key in outputs['baseline'].keys() & outputs['optimized'].keys():
                pending.append((reference_frame,metadata[key],{m:outputs[m][key] for m in MODES},
                                decisions.get(key,{}).get('stationary',False)))
            if counts['paired_scenes']%25==0:
                print(f'{bag.stem}: {counts["paired_scenes"]} paired scenes',flush=True)
        reference=ReferenceIndex(labels,quality,config['working_frame']);rows=[]
        for frame,actor,outputs,stationary in pending:
            target=actor_target(frame,actor,actor,reference,quality)
            if not target['train_mask'] or not all(target['valid']):
                counts.update('rejected:'+reason for reason in target['reasons']);continue
            row=dict(bag=bag.stem,epoch_ns=frame.epoch_ns,track_id=actor['track_id'],class_id=actor['class_id'],
                     motion=target['quality']['motion_bucket'],parking_override=stationary)
            for mode in MODES:
                metrics=errors(outputs[mode][None,:,:],np.ones(1),target['xy_m'])
                row.update({mode+'_'+key:metrics[key] for key in METRICS})
            row['mean_top1_separation_m']=float(np.linalg.norm(outputs['baseline']-outputs['optimized'],axis=-1).mean())
            row['endpoint_top1_separation_m']=float(np.linalg.norm(outputs['baseline'][-1]-outputs['optimized'][-1]))
            rows.append(row)
        if not rows:raise ValueError('No paired complete-horizon forecasts: '+str(bag))
        write_csv(a.output/(bag.stem+'_details.csv'),rows)
        all_rows.extend(rows)
        report=dict(bag=str(bag),diagnostics=dict(counts),candidate_forecasts=len(pending),evaluated_forecasts=len(rows),
                    reference_diagnostics=dict(reference.diagnostics),
                    recovered_misses=sum(r['baseline_miss'] and not r['optimized_miss'] for r in rows),
                    introduced_misses=sum(not r['baseline_miss'] and r['optimized_miss'] for r in rows))
        bag_reports.append(report)
        (a.output/(bag.stem+'_summary.json')).write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    if sha(a.checkpoint)!=model_hash or source_hashes('simpl_original')!=sources:
        raise ValueError('Checkpoint/runtime changed during evaluation')
    metrics=summarize(all_rows);write_csv(a.output/'summary.csv',metrics)
    result=dict(checkpoint_sha256=model_hash,runtime_sources=sources,checkpoint_unchanged=True,
        horizon_s=6.,stride_s=a.stride,direct_tolerance_s=a.tolerance,quality=quality,metrics=metrics,bags=bag_reports,
        protocol='Fixed paired scene cutoffs with identical causal observations/maps. Baseline: interpolate, full histories, all-mode construction then parking. Optimized: direct history, inactive-history skipping, direct stationary construction, top-1 publication. Pedestrian velocity headings and parking on in both. Actual published float32 top-1 samples evaluated at 0.1 to 6.0 seconds. Future first-seen tracker positions; quality-segmented complete horizons; shared baseline history eligibility. Miss: FDE > 2 m. Motion: past 1 s displacement >= 1 m for cars/trucks. No oracle comparison because optimized publication retains one mode.')
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Manual-driving optimization accuracy at 6 seconds','',result['protocol'],'',
        '| Scope | Cohort | Configuration | Forecasts | Top-1 ADE (m) | Top-1 FDE (m) | Miss rate |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f"| {r['scope']} | {r['cohort']} | {r['configuration']} | {r['forecasts']} | {r['ade_m']:.4f} | {r['fde_m']:.4f} | {100*r['miss']:.2f}% |")
    lines+=['','Each eligible object forecast is weighted equally. Repeated, overlapping forecast windows are correlated. '
            'Accuracy is measured on fixed scenes to avoid bias from differing live output coverage. It is not a freshness-adjusted planning metric. '
            'Latency/coverage are measured separately in full live replays. Reference positions are tracker pseudo-ground truth, not manual annotations. '
            'These bags remain held out from training; no weights were updated.','']
    (a.output/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
