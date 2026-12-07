#!/usr/bin/env python3
"""Paired six-second accuracy evaluation of the two ROS history sampling modes."""
import argparse
from collections import Counter
from dataclasses import replace
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_history_selection import sha

METRICS = ('ade_m', 'fde_m', 'miss', 'min_ade_m', 'min_fde_m', 'best_miss')


def errors(paths, probabilities, target):
    import numpy as np
    distances = np.linalg.norm(paths-np.asarray(target)[None, :, :], axis=-1)
    ade, fde = distances.mean(axis=1), distances[:, -1]
    top = int(probabilities.argmax())
    return dict(ade_m=float(ade[top]), fde_m=float(fde[top]), miss=int(fde[top] > 2.),
                min_ade_m=float(ade.min()), min_fde_m=float(fde.min()), best_miss=int(fde.min() > 2.))


def summarize(rows):
    scopes = ['all']+sorted({r['bag'] for r in rows})
    result = []
    for scope in scopes:
        bag_rows = [r for r in rows if scope == 'all' or r['bag'] == scope]
        for cohort in ('all', 'moving_vehicles', 'stationary_vehicles', 'pedestrians'):
            chosen = [r for r in bag_rows if cohort == 'all' or
                      (cohort == 'moving_vehicles' and r['class_id'] in ('car', 'truck') and r['motion'] == 'moving') or
                      (cohort == 'stationary_vehicles' and r['class_id'] in ('car', 'truck') and r['motion'] == 'stationary') or
                      (cohort == 'pedestrians' and r['class_id'] == 'pedestrian')]
            if not chosen:
                continue
            for mode in ('interpolate', 'direct'):
                result.append(dict(scope=scope, cohort=cohort, mode=mode, forecasts=len(chosen),
                                   **{m: sum(r[mode+'_'+m] for r in chosen)/len(chosen) for m in METRICS}))
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bags', nargs='+', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--reader-config', type=Path, default=ROOT/'config/training/dufferin_10_12_reader.json')
    p.add_argument('--quality-config', type=Path, default=ROOT/'config/training/dufferin_10_12_scenes.json')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--stride', type=float, default=.5)
    p.add_argument('--tolerance', type=float, default=.001)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if not a.stride > 0:
        p.error('stride must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from training.data.bag_reader import BagEvents, CausalProcessor, load_config, ros_modules
    from training.data.targets import ReferenceIndex, actor_target
    from training.data.scene_builder import load_scene_config
    quality = load_scene_config(a.quality_config)['quality']
    config = load_config(a.reader_config)
    config['origin_stride_ns'] = round(a.stride*1e9)
    ros_modules(config)
    from simpl_original.history import HistoryConfig, resample_capture
    from simpl_original.preprocessing import NativePreprocessor, build_payload, InputNotReady
    from simpl_original.velocity_heading import PedestrianHeadingHistory, apply_pedestrian_headings
    from simpl_original.model_loader import ModelConfig, load_predictor
    from simpl_original.inference import NativeInference
    HistoryConfig(sampling_mode='direct', direct_selection_tolerance_ns=round(a.tolerance*1e9))
    checkpoint_hash = sha(a.checkpoint)
    engine = NativeInference(load_predictor(ModelConfig(checkpoint_path=str(a.checkpoint.resolve()), device=a.device)))
    all_rows, bag_reports = [], []
    for bag in a.bags:
        bag = bag.resolve()
        entry = dict(uri=str(bag), files=[str(bag)], metadata=None, storage_id='mcap', bag_id=bag.stem)
        processor = CausalProcessor(bag.stem, config)
        heading_history = PedestrianHeadingHistory()
        preprocessors = {m: NativePreprocessor(max_scene_tokens=512, max_lane_tokens=256)
                         for m in ('interpolate', 'direct')}
        pending, labels, diagnostics = [], [], Counter()
        first = None
        for event in BagEvents(entry, config):
            frame, new_labels = processor.consume(event)
            labels.extend(new_labels)
            if event.role != 'tracking':
                continue
            hc = heading_history.capture(processor.store)
            if frame is None:
                continue
            first = frame.epoch_ns if first is None else first
            if frame.epoch_ns-first < 5_000_000_000:
                diagnostics['warmup_scenes'] += 1
                continue
            capture = processor.store.capture(config['working_frame'])
            prepared, snapshots = {}, {}
            for mode in preprocessors:
                cfg = replace(capture['raw_history']['config'], sampling_mode=mode,
                              direct_selection_tolerance_ns=round(a.tolerance*1e9))
                snapshot = resample_capture(dict(capture, raw_history=dict(capture['raw_history'], config=cfg)),
                                            preprocessing_optimizations=True)
                try:
                    payload = build_payload(snapshot, frame.active_map, predict_all_supported_tracks=True)
                    apply_pedestrian_headings(payload, dict(hc, config=cfg))
                    prepared[mode] = preprocessors[mode].prepare(payload)
                    snapshots[mode] = snapshot
                except InputNotReady as e:
                    diagnostics[mode+': '+str(e)] += 1
            if len(prepared) != 2:
                diagnostics['unpaired_scenes'] += 1
                continue
            forecasts = {m: engine.infer(prepared[m]) for m in preprocessors}
            f, g = forecasts['interpolate'], forecasts['direct']
            diagnostics['paired_scenes'] += 1
            diagnostics['actor_id_mismatch_scenes'] += f.actor_track_ids != g.actor_track_ids
            metadata = {actor['track_id']:actor for actor in snapshots['interpolate']['actors']}
            ri = {key:i for i,key in enumerate(g.actor_track_ids)}
            reference_frame = SimpleNamespace(bag_id=frame.bag_id, reset_index=frame.reset_index, epoch_ns=frame.epoch_ns)
            for i, key in enumerate(f.actor_track_ids):
                if key == 'AV' or key not in ri:
                    continue
                pending.append((reference_frame, metadata[key],
                                {m:(v.xy_m[i if m == 'interpolate' else ri[key]].copy(),
                                    v.probabilities[i if m == 'interpolate' else ri[key]].copy())
                                 for m,v in forecasts.items()}))
            if diagnostics['paired_scenes'] % 25 == 0:
                print(f'{bag.stem}: {diagnostics["paired_scenes"]} paired scenes', flush=True)
        # Future tracking is joined only after causal input preprocessing and inference finish.
        index = ReferenceIndex(labels, quality, config['working_frame'])
        rows = []
        for frame, actor, forecasts in pending:
            target = actor_target(frame, actor, actor, index, quality)
            if not target['train_mask'] or not all(target['valid']):
                diagnostics.update('rejected:'+reason for reason in target['reasons'])
                continue
            row = dict(bag=bag.stem, epoch_ns=frame.epoch_ns, track_id=actor['track_id'],
                       class_id=actor['class_id'], motion=target['quality']['motion_bucket'])
            for mode, (paths, probabilities) in forecasts.items():
                row.update({mode+'_'+key:value for key,value in errors(paths, probabilities, target['xy_m']).items()})
            rows.append(row)
        if not rows:
            raise RuntimeError('No forecasts with complete targets: '+str(bag))
        write_csv(a.output/(bag.stem+'_details.csv'), rows)
        all_rows.extend(rows)
        bag_reports.append(dict(bag=str(bag), diagnostics=dict(diagnostics), reference_diagnostics=dict(index.diagnostics),
                                candidate_object_forecasts=len(pending), evaluated_object_forecasts=len(rows),
                                top1_miss_recovered_by_direct=sum(r['interpolate_miss'] and not r['direct_miss'] for r in rows),
                                top1_miss_introduced_by_direct=sum(not r['interpolate_miss'] and r['direct_miss'] for r in rows)))
        print(json.dumps(bag_reports[-1], indent=2), flush=True)
    assert sha(a.checkpoint) == checkpoint_hash, 'Checkpoint changed during evaluation'
    summary = summarize(all_rows)
    write_csv(a.output/'summary.csv', summary)
    result = dict(checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=checkpoint_hash, checkpoint_unchanged=True,
                  horizon_s=6., stride_s=a.stride, tolerance_s=a.tolerance, quality=quality, bags=bag_reports, metrics=summary,
                  protocol='Paired object forecasts; identical causal observations/maps; 5 s warmup; baseline history eligibility shared by both modes; all 60 future points required; future first-seen tracker positions, not annotated ground truth; top-1 argmax score; miss FDE > 2 m; independent minADE/minFDE across six modes. Pedestrian velocity headings on, parking off.')
    (a.output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    report = ['# History selection accuracy at 6 seconds', '', result['protocol'], '',
              'Moving cars/trucks: at least 1 m displacement over the preceding 1 s, using baseline observed history. All cohorts use identical reference targets and forecast pairs.', '',
              '| Scope | Cohort | Mode | Forecasts | Top-1 ADE (m) | Top-1 FDE (m) | Miss rate | minADE (m) | minFDE (m) | Best-mode miss rate |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        report.append(f"| {r['scope']} | {r['cohort']} | {r['mode']} | {r['forecasts']} | {r['ade_m']:.4f} | {r['fde_m']:.4f} | {100*r['miss']:.2f}% | {r['min_ade_m']:.4f} | {r['min_fde_m']:.4f} | {100*r['best_miss']:.2f}% |")
    report += ['', 'Pooled rows weight each eligible object forecast equally. Nearby forecast origins overlap, so sample counts are not independent journeys. These bags are a development comparison, not an untouched deployment test set.', '',
               'The direct-selection implementation is unchanged, including its availability-mask differences. No checkpoint was trained or modified.', '']
    (a.output/'report.md').write_text('\n'.join(report))


if __name__ == '__main__':
    main()
