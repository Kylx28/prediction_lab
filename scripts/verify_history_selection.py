#!/usr/bin/env python3
"""Compare history modes on identical causal bag captures; no live scheduling effects."""
import argparse
from collections import Counter
from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stats(values):
    import numpy as np
    a = np.asarray(values, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), p50=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max())) if len(a) else None


def sha(path):
    return hashlib.file_digest(Path(path).open('rb'), 'sha256').hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bags', nargs='+', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--reader-config', type=Path, default=ROOT/'config/training/dufferin_10_12_reader.json')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--stride', type=float, default=.5)
    p.add_argument('--tolerance', type=float, default=.001)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.stride <= 0:
        p.error('stride must be positive')
    a.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from training.data.bag_reader import BagEvents, CausalProcessor, load_config
    config = load_config(a.reader_config)
    config['origin_stride_ns'] = round(a.stride*1e9)
    # Resolve the checked runtime before importing it.
    from training.data.bag_reader import ros_modules
    ros_modules(config)
    from simpl_original.history import HistoryConfig, resample_capture
    from simpl_original.preprocessing import NativePreprocessor, build_payload, InputNotReady
    from simpl_original.velocity_heading import PedestrianHeadingHistory, apply_pedestrian_headings
    from simpl_original.model_loader import ModelConfig, load_predictor
    from simpl_original.inference import NativeInference
    HistoryConfig(sampling_mode='direct', direct_selection_tolerance_ns=round(a.tolerance*1e9))
    before = sha(a.checkpoint)
    predictor = load_predictor(ModelConfig(checkpoint_path=str(a.checkpoint.resolve()), device=a.device))
    engine = NativeInference(predictor)
    results = []
    for bag in a.bags:
        bag = bag.resolve()
        entry = dict(uri=str(bag), files=[str(bag)], metadata=None, storage_id='mcap', bag_id=bag.stem)
        processor = CausalProcessor(bag.stem, config)
        headings = PedestrianHeadingHistory()
        preprocessors = {m: NativePreprocessor(predictor, max_scene_tokens=512, max_lane_tokens=256)
                         for m in ('interpolate', 'direct')}
        rows, errors, sampling = [], Counter(), {m: Counter() for m in preprocessors}
        counts = Counter()
        waypoint, endpoint, prob, topwaypoint, topendpoint = [], [], [], [], []
        repeat_xy, repeat_prob, input_xy = [], [], []
        first = None
        for event in BagEvents(entry, config):
            frame, _ = processor.consume(event)
            # Match the node's heading updates on every tracking callback, not only selected scenes.
            if event.role != 'tracking':
                continue
            heading_capture = headings.capture(processor.store)
            if frame is None:
                continue
            first = frame.epoch_ns if first is None else first
            if frame.epoch_ns-first < 5_000_000_000:
                counts['warmup_scenes'] += 1
                continue
            capture = processor.store.capture(config['working_frame'])
            prepared, snapshots = {}, {}
            for mode in preprocessors:
                try:
                    cfg = replace(capture['raw_history']['config'], sampling_mode=mode,
                                  direct_selection_tolerance_ns=round(a.tolerance*1e9))
                    detached = dict(capture, raw_history=dict(capture['raw_history'], config=cfg))
                    snapshot = resample_capture(detached, preprocessing_optimizations=True)
                    payload = build_payload(snapshot, frame.active_map, predict_all_supported_tracks=True)
                    apply_pedestrian_headings(payload, dict(heading_capture, config=cfg))
                    prepared[mode] = preprocessors[mode].prepare(payload)
                    snapshots[mode] = snapshot
                    for actor in [*snapshot['actors'], snapshot['ego']]:
                        sampling[mode].update(actor['sampling'])
                except InputNotReady as error:
                    errors[mode+': '+str(error)] += 1
            if len(prepared) != 2:
                counts['unpaired_scenes'] += 1
                continue
            left, right = (prepared[m] for m in ('interpolate', 'direct'))
            counts['paired_scenes'] += 1
            counts['actor_id_mismatch_scenes'] += left.actor_track_ids != right.actor_track_ids
            counts['lane_count_mismatch_scenes'] += left.batch['LANES'].shape != right.batch['LANES'].shape
            ls = {v['track_id']: v for v in [*snapshots['interpolate']['actors'], snapshots['interpolate']['ego']]}
            rs = {v['track_id']: v for v in [*snapshots['direct']['actors'], snapshots['direct']['ego']]}
            for key in ls.keys() & rs.keys():
                for x, y in zip(ls[key]['states'], rs[key]['states']):
                    counts['availability_mismatches'] += (x is None) != (y is None)
                    if x is not None and y is not None:
                        input_xy.append(np.hypot(x['x']-y['x'], x['y']-y['y']))
            f, g = engine.infer(left), engine.infer(right)
            if counts['paired_scenes'] % 20 == 1:
                h = engine.infer(left)
                repeat_xy.extend(np.linalg.norm(f.xy_m-h.xy_m, axis=-1).ravel().tolist())
                repeat_prob.extend(np.abs(f.probabilities-h.probabilities).ravel().tolist())
            ri = {key: i for i, key in enumerate(g.actor_track_ids)}
            for i, key in enumerate(f.actor_track_ids):
                if key == 'AV' or key not in ri:
                    continue
                j = ri[key]
                distance = np.linalg.norm(f.xy_m[i]-g.xy_m[j], axis=-1)
                score_delta = np.abs(f.probabilities[i]-g.probabilities[j])
                ti, tj = int(f.probabilities[i].argmax()), int(g.probabilities[j].argmax())
                td = np.linalg.norm(f.xy_m[i, ti]-g.xy_m[j, tj], axis=-1)
                order = np.sort(f.probabilities[i])
                row = dict(bag=bag.stem, epoch_ns=frame.epoch_ns, track_id=key,
                           class_id=ls[key]['class_id'], mode_waypoint_mean_m=float(distance.mean()),
                           mode_waypoint_max_m=float(distance.max()), mode_endpoint_max_m=float(distance[:, -1].max()),
                           score_max_abs_delta=float(score_delta.max()), top1_mode_interpolate=ti,
                           top1_mode_direct=tj, top1_changed=ti != tj,
                           top1_score_margin=float(order[-1]-order[-2]),
                           top1_mean_separation_m=float(td.mean()), top1_endpoint_separation_m=float(td[-1]))
                rows.append(row)
                waypoint.extend(distance.ravel().tolist()); endpoint.extend(distance[:, -1].tolist())
                prob.extend(score_delta.tolist()); topwaypoint.extend(td.tolist()); topendpoint.append(float(td[-1]))
            if counts['paired_scenes'] % 25 == 0:
                print(f'{bag.stem}: {counts["paired_scenes"]} paired scenes', flush=True)
        if not rows:
            raise RuntimeError('No compared forecasts: '+str(bag))
        with (a.output/(bag.stem+'_forecasts.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        result = dict(bag=str(bag), counts=dict(counts), errors=dict(errors), sampling={k:dict(v) for k,v in sampling.items()},
                      object_forecasts=len(rows), all_modes_waypoint_separation_m=stats(waypoint),
                      all_modes_endpoint_separation_m=stats(endpoint), probability_absolute_difference=stats(prob),
                      top1_waypoint_separation_m=stats(topwaypoint), top1_endpoint_separation_m=stats(topendpoint),
                      top1_changes=sum(r['top1_changed'] for r in rows),
                      top1_change_percent=100*sum(r['top1_changed'] for r in rows)/len(rows),
                      input_position_separation_m=stats(input_xy), repeated_input_waypoint_separation_m=stats(repeat_xy),
                      repeated_input_probability_difference=stats(repeat_prob),
                      worst_top1_forecasts=sorted(rows, key=lambda r:r['top1_endpoint_separation_m'], reverse=True)[:10])
        results.append(result)
        (a.output/(bag.stem+'_summary.json')).write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ('bag','object_forecasts','top1_change_percent','top1_endpoint_separation_m')}, indent=2), flush=True)
    after = sha(a.checkpoint)
    assert before == after, 'Checkpoint changed during verification'
    summary = dict(checkpoint=str(a.checkpoint.resolve()), checkpoint_sha256=before, checkpoint_unchanged=True,
                   stride_s=a.stride, tolerance_s=a.tolerance, device=a.device,
                   method='Identical causal observations/maps; 5 s warmup; all six raw modes; pedestrian velocity headings enabled; parking disabled. Differences are agreement measurements, not errors against ground truth.',
                   bags=results)
    (a.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    lines = ['# History selection prediction agreement', '', summary['method'], '',
             '| Bag | Scenes | Object forecasts | Mean waypoint difference, all modes (m) | P95 waypoint difference (m) | Max waypoint difference (m) | Top-1 changes | P95 top-1 endpoint difference (m) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        d = r['all_modes_waypoint_separation_m']
        lines.append(f"| {Path(r['bag']).stem} | {r['counts']['paired_scenes']} | {r['object_forecasts']} | {d['mean']:.6g} | {d['p95']:.6g} | {d['maximum']:.6g} | {r['top1_changes']} ({r['top1_change_percent']:.3f}%) | {r['top1_endpoint_separation_m']['p95']:.6g} |")
    lines += ['', 'All-mode comparisons retain native mode indices; top-1 comparisons independently select each mode. '
              'Ego is context only and excluded from forecast metrics. No parking overrides or top-1 output filtering. '
              'Same-input repeat measurements are provided in summary.json. This is an offline agreement test, not a latency benchmark.',
              '', f'Checkpoint SHA-256: `{before}`; unchanged after verification.', '']
    (a.output/'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
