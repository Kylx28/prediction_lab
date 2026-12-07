#!/usr/bin/env python3
"""Combine paired optimization accuracy and live latency reports."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from benchmark_simpl import distribution,read_observations


def csv_rows(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latency',required=True,type=Path)
    p.add_argument('--accuracy',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    live=json.loads((a.latency/'summary.json').read_text())
    accuracy=json.loads((a.accuracy/'summary.json').read_text())
    plan=json.loads((a.latency/'plan.json').read_text())
    manifest=json.loads((a.latency/'manifest.json').read_text())
    assert manifest['environment_preserved'] and live['controls_verified'] and accuracy['checkpoint_unchanged']
    assert manifest['environment']['checkpoint_sha256']==accuracy['checkpoint_sha256']
    assert manifest['environment']['sources']==accuracy['runtime_sources']
    aggregate={mode:dict(seconds=0.,tracking_intervals=0,predictions=0,tracking_cutoffs=0,
        covered_cutoffs=0,nonempty_cutoffs=0,covered_nonempty_cutoffs=0,empty_cutoffs=0,
        latencies=[],stages={},worker_errors=0,status=Counter()) for mode in ('baseline','optimized')}
    per_bag=[];latency_maps={}
    for job in plan['jobs']:
        mode=job['configuration'];group=aggregate[mode]
        directory=a.latency/manifest['jobs'][job['name']]['directory']
        rows=read_observations(directory)
        lo,hi=live['common_windows_ns'][job['bag']]
        inside=lambda r:lo<=r['epoch_ns']<=hi
        tracks=[r for r in rows if r['role']=='tracking' and inside(r)]
        predictions=[r for r in rows if r['role']=='prediction' and r['objects'] and inside(r)]
        arrivals={r['epoch_ns']:r['wall_ns'] for r in rows if r['role']=='tracking'}
        latency=[(r['wall_ns']-arrivals[r['epoch_ns']])/1e6 for r in predictions if r['epoch_ns'] in arrivals]
        latency_maps[job['bag'],job['repetition'],mode]={str(r['epoch_ns']):(r['wall_ns']-arrivals[r['epoch_ns']])/1e6
            for r in predictions if r['epoch_ns'] in arrivals}
        ts={r['epoch_ns'] for r in tracks};nonempty={r['epoch_ns'] for r in tracks if r['objects']}
        ps={r['epoch_ns'] for r in predictions}
        seconds=(tracks[-1]['wall_ns']-tracks[0]['wall_ns'])/1e9
        source=live['runs'][job['name']]
        group['seconds']+=seconds;group['tracking_intervals']+=len(tracks)-1;group['predictions']+=len(predictions)
        group['tracking_cutoffs']+=len(ts);group['covered_cutoffs']+=len(ts&ps)
        group['nonempty_cutoffs']+=len(nonempty);group['covered_nonempty_cutoffs']+=len(nonempty&ps)
        group['empty_cutoffs']+=len(ts-nonempty);group['latencies'].extend(latency)
        group['worker_errors']+=len(source['worker_errors']);group['status'].update(source['worker_status'])
        for stage,stats in source['stages'].items():
            if stats is None:continue
            g=group['stages'].setdefault(stage,dict(total=0.,n=0));g['total']+=stats['mean']*stats['n'];g['n']+=stats['n']
        row=dict(bag=Path(job['bag']).stem,configuration=mode,tracking_hz=source['tracking_hz'],output_hz=source['output_hz'],
            mean_latency_ms=distribution(latency)['mean'],p95_latency_ms=distribution(latency)['p95'],
            coverage_percent=100*len(ts&ps)/len(ts),nonempty_coverage_percent=100*len(nonempty&ps)/len(nonempty) if nonempty else None,
            empty_tracking_cutoffs=len(ts-nonempty),worker_errors=len(source['worker_errors']),
            preprocess_ms=source['stages']['preprocess_ms']['mean'],serialization_ms=source['stages']['serialization_ms']['mean'])
        per_bag.append(row)
    pooled=[]
    for mode,g in aggregate.items():
        d=distribution(g['latencies'])
        pooled.append(dict(configuration=mode,tracking_hz=g['tracking_intervals']/g['seconds'],
            output_hz=g['predictions']/g['seconds'],mean_latency_ms=d['mean'],p95_latency_ms=d['p95'],
            within_50ms_percent=100*sum(0<=x<=50 for x in g['latencies'])/len(g['latencies']),
            coverage_percent=100*g['covered_cutoffs']/g['tracking_cutoffs'],
            nonempty_coverage_percent=100*g['covered_nonempty_cutoffs']/g['nonempty_cutoffs'],
            empty_tracking_cutoffs=g['empty_cutoffs'],worker_errors=g['worker_errors'],
            **{k:v['total']/v['n'] for k,v in g['stages'].items()}))
    csv_rows(a.output/'latency_by_bag.csv',per_bag);csv_rows(a.output/'latency_pooled.csv',pooled)
    csv_rows(a.output/'accuracy_summary.csv',accuracy['metrics'])
    matched=[]
    for pair in csv.DictReader((a.latency/'matched_jobs.csv').open()):
        key=pair['bag'],int(pair['repetition'])
        left=latency_maps[key+('baseline',)];right=latency_maps[key+('optimized',)]
        if pair['epoch_ns'] not in left or pair['epoch_ns'] not in right:continue
        matched.append(dict(bag=pair['bag'],epoch_ns=pair['epoch_ns'],baseline_latency_ms=left[pair['epoch_ns']],
                            optimized_latency_ms=right[pair['epoch_ns']]))
    if matched:csv_rows(a.output/'matched_latency.csv',matched)
    matched_stats={m:distribution([r[m+'_latency_ms'] for r in matched]) for m in ('baseline','optimized')}
    result=dict(accuracy=accuracy['metrics'],latency=pooled,latency_by_bag=per_bag,
        accuracy_bags=accuracy['bags'],checkpoint_sha256=accuracy['checkpoint_sha256'],runtime_sources_match=True,
        worker_status={m:dict(g['status']) for m,g in aggregate.items()},
        latency_method='Full 1x ROS replays. One run per condition per bag, alternating order. Common warm source-time windows. '
            'Pooled output Hz = total received nonempty arrays / summed tracking wall-time exposure. '
            'Tracking Hz = summed tracking inter-arrival intervals / summed exposure. Latencies and p95 pool received forecast samples; '
            'stage means pool successful warm worker jobs. Nonempty coverage excludes empty tracked-object arrays but does not independently remove unsupported classes.',
        accuracy_method=accuracy['protocol'],matched_latency=matched_stats)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Finetuned SIMPL optimization comparison: manual-driving bags 48–55','',
        'Baseline: interpolation, full buffered histories, all-mode output construction/publication. '
        'Optimized: direct history selection (1 ms), inactive-history skipping, direct stationary construction, top-1 publication. '
        'Both use the same epoch-19 finetuned model, pedestrian velocity headings, parking filter, map cache and 256-lane budget. '
        'The neural network still computes all six modes in both conditions. Detailed preprocessing profiling is disabled.','',
        '## Accuracy at 6 seconds','',
        '| Cohort | Configuration | Paired forecasts | Top-1 ADE (m) | Top-1 FDE (m) | Miss rate (>2 m) |',
        '|---|---|---:|---:|---:|---:|']
    for r in accuracy['metrics']:
        if r['scope']=='all' and not r['cohort'].startswith('class:'):
            lines.append(f"| {r['cohort']} | {r['configuration']} | {r['forecasts']} | {r['ade_m']:.4f} | {r['fde_m']:.4f} | {100*r['miss']:.2f}% |")
    lines+=['','Accuracy uses matched fixed scenes, shared baseline-history quality eligibility and complete 60-point future tracking. '
        'Forecast origins are approximately 0.5 seconds apart and within the live warm windows. '
        'Only the published top-1 after parking is scored; no minADE/minFDE oracle comparison. '
        'Future tracker positions are pseudo-ground truth, not manual annotations. '
        'Moving vehicles are cars/trucks with at least 1 m displacement over the preceding 1 s.','',
        '## Latency and coverage','',result['latency_method'],'',
        '| Configuration | Input Hz | Output Hz | Mean latency (ms) | Pooled p95 (ms) | Within 50 ms | Coverage, all cutoffs | Coverage, nonempty cutoffs |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in pooled:
        lines.append(f"| {r['configuration']} | {r['tracking_hz']:.2f} | {r['output_hz']:.2f} | {r['mean_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} | {r['within_50ms_percent']:.2f}% | {r['coverage_percent']:.2f}% | {r['nonempty_coverage_percent']:.2f}% |")
    if matched:
        lines+=['',f"On {len(matched)} workload-matched published cutoffs, mean receipt latency was "
                f"{matched_stats['baseline']['mean']:.2f} ms baseline versus {matched_stats['optimized']['mean']:.2f} ms optimized. "
                'Matching also requires the same map epoch, actor/lane token counts and published/stationary IDs. '
                'This checks comparable successful workloads separately from the all-output latency distributions.']
    lines+=['','Empty tracking arrays correctly produce no trajectories. Coverage over nonempty inputs is provided to distinguish '
        'those scenes from missed forecasts. The within-50-ms percentage is among received forecasts, not all tracking cutoffs.','',
        '## Results by bag','',
        '| Bag | Paired forecasts | ADE baseline / optimized (m) | FDE baseline / optimized (m) | Output baseline / optimized (Hz) | Mean latency baseline / optimized (ms) |',
        '|---|---:|---:|---:|---:|---:|']
    for bag in sorted({r['bag'] for r in per_bag}):
        aa={r['configuration']:r for r in accuracy['metrics'] if r['scope']==bag and r['cohort']=='all'}
        ll={r['configuration']:r for r in per_bag if r['bag']==bag}
        x,y=aa['baseline'],aa['optimized'];u,v=ll['baseline'],ll['optimized']
        lines.append(f"| {bag} | {x['forecasts']} | {x['ade_m']:.4f} / {y['ade_m']:.4f} | {x['fde_m']:.4f} / {y['fde_m']:.4f} | {u['output_hz']:.2f} / {v['output_hz']:.2f} | {u['mean_latency_ms']:.2f} / {v['mean_latency_ms']:.2f} |")
    lines+=['','Overlapping forecast windows are correlated. Eight paired bags with one replay per condition provide a useful '
        'comparison, not a formal confidence interval or a worst-case latency guarantee. '
        'Live asynchronous input receipt can differ; accuracy uses deterministic fixed captures to isolate processing changes. '
        'Latencies measure actual tracking-to-prediction receipt, not offline inference timing. No training was performed.',
        '',f"Unexpected warm worker events: {sum(r['worker_errors'] for r in pooled)}. Detailed statuses and exclusions are retained in JSON. "
        'Model/runtime hashes were verified unchanged and matched between accuracy and latency experiments.','']
    (a.output/'report.md').write_text('\n'.join(lines))
    print((a.output/'report.md').read_text())


if __name__=='__main__':main()
