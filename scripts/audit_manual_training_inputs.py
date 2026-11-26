#!/usr/bin/env python3
"""Audit default training inputs with explicit per-bag feature-check schedules."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.project_paths import PROJECT_ROOT,project_path
from training.data.bag_reader import load_config,selected_bags
from training.data.inventory import metadata_report


def validate_schedule(fractions,count):
    if (len(fractions)!=count or any(not math.isfinite(f) or not 0<f<1 for f in fractions)
            or sorted(set(fractions))!=list(fractions)):
        raise ValueError('Feature-check schedule must retain the requested count with distinct increasing fractions inside (0, 1)')
    return fractions


def main():
    spec=importlib.util.spec_from_file_location('manual_reader_audit',PROJECT_ROOT/'scripts/audit_manual_bag_reader.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    if '--help' in sys.argv or '-h' in sys.argv:return audit.main()
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config',type=Path);parser.add_argument('--output')
    parser.add_argument('--bag-pattern',action='append')
    args,_=parser.parse_known_args()
    config=load_config(args.config)
    if args.output:config['output']=args.output
    if args.bag_pattern:config['bag_patterns']=args.bag_pattern
    sampling_path=PROJECT_ROOT/'config/training/manual_audit_sampling.json'
    sampling=json.loads(sampling_path.read_text())
    if sampling['schema_version']!=1:raise ValueError('Unknown audit sampling schema')
    schedules={}
    for entry in selected_bags(config):
        override=sampling['overrides'].get(entry['bag_id'])
        if override:
            fractions=validate_schedule(override['fractions'],config['parity_features_per_bag'])
            metadata=metadata_report(entry)
            schedules[metadata['start_ns']]=(fractions,override['reason'])
    original=audit.RosCallbackParity
    class ScheduledParity(original):
        def __init__(self,config,metadata,helper):
            super().__init__(config,metadata,helper)
            if metadata['start_ns'] in schedules:
                fractions,_=schedules[metadata['start_ns']]
                self.thresholds=[metadata['start_ns']+int(metadata['duration_ns']*f) for f in fractions]
    audit.RosCallbackParity=ScheduledParity
    result=audit.main()
    output=project_path(config['output']);report=json.loads((output/'summary.json').read_text())
    extra={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),sampling_path)}
    for bag in report['bags']:
        if 'source_sha256' not in bag:continue
        bag['source_sha256'].update(extra)
        override=sampling['overrides'].get(bag['bag_id'])
        if override:bag['feature_check_policy']=override
        audit.write_json(output/(bag['bag_id'].replace('/','__')+'.report.json'),bag)
    report['audit_sampling']=dict(path=str(sampling_path),sha256=extra[str(sampling_path.resolve())])
    audit.write_json(output/'summary.json',report)
    return result


if __name__=='__main__':raise SystemExit(main())
