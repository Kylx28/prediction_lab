"""Prepare supervised scenes from audited manual bags, without loading weights."""
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from benchmark.project_paths import PROJECT_ROOT, project_path
from .bag_reader import OfflineBagReader,load_config,selected_bags,ros_modules
from .reader_audit import upstream_helpers
from .scene_dataset import SceneWriter,file_hash,validate_shards,write_json
from .splits import assign_bags,sampling_weights,split_readiness,validate_membership
from .targets import ReferenceIndex,build_scene,digest


def load_scene_config(path=None):
    path=Path(path or PROJECT_ROOT/'config/training/manual_scenes.json')
    config=json.loads(path.read_text());q=config['quality']
    if config.get('schema_version')!=1:raise ValueError('Unsupported scene config')
    if type(config['scenes_per_shard']) is not int or config['scenes_per_shard']<1:raise ValueError('Invalid shard size')
    if type(q['future_steps']) is not int or type(q['dt_ns']) is not int or q['future_steps']!=60 or q['dt_ns']!=100_000_000:
        raise ValueError('Original SIMPL requires 60 future steps at 0.1s')
    for key in ('max_gap_ns','timestamp_tolerance_ns','min_history_steps','min_future_steps'):
        if type(q[key]) is not int or q[key]<(0 if key=='timestamp_tolerance_ns' else 1):raise ValueError(f'Invalid {key}')
    if not 1<=q['min_future_steps']<=60 or not 1<=q['min_history_steps']<=50:raise ValueError('Invalid observation counts')
    for key in ('jump_floor_m','motion_window_s','motion_min_displacement_m'):
        if not math.isfinite(q[key]) or q[key]<=0:raise ValueError(f'Invalid {key}')
    if any(not math.isfinite(v) or v<=0 for v in q['max_speed_mps'].values()):raise ValueError('Invalid speed bounds')
    for key in ('require_full_future','reject_history_crossing_break'):
        if type(q[key]) is not bool:raise ValueError(f'{key} must be boolean')
    if config['validate_native_features'] is not True:raise ValueError('Native feature validation is required for this dataset version')
    if config['sampling']!={'policy':'equal_class_motion_then_encounter','moving_only':False}:
        raise ValueError('This stage retains moving, stationary and unknown-motion targets')
    return config


def verify_audit(config,reader_config,entries):
    path=project_path(config['reader_audit']);audit=json.loads(path.read_text())
    if audit['status']!='passed':raise ValueError('A passing reader audit is required')
    for key,value in reader_config.items():
        if key not in {'output','bag_patterns','parity_features_per_bag'} and audit['config'].get(key)!=value:
            raise ValueError(f'Reader settings differ from audited inputs: {key}')
    audited={bag['bag_id']:bag for bag in audit['bags']}
    for entry in entries:
        bag=audited.get(entry['bag_id'])
        if not bag or bag['status']!='passed':raise ValueError(f'Bag has no passing audit: {entry["bag_id"]}')
        for source,expected in bag['source_sha256'].items():
            if file_hash(source)!=expected:raise ValueError(f'Audited reader source changed: {source}')
        expected_files={str(Path(f['path']).resolve()):f['sha256'] for f in bag['source_files']}
        if set(expected_files)!=set(str(Path(f).resolve()) for f in entry['files']):raise ValueError('Bag file membership changed')
        for source,expected in expected_files.items():
            if file_hash(source)!=expected:raise ValueError(f'Audited bag changed: {source}')
        if file_hash(bag['label_observations_path'])!=bag['labels_sha256']:raise ValueError('Audited label stream changed')
    return audit,audited,file_hash(path)


def target_displacement(actor):
    points=[p for p,valid in zip(actor['xy_m'],actor['valid']) if valid]
    return math.dist(points[0],points[-1]) if len(points)>1 else 0.


def preview(scene,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    targets=[a for a in scene['targets']['actors'] if a['train_mask']]
    chosen=max(targets,key=target_displacement)
    actor=next(a for a in scene['input']['actors'] if a['track_id']==chosen['track_id'])
    history=[s for s in actor['states'] if s is not None]
    future=[p for p,valid in zip(chosen['xy_m'],chosen['valid']) if valid]
    xs=[s['x'] for s in history]+[p[0] for p in future]
    ys=[s['y'] for s in history]+[p[1] for p in future]
    fig,ax=plt.subplots(figsize=(9,6))
    for lane in scene['input']['map_geometry']['lane_segments'].values():
        for side in ('left_lane_boundary','right_lane_boundary'):
            points=lane[side];ax.plot([p['x'] for p in points],[p['y'] for p in points],color='lightgray',linewidth=.8)
    ax.plot([s['x'] for s in history],[s['y'] for s in history],'-o',markersize=2,label='Observed history',color='tab:blue')
    ax.plot([p[0] for p in future],[p[1] for p in future],'-o',markersize=2,label='Future tracker pseudo-label',color='tab:green')
    ax.scatter([history[-1]['x']],[history[-1]['y']],color='black',s=25,label='Forecast cutoff',zorder=5)
    ax.set(xlim=(min(xs)-10,max(xs)+10),ylim=(min(ys)-10,max(ys)+10),xlabel='odom x (m)',ylabel='odom y (m)')
    ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2)
    ax.set_title(f"Manual bag scene | {chosen['class_id']} {chosen['track_id']} | {chosen['quality']['motion_bucket']}")
    fig.legend(loc='lower center',bbox_to_anchor=(.5,.025),ncol=3,frameon=False)
    fig.suptitle('Diagnostic example selected by target displacement; no model prediction',fontsize=10)
    fig.tight_layout(rect=(0,.1,1,.95));fig.savefig(path,dpi=140);plt.close(fig)


def prepare_dataset(config,progress=print):
    reader_config=load_config(project_path(config['reader_config']))
    entries=selected_bags(reader_config)
    plan=json.loads(project_path(config['split_plan']).read_text())
    assignments=assign_bags([e['bag_id'] for e in entries],plan)
    output=project_path(config['output'])
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new empty dataset output; datasets are immutable')
    audit,audited,audit_hash=verify_audit(config,reader_config,entries)
    helper,upstream=upstream_helpers();modules=ros_modules(reader_config)
    writer=SceneWriter(output,config['scenes_per_shard'])
    stats=Counter();rejections=Counter();sampling=[];membership=[];bag_reports=[];previews={}
    try:
        for i,entry in enumerate(entries,1):
            bag_id=entry['bag_id'];progress(f'[{i}/{len(entries)}] Preparing {bag_id}')
            with Path(audited[bag_id]['label_observations_path']).open() as stream:
                rows=[json.loads(line) for line in stream]
            if any(r['bag_id']!=bag_id for r in rows):raise ValueError('Label stream contains another bag')
            index=ReferenceIndex(rows,config['quality'],reader_config['working_frame']);del rows
            reader=OfflineBagReader(entry,reader_config)
            native=modules['preprocessing'].NativePreprocessor(helper,max_scene_tokens=reader_config['max_scene_tokens'])
            before=stats.copy();bag_rejections=Counter()
            for frame in reader.frames():
                stats['cutoffs']+=1
                if frame.status!='ready':
                    rejections['input_not_ready:'+frame.reason]+=1;continue
                try:features=native.prepare(frame.payload)
                except modules['preprocessing'].InputNotReady as error:
                    rejections['native_features_not_ready:'+str(error)]+=1;continue
                scene=build_scene(frame,index,config['quality'],features.actor_track_ids)
                scene.update(assignments[bag_id])
                scene['feature_contract']=dict(actor_track_ids=features.actor_track_ids,
                    actor_shape=list(features.batch['ACTORS'].shape),lane_shape=list(features.batch['LANES'].shape))
                eligible=[a for a in scene['targets']['actors'] if a['train_mask']]
                for actor in scene['targets']['actors']:
                    for reason in actor['reasons']:bag_rejections[reason]+=1
                if not eligible:stats['scenes_without_supervised_targets']+=1;continue
                stats['scenes']+=1;stats['eligible_actor_windows']+=len(eligible)
                stats['split:'+scene['split']]+=1
                for actor in eligible:
                    bucket=actor['class_id']+'/'+actor['quality']['motion_bucket']
                    stats['targets:'+bucket]+=1
                    sampling.append(dict(sample_id=scene['scene_id']+':'+actor['track_id'],split=scene['split'],
                        class_id=actor['class_id'],motion_bucket=actor['quality']['motion_bucket'],encounter_id=actor['encounter_id']))
                membership.append(dict(bag_id=bag_id,session_group=scene['session_group'],split=scene['split'],
                    history_start_ns=frame.epoch_ns-4_900_000_000,future_end_ns=frame.epoch_ns+6_000_000_000))
                score=max(target_displacement(a) for a in eligible)
                if bag_id not in previews or score>previews[bag_id][0]:
                    # Store a detached copy before map deduplication modifies serialization.
                    from copy import deepcopy
                    previews[bag_id]=(score,deepcopy(scene))
                writer.add(scene)
            provenance=reader.provenance()
            expected={f['sha256'] for f in audited[bag_id]['source_files']}
            if {f['sha256'] for f in provenance['source_files']}!=expected:raise ValueError('Source changed during extraction')
            bag_reports.append(dict(bag_id=bag_id,assignment=assignments[bag_id],counts=dict(stats-before),
                target_rejections=dict(bag_rejections),reference_diagnostics=dict(index.diagnostics),reader=provenance))
            progress(f"  {stats['scenes']-before['scenes']} scenes; {stats['eligible_actor_windows']-before['eligible_actor_windows']} eligible actor windows")
        writer.flush()
        if not stats['scenes']:raise ValueError('No supervised scenes survived quality checks')
        checks=validate_membership(membership,assignments,plan)
        weights=sampling_weights(sampling)
        write_json(output/'sampling.json',dict(policy=config['sampling']['policy'],weights=weights,
                   note='Train-only class/motion then encounter weights, mean one; evaluation/unassigned weights stay one'))
        sources=[Path(__file__),Path(__file__).with_name('targets.py'),Path(__file__).with_name('splits.py'),
                 Path(__file__).with_name('scene_dataset.py'),PROJECT_ROOT/'scripts/prepare_manual_scenes.py']
        source_hashes={str(path.resolve()):file_hash(path) for path in sources}
        readiness=split_readiness(plan,{s:stats['split:'+s] for s in ('train','val','test','unassigned')})
        manifest=dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),config=config,
            reader_config=reader_config,reader_audit_sha256=audit_hash,upstream_commit=upstream['commit'],
            code_sha256=source_hashes,split_plan=plan,bag_assignments=assignments,split_checks=checks,
            counts=dict(stats),input_rejections=dict(rejections),bags=bag_reports,shards=writer.shards,
            maps=writer.maps,sampling_sha256=file_hash(output/'sampling.json'),**readiness,
            label_reference='future tracker positions in working frame; noisy pseudo-ground truth',
            target_policy='Independent quality segments, no endpoint hold/extrapolation; masks remain explicit',
            inference_run=False,weights_loaded=False)
        manifest['dataset_id']=digest(dict(config=config,reader_audit_sha256=audit_hash,split_plan=plan,code=source_hashes))
        for bag_id,(_,scene) in previews.items():preview(scene,output/(bag_id.replace('/','__')+'.preview.png'))
        # Read every saved scene, restoring deduplicated maps and checking hashes.
        restored=validate_shards(output,manifest)
        if restored!=stats['scenes']:raise AssertionError('Saved scene roundtrip count differs')
        validation=dict(status='passed',scenes_roundtripped=restored,
            exact_input_digest_checks=restored,previews=len(previews),training_ready=readiness['training_ready'])
        write_json(output/'validation.json',validation)
        manifest['preparation_validation']=validation
        manifest['manifest_sha256']=digest(manifest)
        write_json(output/'manifest.json',manifest)
        return manifest
    except BaseException:
        # An incomplete directory is deliberately not resumable or silently overwritten.
        write_json(output/'FAILED.json',dict(status='incomplete',note='Use a new output directory after resolving the failure'))
        raise
