"""Render top-down MP4 comparisons of Artemis bag forecasts and future tracker paths."""
import argparse
from bisect import bisect_right
from collections import Counter
from copy import deepcopy
import gzip
import json
import math
import os
import tempfile
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from benchmark.project_paths import PROJECT_ROOT
from .bag_style import create_scene


def resolve_bag(value,root=None):
    root=Path(root or PROJECT_ROOT.parent/'data/rosbags/2026-10-28_manual_driving_full')
    path=root/f'2026-10-28_manual_driving_{int(value)}.mcap' if str(value).isdigit() else Path(value).expanduser()
    path=path.resolve(strict=True)
    if path.is_file():
        if path.suffix not in ('.mcap','.db3'):raise ValueError('Expected an MCAP, DB3, or rosbag directory')
        return dict(uri=str(path),files=[str(path)],metadata=None,storage_id='mcap' if path.suffix=='.mcap' else 'sqlite3',bag_id=path.stem)
    from training.data.inventory import discover_bags
    entries=discover_bags(path)
    if len(entries)!=1:raise ValueError('Bag directory is ambiguous; select a single MCAP or metadata-managed bag')
    return entries[0]


def reference_paths(frame,index,quality,horizon):
    output={}
    for actor in frame['actors']:
        key=(frame['bag_id'],frame['reset_index'],actor['track_id'],actor['generation_start_ns'])
        segment=index.segment_at(key,frame['epoch_ns'])
        if segment is None or segment.rows[0]['class_id']!=actor['class_id']:continue
        output[actor['track_id']]=[segment.at(frame['epoch_ns']+round(t*1e9),quality['timestamp_tolerance_ns'])[0]
                                  for t in np.arange(round(horizon*10)+1)*.1]
    return output


def detach_frame(frame,relative_s):
    snapshot=frame.snapshot
    actors=[]
    for actor in snapshot['actors']:
        if not actor['active_at_cutoff'] or actor['states'][-1] is None:continue
        actors.append(dict(track_id=actor['track_id'],class_id=actor['class_id'],size=actor['size'],
            current=actor['states'][-1],history=actor['states'],generation_start_ns=actor['generation_start_ns']))
    ego=snapshot['ego']['states'][-1]
    geometry=frame.active_map['geometry'] if frame.active_map else dict(lane_segments={})
    return dict(epoch_ns=frame.epoch_ns,relative_s=relative_s,bag_id=frame.bag_id,reset_index=frame.reset_index,
        actors=actors,ego=ego,lanes=geometry['lane_segments'],crossings=geometry.get('pedestrian_crossings',{}),predictions={},errors={},reference={},status=frame.status,
        map_metadata=frame.active_map.get('metadata') if frame.active_map else None)


def recorded_forecasts(message, processor):
    """Decode published trajectories, retaining their step size and mode order."""
    ros = processor.modules['ros_history']
    epoch = ros.stamp_ns(message.header.stamp)
    if not message.objects:
        return epoch, {}

    source = message.header.frame_id
    target = processor.config['working_frame']
    translation, rotation = processor.adapter._transform(source, epoch, {})
    if source != target:
        rotation = ros.normalized(rotation)

    output = {}
    for actor in message.objects:
        candidates = []
        for trajectory in actor.trajectories:
            probability, dt = float(trajectory.probability), float(trajectory.dt)
            if not (0 <= probability <= 1 and math.isfinite(dt) and dt > 0):
                continue
            points = [(float(state.x), float(state.y)) for state in trajectory.states]
            if len(points) < 2 or not all(math.isfinite(v) for point in points for v in point):
                continue
            if source != target:
                z = actor.center.position.z
                if not math.isfinite(z):
                    continue
                points = [tuple(v + d for v, d in zip(ros.rotate((x, y, z), rotation), translation))[:2]
                          for x, y in points]
            candidates.append(dict(probability=probability, xy_m=[list(point) for point in points],
                                   dt_s=dt, start_s=0.))
        if candidates:
            output[str(actor.track_id)] = candidates
    return epoch, output


def recorded_frames(frames, forecasts, sample_hz):
    """Prefer actual forecast cutoffs and retain tracking through prediction gaps."""
    displayed = []
    last_forecast = -math.inf
    for index, frame in enumerate(frames):
        time_s = frame['relative_s']
        if frame.get('display_only'):
            displayed.append(frame)
        elif frame['epoch_ns'] in forecasts:
            published = forecasts[frame['epoch_ns']]
            frame['predictions']['recorded'] = {actor['track_id']: published[actor['track_id']]
                for actor in frame['actors'] if actor['track_id'] in published}
            displayed.append(frame)
            last_forecast = time_s
        elif (not displayed or index == len(frames)-1 or
              (time_s-last_forecast >= max(.25, 2.5/sample_hz) and
               time_s-displayed[-1]['relative_s'] >= 1/sample_hz-1e-9)):
            displayed.append(frame)
    return displayed


def collect(args):
    from training.data.bag_reader import load_config,BagEvents,CausalProcessor,ros_modules
    from training.data.targets import ReferenceIndex
    prediction_topic = getattr(args, 'prediction_topic', None)
    config=load_config(args.reader_config)
    config['origin_stride_ns']=1 if prediction_topic else round(1e9/args.sample_hz)
    if args.track_id is not None:config['target_track_id']=int(args.track_id)
    for role in ('tracking','odometry','map'):
        value=getattr(args,role+'_topic')
        if value:config['topics'][role]=value
    if args.working_frame:config['working_frame']=args.working_frame
    print(f'Finding bag {args.bag}', flush=True)
    entry=resolve_bag(args.bag,args.bag_root)
    models={}
    try:
        if prediction_topic:
            from tf2_ros import TransformException
            print(f'Preparing the Artemis reader for {prediction_topic}', flush=True)
            processor = CausalProcessor(entry['bag_id'], config, prepare_model_input=False)
            events = BagEvents(entry, config, prediction_topic=prediction_topic,
                               progress=lambda message: print(message, flush=True))
        else:
            from .bag_models import create_model
            modules=ros_modules(config)
            for spec in args.model or ['original']:
                name=spec.partition('=')[0]
                if name in models:raise ValueError(f'Model {name} was selected twice')
                print(f'Loading {spec}',flush=True)
                name,model=create_model(spec,args.device,modules,config['max_scene_tokens'])
                models[name]=model
            processor=CausalProcessor(entry['bag_id'],config)
            events = BagEvents(entry, config)
        frames=[];labels=[];origin=None;previous=None;lookahead=None;errors=Counter();predicted=Counter()
        forecasts = {}
        clip_end = None if args.duration is None else args.start + args.duration
        span = f'from {args.start:g} s through the end' if clip_end is None else f'from {args.start:g} to {clip_end:g} s'
        print(f'Reading {entry["uri"]} {span}', flush=True)
        next_update = time.monotonic()+5
        for event in events:
            if prediction_topic and time.monotonic() >= next_update:
                epoch = processor.store.epoch_ns
                position = 'waiting for tracking' if origin is None else f'tracking at {(epoch-origin)/1e9:.1f} s'
                print(f'Scanned {event.index+1:,} selected messages, {position}, '
                      f'{len(frames):,} prepared frames', flush=True)
                next_update = time.monotonic()+5
            if event.role == 'prediction':
                try:
                    epoch, paths = recorded_forecasts(event.message, processor)
                except (ValueError, TransformException) as error:
                    errors['recorded: '+str(error)] += 1
                    continue
                if origin is None or (args.start <= (epoch-origin)/1e9 and
                                      (clip_end is None or (epoch-origin)/1e9 <= clip_end)):
                    forecasts[epoch] = paths
                continue
            frame,new_labels=processor.consume(event)
            labels.extend(new_labels)
            if event.role=='tracking' and origin is None:origin=processor.store.epoch_ns
            if origin is None:continue
            elapsed=(processor.store.epoch_ns-origin)/1e9
            if clip_end is not None and elapsed>clip_end+args.horizon+1:break
            if frame is None:continue
            if elapsed<args.start-1e-9:
                previous=frame
                continue
            if clip_end is not None and elapsed>clip_end+1e-9:
                if lookahead is None:
                    lookahead=detach_frame(frame,elapsed)
                    lookahead['display_only']=True
                continue
            if frame.reset_index:raise ValueError('Clock reset encountered; render a bag with a single monotonic timeline')
            selected=[]
            if (not frames and previous is not None
                    and (frame.epoch_ns-previous.epoch_ns)/1e9<=max(.25,2.5/args.sample_hz)):
                selected.append((previous,(previous.epoch_ns-origin)/1e9))
            selected.append((frame,elapsed))
            for cutoff,relative_s in selected:
                row=detach_frame(cutoff,relative_s)
                if cutoff.payload is not None:
                    for name,model in models.items():
                        try:
                            row['predictions'][name]=model.predict(cutoff.payload,args.track_id)
                            predicted[name]+=bool(row['predictions'][name])
                        except (ValueError,RuntimeError) as error:
                            row['errors'][name]=str(error);errors[name+': '+str(error)]+=1
                frames.append(row)
                if not prediction_topic and len(frames)%10==0:
                    print(f'Prepared {len(frames)} frames through bag time {relative_s:.1f} s',flush=True)
        if not frames:raise ValueError('No tracking frames in the selected clip; check bag, start time and topics')
        print(f'Finished reading the bag. Joining {len(frames):,} frames to future tracking', flush=True)
        for name in models:
            if not predicted[name]:raise ValueError(f'No forecasts from {name}. Check clip/track selection and inputs. Errors: {dict(errors)}; reader: {processor.report()}')
        if lookahead is not None:frames.append(lookahead)
        duration = args.duration
        if duration is None:
            duration = frames[-1]['relative_s'] + 1/args.sample_hz - args.start
        model_metadata = {n:m.provenance for n,m in models.items()}
        protocol = 'Causal receive-order inputs; independent future reference join; raw tracker yaw; no output parking override'
        if prediction_topic:
            frames = recorded_frames(frames, forecasts, args.sample_hz)
            predicted['recorded'] = sum(bool(frame['predictions'].get('recorded')) for frame in frames)
            if not predicted['recorded']:
                raise ValueError(f'No recorded trajectories matched tracking cutoffs and track IDs in the clip. '
                                 f'Checked {len(forecasts)} prediction timestamps on {prediction_topic}. Errors: {dict(errors)}')
            model_metadata['recorded'] = dict(kind='recorded', topic=prediction_topic)
            protocol = 'Recorded trajectories joined to tracking by exact cutoff and track ID; independent future tracker reference'
        quality=json.loads((PROJECT_ROOT/'config/training/manual_scenes.json').read_text())['quality']
        index=ReferenceIndex(labels,quality,config['working_frame'])
        for frame in frames:frame['reference']=reference_paths(frame,index,quality,args.horizon)
        metadata=dict(schema_version=1,bag=entry,models=model_metadata,
            reader_config=config,reference='Future tracker positions; not annotated ground truth',
            protocol=protocol,
            horizon_s=args.horizon,start_s=args.start,duration_s=duration,sample_hz=args.sample_hz,
            working_frame=config['working_frame'],errors=dict(errors),predicted_frames=dict(predicted),
            reference_diagnostics=dict(index.diagnostics),reader_diagnostics=processor.report())
        return metadata,frames
    finally:
        for model in models.values():model.close()


def save_cache(path,metadata,frames,*,reuse_lanes=False):
    if reuse_lanes:
        metadata = dict(metadata, schema_version=2)
    with gzip.open(path,'wt',encoding='utf-8') as stream:
        stream.write(json.dumps(dict(type='metadata',value=metadata),allow_nan=False)+'\n')
        previous_lanes = None
        for frame in frames:
            lanes = frame['lanes'] if reuse_lanes else None
            if reuse_lanes and previous_lanes is not None and (lanes is previous_lanes or lanes == previous_lanes):
                row = dict(frame)
                del row['lanes']
            else:
                row = frame
            stream.write(json.dumps(row,allow_nan=False)+'\n')
            previous_lanes = lanes


def load_cache(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        header=json.loads(next(stream))
        version = header['value'].get('schema_version') if header.get('type') == 'metadata' else None
        if version not in (1, 2):
            raise ValueError('Unsupported visualization cache')
        frames=[]
        previous_lanes=None
        for line in stream:
            frame=json.loads(line)
            if version==2:
                if 'lanes' not in frame:
                    if previous_lanes is None:raise ValueError('Visualization cache is missing its initial lane geometry')
                    frame['lanes']=previous_lanes
                previous_lanes=frame['lanes']
            frames.append(frame)
    if not frames or any(b['epoch_ns']<=a['epoch_ns'] for a,b in zip(frames,frames[1:])):
        raise ValueError('Cache must contain nonempty, strictly increasing tracking cutoffs')
    return header['value'],frames


def render(metadata,frames,args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    cutoffs=[frame for frame in frames if not frame.get('display_only',False)]
    if not cutoffs:raise ValueError('No forecast cutoffs to display')
    times=[frame['relative_s'] for frame in cutoffs]
    print(f'Preparing the video layout for {len(cutoffs):,} cutoffs', flush=True)
    fig,update=create_scene(metadata,frames,args)
    start=max(args.start,metadata['start_s'])
    end=min(args.start+args.duration,metadata['start_s']+metadata['duration_s'],frames[-1]['relative_s']+1/metadata['sample_hz'])
    if end<=start:
        plt.close(fig)
        raise ValueError('Requested clip does not overlap the cached frame times')
    duration=max(1/args.fps,end-start)
    count=max(1,math.ceil(duration*args.fps/args.speed-1e-9))
    interpolate=args.smooth_camera or args.smooth_motion or (args.top_k>1 and args.forecast_fade>0)
    writer=FFMpegWriter(fps=args.fps,codec='libx264',extra_args=['-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-movflags','+faststart'])
    with tempfile.NamedTemporaryFile(prefix=args.output.stem+'.partial-',suffix='.mp4',dir=args.output.parent,delete=False) as stream:
        temporary=Path(stream.name)
    try:
        print(f'Encoding {count:,} video frames at {args.fps:g} fps', flush=True)
        with writer.saving(fig,str(temporary),dpi=args.dpi):
            for i in range(count):
                elapsed=min(end,start+i*args.speed/args.fps)
                index=max(0,bisect_right(times,elapsed)-1)
                if (not interpolate and index+1<len(times)
                        and times[index+1]-elapsed<elapsed-times[index]):
                    index+=1
                update(cutoffs[index],elapsed)
                if i==0:fig.savefig(args.output.with_suffix('.png'),dpi=args.dpi)
                writer.grab_frame()
                if i==0 or (i+1)%100==0 or i+1==count:
                    print(f'Encoded {i+1:,}/{count:,} video frames', flush=True)
        if getattr(args,'overwrite',False):temporary.replace(args.output)
        else:
            os.link(temporary,args.output)
            temporary.unlink()
    finally:
        plt.close(fig)
        if temporary.exists():temporary.unlink()
    return count



def parser():
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument('bag',nargs='?',help='Manual-driving bag number, MCAP/DB3 file, or rosbag directory')
    result.add_argument('--model',action='append',help='Repeat: original, finetuned[=CHECKPOINT], autoware[=ONNX], centerline, cv')
    result.add_argument('--prediction-topic',help='Use recorded PredictedObjectArray forecasts from this ROS topic')
    result.add_argument('--cache',type=Path,help='Rerender a saved .frames.jsonl.gz without reading the bag or running models')
    result.add_argument('--cache-only',action='store_true',help='Read the bag and save a frame cache without encoding video')
    result.add_argument('--output',type=Path,default=PROJECT_ROOT/'reports/visualizations/comparison.mp4',
                        help='Destination MP4, or .frames.jsonl.gz for --cache-only')
    result.add_argument('--reader-config',type=Path,default=PROJECT_ROOT/'config/training/manual_reader.json')
    result.add_argument('--bag-root',type=Path)
    result.add_argument('--start',type=float,default=None,help='Seconds after the first tracking cutoff; earlier data still warms history/maps')
    result.add_argument('--duration',type=float,default=None,help='Clip length in seconds (default: render through the end)')
    result.add_argument('--horizon',type=float,default=None,help='Forecast horizon (default 6 s, or the cached horizon)')
    result.add_argument('--sample-hz',type=float,default=10.,help='Offline model update rate; separate from video FPS')
    result.add_argument('--fps',type=float,default=10.,help='Video frame rate (default 10); independent of inference sampling')
    result.add_argument('--speed',type=float,default=1.)
    result.add_argument('--radius',type=float,default=70.,help='View half-width in metres, following ego or selected track')
    result.add_argument('--track-id',type=int,help='Focus camera and forecasts on this track; other actors remain context')
    result.add_argument('--top-k',type=int,default=1,help='Number of ranked modes to show per actor (default 1)')
    result.add_argument('--min-probability',type=float,default=.10,help='Probability threshold for modes after the top mode (default 0.10)')
    result.add_argument('--camera',choices=('heading-up','world'),default='heading-up',help='BEV camera orientation: ego heading points up by default; world preserves map axes')
    result.add_argument('--smooth-camera',action=argparse.BooleanOptionalAction,default=False,help='Interpolate only the display camera between cutoffs; predictions stay unchanged')
    result.add_argument('--smooth-motion',action=argparse.BooleanOptionalAction,default=False,help='Interpolate display boxes and ego; never model inputs, forecast/reference paths or metrics')
    result.add_argument('--forecast-fade',type=float,default=0.,help='Cross-fade duration in seconds when showing multiple modes (default 0)')
    result.add_argument('--show-labels',action=argparse.BooleanOptionalAction,default=False,help='Show object IDs and speeds')
    result.add_argument('--model-label',action='append',default=[],help='Display title override, e.g. finetuned=Joint LoRA')
    result.add_argument('--display-models',nargs='+',help='Display a subset/order of the saved model panels')
    result.add_argument('--max-labels',type=int,default=15)
    result.add_argument('--dpi',type=int,default=100)
    result.add_argument('--device',choices=('cpu','cuda'),default='cpu',help='PyTorch models only; Autoware uses its existing ONNX adapter configuration')
    result.add_argument('--tracking-topic');result.add_argument('--odometry-topic');result.add_argument('--map-topic')
    result.add_argument('--working-frame')
    result.add_argument('--overwrite',action='store_true')
    result.add_argument('--play',action='store_true',help='Play the MP4 in ffplay')
    return result


def main(argv=None):
    cli=parser();args=cli.parse_args(argv)
    if bool(args.bag)==bool(args.cache):cli.error('Provide exactly one bag or --cache')
    if args.cache and (args.model or args.prediction_topic):cli.error('--cache already contains forecasts; omit --model and --prediction-topic')
    if args.model and args.prediction_topic:cli.error('Use --prediction-topic for recorded forecasts or --model for offline inference')
    if args.cache_only and (args.cache or args.play):cli.error('--cache-only requires a bag and cannot be used with --play')
    cached=None
    if args.cache:cached=load_cache(args.cache)
    args.horizon=(cached[0]['horizon_s'] if cached else 6.) if args.horizon is None else args.horizon
    args.start=(cached[0]['start_s'] if cached else 0.) if args.start is None else args.start
    if cached and args.duration is None:
        args.duration=cached[0]['start_s']+cached[0]['duration_s']-args.start
    if (not 1<=args.top_k<=6 or not 0<=args.min_probability<=1 or args.max_labels<0 or args.dpi<20
        or args.start<0 or not math.isfinite(args.start)
        or not math.isfinite(args.forecast_fade) or not 0<=args.forecast_fade<=1
        or (args.duration is not None and (not math.isfinite(args.duration) or args.duration<=0))
        or any(not math.isfinite(v) or v<=0 for v in (args.horizon,args.sample_hz,args.fps,args.speed,args.radius))
        or args.horizon>6 or not math.isclose(args.horizon*10,round(args.horizon*10),abs_tol=1e-7) or args.sample_hz>100 or args.fps>120 or (args.track_id is not None and args.track_id<0)):
        cli.error('Invalid clip/render settings; horizon must be on the 0.1 s grid and at most 6 s')
    extension = '.frames.jsonl.gz' if args.cache_only else '.mp4'
    if not args.output.name.lower().endswith(extension):cli.error(f'--output must end in {extension}')
    if args.cache_only:
        args.output = args.output.expanduser().resolve()
        if args.output.exists() and not args.overwrite:
            cli.error('Output exists; choose another name or pass --overwrite')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metadata, frames = collect(args)
        print(f'Writing frame cache to {args.output}', flush=True)
        save_cache(args.output, metadata, frames, reuse_lanes=True)
        print(f'Saved {args.output}', flush=True)
        return
    if not shutil.which('ffmpeg'):cli.error('ffmpeg is required')
    if args.play and not shutil.which('ffplay'):cli.error('ffplay is required for --play')
    args.output=args.output.expanduser().resolve();args.output.parent.mkdir(parents=True,exist_ok=True)
    cache=args.output.with_suffix('.frames.jsonl.gz');manifest=args.output.with_suffix('.json')
    destinations=[args.output,manifest,args.output.with_suffix('.png')]
    if not args.cache:destinations.append(cache)
    if not args.overwrite and any(p.exists() for p in destinations):cli.error('Output exists; choose another name or pass --overwrite')
    if args.cache:
        metadata,frames=cached
        if args.horizon>metadata['horizon_s']:cli.error('Requested horizon exceeds the reference stored in this cache')
        print('Reusing cached model forecasts; no inference will run',flush=True)
    else:
        metadata,frames=collect(args)
        args.duration=metadata['duration_s']
        print(f'Writing frame cache to {cache}', flush=True)
        save_cache(cache,metadata,frames)
    if args.display_models:
        if len(set(args.display_models))!=len(args.display_models) or set(args.display_models)-set(metadata['models']):
            cli.error('--display-models must be distinct names from the selected/cached models')
        metadata=dict(metadata,models={name:metadata['models'][name] for name in args.display_models})
    for label in args.model_label:
        name,separator,text=label.partition('=')
        if not separator or not text.strip() or name not in metadata['models']:
            cli.error('--model-label must be a displayed model name followed by = and a title')
    count=render(metadata,frames,args)
    report=dict(metadata,output=str(args.output),video=str(args.output),rendered_frames=count,
        forecast_frames=sum(not f.get('display_only',False) for f in frames),
        display_context_frames=sum(bool(f.get('display_only',False)) for f in frames),
        cache=str(args.cache.resolve() if args.cache else cache),display=dict(
            top_k=args.top_k,min_probability=args.min_probability,track_id=args.track_id,
            radius_m=args.radius,fps=args.fps,speed=args.speed,camera=args.camera,
            smooth_camera=args.smooth_camera,smooth_motion=args.smooth_motion,
            forecast_fade_s=args.forecast_fade if args.top_k>1 else 0.,model_labels=args.model_label),
        backend='video',overlay_metrics='Top-1 ADE, FDE, and miss rate over complete tracker reference windows')
    manifest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.play:subprocess.run(['ffplay','-autoexit',str(args.output)],check=True)
    print(f'Saved {args.output}\nMetadata: {manifest}',flush=True)


if __name__=='__main__':main()
