"""Artemis bags -> Rerun views (default) or MP4, with model forecasts and future tracking."""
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
import sys

import numpy as np
from benchmark.project_paths import PROJECT_ROOT,project_path
from .bag_motion import display_frame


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


def collect(args):
    from training.data.bag_reader import load_config,BagEvents,CausalProcessor,ros_modules
    from training.data.targets import ReferenceIndex
    from .bag_models import create_model
    config=load_config(args.reader_config)
    config['origin_stride_ns']=round(1e9/args.sample_hz)
    if args.track_id is not None:config['target_track_id']=int(args.track_id)
    for role in ('tracking','odometry','map'):
        value=getattr(args,role+'_topic')
        if value:config['topics'][role]=value
    if args.working_frame:config['working_frame']=args.working_frame
    entry=resolve_bag(args.bag,args.bag_root)
    modules=ros_modules(config)
    models={}
    try:
        for spec in args.model or ['original']:
            name=spec.partition('=')[0]
            if name in models:raise ValueError(f'Model {name} was selected twice')
            print(f'Loading {spec}',flush=True)
            name,model=create_model(spec,args.device,modules,config['max_scene_tokens'])
            models[name]=model
        processor=CausalProcessor(entry['bag_id'],config)
        frames=[];labels=[];origin=None;previous=None;lookahead=None;errors=Counter();predicted=Counter()
        print(f'Reading {entry["uri"]}; selected clip {args.start:g}–{args.start+args.duration:g} s',flush=True)
        for event in BagEvents(entry,config):
            frame,new_labels=processor.consume(event)
            labels.extend(new_labels)
            if event.role=='tracking' and origin is None:origin=processor.store.epoch_ns
            if origin is None:continue
            elapsed=(processor.store.epoch_ns-origin)/1e9
            if elapsed>args.start+args.duration+args.horizon+1:break
            if frame is None:continue
            if elapsed<args.start-1e-9:
                previous=frame
                continue
            if elapsed>args.start+args.duration+1e-9:
                if lookahead is None:
                    lookahead=detach_frame(frame,elapsed)
                    lookahead['display_only']=True
                continue
            if frame.reset_index:raise ValueError('Clock reset encountered; render a bag with a single monotonic timeline')
            selected=[]
            if not frames and previous is not None and (frame.epoch_ns-previous.epoch_ns)/1e9<=2/args.sample_hz:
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
                if len(frames)%10==0:print(f'Prepared {len(frames)} frames through bag time {relative_s:.1f} s',flush=True)
        if not frames:raise ValueError('No tracking frames in the selected clip; check bag, start time and topics')
        for name in models:
            if not predicted[name]:raise ValueError(f'No forecasts from {name}. Check clip/track selection and inputs. Errors: {dict(errors)}; reader: {processor.report()}')
        if lookahead is not None:frames.append(lookahead)
        quality=json.loads((PROJECT_ROOT/'config/training/manual_scenes.json').read_text())['quality']
        index=ReferenceIndex(labels,quality,config['working_frame'])
        for frame in frames:frame['reference']=reference_paths(frame,index,quality,args.horizon)
        metadata=dict(schema_version=1,bag=entry,models={n:m.provenance for n,m in models.items()},
            reader_config=config,reference='Future tracker positions; not annotated ground truth',
            protocol='Causal receive-order inputs; independent future reference join; raw tracker yaw; no output parking override',
            horizon_s=args.horizon,start_s=args.start,duration_s=args.duration,sample_hz=args.sample_hz,
            working_frame=config['working_frame'],errors=dict(errors),predicted_frames=dict(predicted),
            reference_diagnostics=dict(index.diagnostics),reader_diagnostics=processor.report())
        return metadata,frames
    finally:
        for model in models.values():model.close()


def save_cache(path,metadata,frames):
    with gzip.open(path,'wt',encoding='utf-8') as stream:
        stream.write(json.dumps(dict(type='metadata',value=metadata),allow_nan=False)+'\n')
        for frame in frames:stream.write(json.dumps(frame,allow_nan=False)+'\n')


def load_cache(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        header=json.loads(next(stream))
        if header.get('type')!='metadata' or header['value'].get('schema_version')!=1:
            raise ValueError('Unsupported visualization cache')
        frames=[json.loads(line) for line in stream]
    if not frames or any(b['epoch_ns']<=a['epoch_ns'] for a,b in zip(frames,frames[1:])):
        raise ValueError('Cache must contain nonempty, strictly increasing tracking cutoffs')
    return header['value'],frames


def view_center(frame,track_id=None):
    if track_id is not None:
        match=next((a for a in frame['actors'] if a['track_id']==str(track_id)),None)
        if match:return np.array([match['current']['x'],match['current']['y']])
    if frame['ego'] is not None:return np.array([frame['ego']['x'],frame['ego']['y']])
    if frame['actors']:return np.mean([[a['current']['x'],a['current']['y']] for a in frame['actors']],axis=0)
    return np.zeros(2)


def path_points(points,origin):
    return np.array([[np.nan,np.nan] if p is None else p for p in points],dtype=float).reshape(-1,2)-origin


def box(actor,origin):
    state=actor['current'];length,width=actor['size'][:2]
    corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[max(length,.5)/2,max(width,.4)/2]
    c,s=math.cos(state['heading_rad']),math.sin(state['heading_rad'])
    return corners@np.array([[c,s],[-s,c]])+[state['x']-origin[0],state['y']-origin[1]]


def create_light_scene(metadata,frames,args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection,PolyCollection
    from matplotlib.lines import Line2D
    names=list(metadata['models']);count=len(names)
    display_names=dict(original='Original SIMPL',finetuned='Fine-tuned SIMPL',autoware='Autoware SIMPL',centerline='Centerline',cv='CV (unfiltered)')
    from .bag_style import camera_pose,camera_transform
    fig,axes=plt.subplots(1,count,figsize=(max(12.8,6.4*count),7.2),dpi=args.dpi,squeeze=False)
    fig.subplots_adjust(left=.055,right=.985,top=.82,bottom=.20,wspace=.18)
    fig.suptitle(Path(metadata['bag']['uri']).stem,fontsize=17,y=.97)
    clock=fig.text(.5,.90,'',ha='center',fontsize=11)
    foot=fig.text(.5,.035,'Future tracking reference is not annotated ground truth. Offline replay; not a latency measurement.',ha='center',fontsize=9)
    palette=['#2563eb','#f97316','#9333ea','#eab308','#db2777','#06b6d4']
    artists=[]
    for ax,name in zip(axes[0],names):
        lanes=LineCollection([],colors='#b6bdc5',linewidths=.9,zorder=1)
        history=LineCollection([],colors='#64748b',linewidths=1.,linestyles=':',alpha=.6,zorder=2)
        reference=LineCollection([],colors='#149447',linewidths=2.,alpha=.9,zorder=3)
        forecast=LineCollection([],linestyles='--',zorder=4)
        objects=PolyCollection([],facecolors='#334155',edgecolors='white',linewidths=.6,alpha=.8,zorder=5)
        for artist in (lanes,history,reference,forecast,objects):ax.add_collection(artist)
        reference_end=ax.scatter([],[],marker='*',s=38,color='#149447',edgecolors='white',linewidths=.3,zorder=6)
        ego,=ax.plot([],[],marker='s',color='#111827',markersize=7,linestyle='none',zorder=7)
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.12)
        heading_up=getattr(args,'camera','heading-up')=='heading-up'
        ax.set(xlabel='Lateral offset (m)' if heading_up else 'World x offset (m)',
               ylabel='Forward offset (m)' if heading_up else 'World y offset (m)')
        title=ax.set_title(name,fontsize=14,pad=12)
        artists.append(dict(ax=ax,name=name,lanes=lanes,history=history,reference=reference,
            forecast=forecast,objects=objects,ego=ego,title=title,labels=[],reference_end=reference_end))
    handles=[Line2D([0],[0],color='#b6bdc5',label='Lane boundaries'),
             Line2D([0],[0],color='#64748b',linestyle=':',label='Observed history'),
             Line2D([0],[0],color='#149447',marker='*',label='Future tracking reference')]
    for i in range(args.top_k):
        handles.append(Line2D([0],[0],color=palette[i%6],linestyle='--',label=f'Prediction rank {i+1}'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.075),ncol=min(5,len(handles)),frameon=False,fontsize=9)

    def update(frame,elapsed):
        index=max(0,bisect_right([f['relative_s'] for f in frames],frame['relative_s'])-1)
        visual=display_frame(frames,index,elapsed,args,metadata['sample_hz'])
        center,heading=camera_pose(frames,index,elapsed,args,metadata['sample_hz'])
        heading_up=getattr(args,'camera','heading-up')=='heading-up'
        def local(points):return camera_transform(points,center,heading,heading_up)
        lower,upper=np.full(2,-args.radius),np.full(2,args.radius)
        actors=[]
        for actor in visual['actors']:
            position=local([[actor['current']['x'],actor['current']['y']]])[0]
            if np.all(np.abs(position)<=args.radius):actors.append(actor)
        lanes=[]
        for lane in frame['lanes'].values():
            for key in ('left_lane_boundary','right_lane_boundary'):
                points=local([[p['x'],p['y']] for p in lane[key]])
                if not ((points.max(axis=0)<lower).any() or (points.min(axis=0)>upper).any()):lanes.append(points)
        visible=[a for a in actors if args.track_id is None or a['track_id']==str(args.track_id)]
        history=[local(path_points([None if s is None else [s['x'],s['y']] for s in a['history']],np.zeros(2))) for a in visible]
        truth=[local(path_points(frame['reference'][a['track_id']][:round(args.horizon*10)+1],np.zeros(2))) for a in visible if a['track_id'] in frame['reference']]
        current_ego=visual['ego']
        foot.set_text(('Lane map is outside this view; increase --radius. ' if frame['lanes'] and not lanes else '')+
            'Future tracker positions are not annotated ground truth. Offline replay; not a latency measurement.')
        clock.set_text(f'Bag time {elapsed:.2f} s  |  Forecast cutoff {frame["relative_s"]:.2f} s  |  {args.horizon:g} s horizon  |  {args.speed:g}× replay  |  reference: future tracking')
        for group in artists:
            ax=group['ax'];ax.set(xlim=(lower[0],upper[0]),ylim=(lower[1],upper[1]))
            group['lanes'].set_segments(lanes);group['history'].set_segments(history)
            group['reference'].set_segments(truth)
            group['reference_end'].set_offsets(np.array([p[-1] for p in truth if len(p) and np.isfinite(p[-1]).all()]).reshape(-1,2))
            group['objects'].set_verts([local(box(a,np.zeros(2))) for a in actors])
            if current_ego is not None:
                ego_position=local([[current_ego['x'],current_ego['y']]])[0]
                group['ego'].set_data([ego_position[0]],[ego_position[1]])
            else:group['ego'].set_data([],[])
            paths=[];colors=[];widths=[];predicted=0
            model=frame['predictions'].get(group['name'],{})
            raw_actors={a['track_id']:a for a in frame['actors']}
            for displayed_actor in visible:
                actor=raw_actors[displayed_actor['track_id']]
                candidates=model.get(actor['track_id'],[])
                predicted+=bool(candidates)
                for rank,mode in enumerate(sorted(candidates,key=lambda m:-m['probability'])[:args.top_k]):
                    offsets=mode['start_s']+np.arange(len(mode['xy_m']))*mode['dt_s']
                    selected=np.asarray(mode['xy_m'])[offsets<=args.horizon+1e-9]
                    if not len(selected):continue
                    # Join current pose only for forecasts whose first sample is in the future.
                    if mode['start_s']>0:selected=np.vstack([[actor['current']['x'],actor['current']['y']],selected])
                    paths.append(local(selected));colors.append(palette[rank%6]);widths.append(2.2 if rank==0 else 1.)
            group['forecast'].set_segments(paths);group['forecast'].set_color(colors);group['forecast'].set_linewidth(widths)
            error=frame['errors'].get(group['name'])
            suffix=f'{predicted}/{len(visible)} visible tracks predicted'
            group['title'].set_text(display_names.get(group['name'],group['name'])+'\n'+(error[:70] if error else suffix))
            for text in group['labels']:text.remove()
            group['labels']=[]
            ordered=sorted(visible,key=lambda a:math.hypot(a['current']['x']-center[0],a['current']['y']-center[1]))
            occupied=[]
            for actor in ordered if getattr(args,'show_labels',True) else []:
                state=actor['current'];speed=math.hypot(state['vx_mps'],state['vy_mps'])
                label=f'{actor["class_id"]}_{actor["track_id"]} {speed:.1f} m/s'
                x,y=local([[state['x'],state['y']]])[0]+.6
                unit=2*args.radius/max(ax.get_window_extent().width,1.)
                width,height=len(label)*7*.58*fig.dpi/72*unit,7*1.5*fig.dpi/72*unit
                bounds=(x,y,x+width,y+height)
                if any(bounds[0]<b[2] and bounds[2]>b[0] and bounds[1]<b[3] and bounds[3]>b[1] for b in occupied):continue
                if len(occupied)>=args.max_labels:break
                occupied.append(bounds)
                group['labels'].append(ax.text(x,y,label,fontsize=7,clip_on=True,zorder=8))
        return artists
    return fig,update


def create_scene(metadata,frames,args):
    if getattr(args,'style','light')=='light':return create_light_scene(metadata,frames,args)
    from .bag_style import create_dark_scene
    return create_dark_scene(metadata,frames,args)


def render(metadata,frames,args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    times=[f['relative_s'] for f in frames]
    fig,update=create_scene(metadata,frames,args)
    start=max(args.start,metadata['start_s'],times[0])
    end=min(args.start+args.duration,metadata['start_s']+metadata['duration_s'],times[-1]+1/metadata['sample_hz'])
    if end<=start:raise ValueError('Requested clip does not overlap the cached frame times')
    duration=max(1/args.fps,end-start)
    count=max(1,math.ceil(duration*args.fps/args.speed))
    writer=FFMpegWriter(fps=args.fps,codec='libx264',extra_args=['-vf','pad=ceil(iw/2)*2:ceil(ih/2)*2','-pix_fmt','yuv420p','-movflags','+faststart'])
    with tempfile.NamedTemporaryFile(prefix=args.output.stem+'.partial-',suffix='.mp4',dir=args.output.parent,delete=False) as stream:
        temporary=Path(stream.name)
    try:
        with writer.saving(fig,str(temporary),dpi=args.dpi):
            for i in range(count):
                elapsed=min(end,start+i*args.speed/args.fps)
                frame=frames[max(0,bisect_right(times,elapsed)-1)]
                update(frame,elapsed)
                if i==0:fig.savefig(args.output.with_suffix('.png'),dpi=args.dpi)
                writer.grab_frame()
                if (i+1)%100==0:print(f'Encoded {i+1}/{count} video frames',flush=True)
        if getattr(args,'overwrite',False):temporary.replace(args.output)
        else:
            os.link(temporary,args.output)
            temporary.unlink()
    finally:
        plt.close(fig)
        if temporary.exists():temporary.unlink()
    return count



def render_rerun(metadata,frames,args,cache):
    """Run the display SDK separately from the ROS/PyTorch NumPy environment."""
    with tempfile.NamedTemporaryFile(prefix=args.output.stem+'.partial-',suffix='.rrd',
                                    dir=args.output.parent,delete=False) as stream:
        temporary=Path(stream.name)
    command=[str(args.viz_python),'-m','benchmark.evaluation.bag_rerun',
             '--cache',str(cache),'--output',str(temporary),'--models',*metadata['models']]
    for key in ('start','duration','fps','speed','horizon','top_k','radius','camera'):
        command.extend(['--'+key.replace('_','-'),str(getattr(args,key))])
    for key in ('smooth_camera','smooth_motion','show_labels'):
        command.append('--'+('' if getattr(args,key) else 'no-')+key.replace('_','-'))
    if args.track_id is not None:command.extend(['--track-id',str(args.track_id)])
    for label in args.model_label:command.extend(['--model-label',label])
    try:
        result=subprocess.run(command,cwd=PROJECT_ROOT,text=True,stdout=subprocess.PIPE,check=True)
        print(result.stdout,end='',flush=True)
        count=json.loads(result.stdout.strip().splitlines()[-1])['display_frames']
        if args.overwrite:temporary.replace(args.output)
        else:
            os.link(temporary,args.output);temporary.unlink()
        return count
    finally:
        if temporary.exists():temporary.unlink()

def parser():
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument('bag',nargs='?',help='Manual-driving bag number, MCAP/DB3 file, or rosbag directory')
    result.add_argument('--model',action='append',help='Repeat: original, finetuned[=CHECKPOINT], autoware[=ONNX], centerline, cv')
    result.add_argument('--cache',type=Path,help='Rerender a saved .frames.jsonl.gz without reading the bag or running models')
    result.add_argument('--output',type=Path,default=PROJECT_ROOT/'reports/visualizations/comparison.rrd',help='Destination .rrd (Rerun, default) or legacy .mp4')
    result.add_argument('--viz-python',type=Path,default=PROJECT_ROOT/'.venv-viz/bin/python',help='Isolated Python containing rerun-sdk')
    result.add_argument('--reader-config',type=Path,default=PROJECT_ROOT/'config/training/manual_reader.json')
    result.add_argument('--bag-root',type=Path)
    result.add_argument('--start',type=float,default=None,help='Seconds after the first tracking cutoff; earlier data still warms history/maps')
    result.add_argument('--duration',type=float,default=None)
    result.add_argument('--horizon',type=float,default=None,help='Forecast horizon (default 6 s, or the cached horizon)')
    result.add_argument('--sample-hz',type=float,default=5.,help='Offline model update rate; separate from video FPS')
    result.add_argument('--fps',type=float,default=30.,help='Video frame rate (default 30); independent of inference sampling')
    result.add_argument('--speed',type=float,default=1.)
    result.add_argument('--radius',type=float,default=None,help='Dark-style range / light-style half-width in metres, following ego or selected track')
    result.add_argument('--track-id',type=int,help='Focus camera and forecasts on this track; other actors remain context')
    result.add_argument('--top-k',type=int,default=1,help='Highest-probability modes to show (default 1)')
    result.add_argument('--style',choices=('dark','light'),default='light',help='Reference-video dark style or legacy Cartesian plots')
    result.add_argument('--camera',choices=('heading-up','world'),default='heading-up',help='BEV camera orientation: ego heading points up by default; world preserves map axes')
    result.add_argument('--smooth-camera',action=argparse.BooleanOptionalAction,default=True,help='Interpolate only the display camera between cutoffs; predictions stay unchanged')
    result.add_argument('--smooth-motion',action=argparse.BooleanOptionalAction,default=True,help='Interpolate display boxes and ego; never model inputs, forecast/reference paths or metrics')
    result.add_argument('--forecast-fade',type=float,default=.12,help='Dark-style cross-fade duration between actual forecasts in seconds; 0 disables (default .12)')
    result.add_argument('--show-labels',action=argparse.BooleanOptionalAction,default=True,help='Show object IDs and speeds')
    result.add_argument('--range-step',type=float,default=20.,help='Dark-style range-ring spacing in metres')
    result.add_argument('--model-label',action='append',default=[],help='Display title override, e.g. finetuned=Joint LoRA')
    result.add_argument('--display-models',nargs='+',help='Display a subset/order of the saved model panels')
    result.add_argument('--max-labels',type=int,default=15)
    result.add_argument('--dpi',type=int,default=100)
    result.add_argument('--device',choices=('cpu','cuda'),default='cpu',help='PyTorch models only; Autoware uses its existing ONNX adapter configuration')
    result.add_argument('--tracking-topic');result.add_argument('--odometry-topic');result.add_argument('--map-topic')
    result.add_argument('--working-frame')
    result.add_argument('--overwrite',action='store_true')
    result.add_argument('--play',action='store_true',help='Open the recording in Rerun, or MP4 in ffplay')
    return result


def main(argv=None):
    cli=parser();args=cli.parse_args(argv)
    if bool(args.bag)==bool(args.cache):cli.error('Provide exactly one bag or --cache')
    if args.cache and args.model:cli.error('--cache already contains the selected model forecasts; omit --model')
    cached=None
    if args.cache:cached=load_cache(args.cache)
    args.top_k=1 if args.top_k is None else args.top_k
    args.radius=(60. if args.style=='dark' else 40.) if args.radius is None else args.radius
    args.horizon=(cached[0]['horizon_s'] if cached else 6.) if args.horizon is None else args.horizon
    args.start=(cached[0]['start_s'] if cached else 0.) if args.start is None else args.start
    args.duration=(cached[0]['duration_s'] if cached else 15.) if args.duration is None else args.duration
    if (not 1<=args.top_k<=6 or args.max_labels<0 or args.dpi<20
        or args.start<0 or not math.isfinite(args.start)
        or not math.isfinite(args.forecast_fade) or not 0<=args.forecast_fade<=1
        or any(not math.isfinite(v) or v<=0 for v in (args.duration,args.horizon,args.sample_hz,args.fps,args.speed,args.radius,args.range_step))
        or args.horizon>6 or not math.isclose(args.horizon*10,round(args.horizon*10),abs_tol=1e-7) or args.sample_hz>100 or args.fps>120 or (args.track_id is not None and args.track_id<0)):
        cli.error('Invalid clip/render settings; horizon must be on the 0.1 s grid and at most 6 s')
    if args.output.suffix.lower() not in ('.rrd','.mp4'):cli.error('--output must end in .rrd or .mp4')
    rerun=args.output.suffix.lower()=='.rrd'
    if rerun:
        if not args.viz_python.is_file():cli.error('Create .venv-viz and install requirements-viz.txt; or provide --viz-python')
        subprocess.run([str(args.viz_python),'-c','import rerun'],check=True)
    else:
        if not shutil.which('ffmpeg'):cli.error('ffmpeg is required')
        if args.play and not shutil.which('ffplay'):cli.error('ffplay is required for --play')
    args.output=args.output.expanduser().resolve();args.output.parent.mkdir(parents=True,exist_ok=True)
    cache=args.output.with_suffix('.frames.jsonl.gz');manifest=args.output.with_suffix('.json')
    destinations=[args.output,manifest]+([] if rerun else [args.output.with_suffix('.png')])
    if not args.cache:destinations.append(cache)
    if not args.overwrite and any(p.exists() for p in destinations):cli.error('Output exists; choose another name or pass --overwrite')
    if args.cache:
        metadata,frames=cached
        if args.horizon>metadata['horizon_s']:cli.error('Requested horizon exceeds the reference stored in this cache')
        print('Reusing cached model forecasts; no inference will run',flush=True)
    else:
        metadata,frames=collect(args)
        save_cache(cache,metadata,frames)
    if args.display_models:
        if len(set(args.display_models))!=len(args.display_models) or set(args.display_models)-set(metadata['models']):
            cli.error('--display-models must be distinct names from the selected/cached models')
        metadata=dict(metadata,models={name:metadata['models'][name] for name in args.display_models})
    for label in args.model_label:
        name,separator,text=label.partition('=')
        if not separator or not text.strip() or name not in metadata['models']:
            cli.error('--model-label must be a displayed model name followed by = and a title')
    if rerun:
        count=render_rerun(metadata,frames,args,args.cache.resolve() if args.cache else cache)
    else:count=render(metadata,frames,args)
    report=dict(metadata,output=str(args.output),video=None if rerun else str(args.output),rendered_frames=count,forecast_frames=sum(not f.get('display_only',False) for f in frames),
        display_context_frames=sum(bool(f.get('display_only',False)) for f in frames),
        cache=str(args.cache.resolve() if args.cache else cache),display=dict(top_k=args.top_k,track_id=args.track_id,
            radius_m=args.radius,fps=args.fps,speed=args.speed,style=args.style,camera=args.camera,
            smooth_camera=args.smooth_camera,smooth_motion=args.smooth_motion,forecast_fade_s=args.forecast_fade if args.style=='dark' else 0.,range_step_m=args.range_step,model_labels=args.model_label),
        backend='rerun' if rerun else 'video',
        overlay_metrics=None if rerun else 'Complete reference windows; top-1=highest probability; legacy dark style includes consensus metrics')
    manifest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if args.play:
        if rerun:subprocess.Popen([str(args.viz_python),'-m','rerun',str(args.output)])
        else:subprocess.run(['ffplay','-autoexit',str(args.output)],check=True)
    print(f'Saved {args.output}\nMetadata: {manifest}',flush=True)


if __name__=='__main__':main()