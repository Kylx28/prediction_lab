"""Artemis bag recordings in Rerun, following prediction-ml's rr_log layout.

Only top-ranked forecast paths are logged (one by default), with fixed opacity
and thickness. No uncertainty ellipses, confidence/probability labels, wedges,
consensus paths or probability-dependent styling are emitted.
"""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import uuid

import numpy as np
from .bag_motion import display_frame
from .bag_style import camera_pose
from .bag_tracks import track_palette,line_color

BOX_SIZES={'car':(4.5,2.,1.6),'truck':(6.,2.5,2.5),'trailer':(10.,2.5,3.),
    'bus':(12.,2.6,3.2),'pedestrian':(.7,.7,1.7),'bicycle':(1.8,.6,1.7),
    'motorcycle':(2.,.8,1.5)}


def xyz(points,z=0.):
    values=np.asarray(points,dtype=float).reshape(-1,2)
    return np.column_stack([values,np.full(len(values),z)])


def split_path(points,z=.08):
    """Never connect ground truth or history across missing observations."""
    output=[];current=[]
    for point in points:
        if point is None or not np.isfinite(point).all():
            if len(current)>=2:output.append(xyz(current,z))
            current=[]
        else:current.append(point)
    if len(current)>=2:output.append(xyz(current,z))
    return output


def centerline(lane):
    result=[]
    for name in ('left_lane_boundary','right_lane_boundary'):
        points=np.array([[p['x'],p['y'],p.get('z',0.)] for p in lane[name]],dtype=float)
        lengths=np.linalg.norm(np.diff(points,axis=0),axis=1)
        keep=np.r_[True,lengths>0]
        points=points[keep]
        if len(points)<2:return None
        distances=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        query=np.linspace(0,distances[-1],10)
        result.append(np.column_stack([np.interp(query,distances,points[:,i]) for i in (0,1)]))
    return xyz((result[0]+result[1])/2)


def map_layers(frame):
    boundaries=[];centers=[];crossings=[]
    for lane in frame['lanes'].values():
        for name in ('left_lane_boundary','right_lane_boundary'):
            points=[[p['x'],p['y']] for p in lane[name]]
            if len(points)>=2:boundaries.append(xyz(points))
        middle=centerline(lane)
        if middle is not None:centers.append(middle)
    for crossing in frame.get('crossings',{}).values():
        for name in ('edge1','edge2'):
            points=[[p['x'],p['y']] for p in crossing.get(name,[])]
            if len(points)>=2:crossings.append(xyz(points))
    return dict(boundaries=boundaries,centerlines=centers,crosswalks=crossings)


def actor_layers(frame,palette,labels=True):
    boxes=dict(sizes=[],centers=[],rotations=[],colors=[],labels=[])
    headings=[];trails=[];trail_colors=[]
    for actor in frame['actors']:
        state=actor['current'];size=actor['size']
        if len(size)!=3 or not all(.2<=v<=25 for v in size):size=BOX_SIZES.get(actor['class_id'],(4.,2.,1.6))
        color=palette[actor['track_id']]
        boxes['sizes'].append(size);boxes['centers'].append([state['x'],state['y'],size[2]/2])
        boxes['rotations'].append(state['heading_rad']);boxes['colors'].append(color)
        speed=math.hypot(state['vx_mps'],state['vy_mps'])
        boxes['labels'].append(f'{actor["class_id"]}_{actor["track_id"]} {speed:.1f} m/s' if labels else '')
        front=np.array([state['x'],state['y']])+size[0]/2*np.array([math.cos(state['heading_rad']),math.sin(state['heading_rad'])])
        headings.append(xyz([[state['x'],state['y']],front],.1))
        pieces=split_path([None if p is None else [p['x'],p['y']] for p in actor['history']],.02)
        trails.extend(pieces);trail_colors.extend([(*color,120)]*len(pieces))
    return boxes,headings,trails,trail_colors


def forecast_layers(frame,name,palette,horizon,top_k=1,track_id=None):
    paths=[];colors=[];truth=[]
    actors={actor['track_id']:actor for actor in frame['actors']}
    for key,actor in actors.items():
        if track_id is not None and key!=str(track_id):continue
        candidates=frame['predictions'].get(name,{}).get(key,[])
        for mode in sorted(candidates,key=lambda mode:-mode['probability'])[:top_k]:
            points=np.asarray(mode['xy_m'],dtype=float)
            times=mode['start_s']+np.arange(len(points))*mode['dt_s']
            points=points[times<=horizon+1e-9]
            if not len(points):continue
            if mode['start_s']>0:points=np.vstack([[actor['current']['x'],actor['current']['y']],points])
            paths.append(xyz(points,.10));colors.append(line_color(palette[key]))
        truth.extend(split_path(frame['reference'].get(key,[])[:round(horizon*10)+1],.06))
    return paths,colors,truth


def record(metadata,frames,args):
    import rerun as rr
    import rerun.blueprint as rrb
    name=Path(metadata['bag']['uri']).stem
    rr.init('Artemis '+name,recording_id=uuid.uuid4(),spawn=False)
    rr.save(str(args.output))
    rr.log('world',rr.ViewCoordinates.RIGHT_HAND_Z_UP,static=True)
    palette=track_palette(frames);names=list(metadata['models']);views=[]
    titles={value.partition('=')[0]:value.partition('=')[2] for value in args.model_label}
    for model in names:
        root=f'world/{model}'
        origin=root+'/follow' if args.camera=='heading-up' else root+'/camera'
        back=(-1.,0.) if args.camera=='heading-up' else (0.,-1.)
        distance=max(10.,args.radius*.6)
        views.append(rrb.Spatial3DView(origin=origin,contents=f'/{root}/**',
            name=titles.get(model,model),background=(30,30,36),
            eye_controls=rrb.EyeControls3D(kind=rrb.Eye3DKind.Orbital,
                position=(distance*back[0],distance*back[1],distance),look_target=(0.,0.,0.),eye_up=(0.,0.,1.))))
    rr.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views),rrb.BlueprintPanel(state='collapsed'),
        rrb.SelectionPanel(state='collapsed'),rrb.TimePanel(timeline='time',playback_speed=1.,play_state=rrb.components.PlayState.Playing,
        loop_mode=rrb.components.LoopMode.All)))
    times=[frame['relative_s'] for frame in frames]
    start=max(args.start,metadata['start_s'],times[0])
    end=min(args.start+args.duration,metadata['start_s']+metadata['duration_s'],times[-1]+1/metadata['sample_hz'])
    if end<=start:raise ValueError('Selected clip does not overlap cached data')
    count=max(1,math.ceil((end-start)*args.fps/args.speed));previous_index=None;last_map=None
    try:
        for i in range(count):
            elapsed=start+i*args.speed/args.fps
            index=max(0,bisect_right(times,elapsed)-1);frame=frames[index]
            visual=display_frame(frames,index,elapsed,args,metadata['sample_hz'])
            center,heading=camera_pose(frames,index,elapsed,args,metadata['sample_hz'])
            rr.set_time('time',duration=(elapsed-start)/args.speed)
            boxes,ticks,trails,trail_colors=actor_layers(visual,palette,args.show_labels)
            changed=index!=previous_index
            map_key=(frame['lanes'],frame.get('crossings',{}))
            map_changed=last_map is None or map_key!=last_map
            geometry=map_layers(frame) if changed and map_changed else None
            for model in names:
                root=f'world/{model}'
                rr.log(root+'/camera',rr.Transform3D(translation=[*center,0.]))
                rr.log(root+'/follow',rr.Transform3D(translation=[*center,0.],
                    rotation=rr.RotationAxisAngle(axis=[0.,0.,1.],radians=heading)))
                ego=visual['ego']
                if ego is not None:
                    x,y,yaw=(center[0],center[1],heading) if args.track_id is None and args.smooth_camera else (ego['x'],ego['y'],ego['heading_rad'])
                    rr.log(root+'/ego',rr.Transform3D(translation=[x,y,0.],
                        rotation=rr.RotationAxisAngle(axis=[0.,0.,1.],radians=yaw)))
                    rr.log(root+'/ego/box',rr.Boxes3D(sizes=[(4.5,2.,1.6)],centers=[(0.,0.,.8)],
                        colors=[(255,255,255)],radii=.08,labels=['ego'],show_labels=args.show_labels))
                else:
                    rr.log(root+'/ego',rr.Transform3D(translation=[*center,0.],
                        rotation=rr.RotationAxisAngle(axis=[0.,0.,1.],radians=heading)))
                    rr.log(root+'/ego/box',rr.Clear(recursive=True))
                rr.log(root+'/agents/boxes',rr.Boxes3D(sizes=boxes['sizes'],centers=boxes['centers'],
                    rotation_axis_angles=[rr.RotationAxisAngle(axis=[0.,0.,1.],radians=yaw) for yaw in boxes['rotations']],
                    colors=boxes['colors'],radii=.08,labels=boxes['labels'],show_labels=args.show_labels))
                rr.log(root+'/agents/headings',rr.LineStrips3D(ticks,colors=boxes['colors'],radii=.08))
                rr.log(root+'/agents/history',rr.LineStrips3D(trails,colors=trail_colors,radii=.05))
                if changed:
                    if geometry is not None:
                        for layer,color in [('boundaries',(120,120,120)),('centerlines',(70,100,160)),('crosswalks',(200,170,60))]:
                            rr.log(root+'/map/'+layer,rr.LineStrips3D(geometry[layer],colors=color,radii=.05))
                    paths,colors,truth=forecast_layers(frame,model,palette,args.horizon,args.top_k,args.track_id)
                    rr.log(root+'/predictions/paths',rr.LineStrips3D(paths,colors=colors,radii=.12,show_labels=False))
                    rr.log(root+'/tracker_future',rr.LineStrips3D(truth,colors=(255,255,255),radii=.15))
            previous_index=index
            if changed:last_map=map_key
            if (i+1)%100==0:print(f'Logged {i+1}/{count} display frames',flush=True)
        rr.log('notes',rr.TextDocument('Future tracker positions are the reference, not annotated ground truth.\n'
            'Observed boxes/camera may be display-interpolated. Forecast paths and references retain their actual cutoff.\n'
            f'Displayed modes per object: {args.top_k}. Fixed line opacity/thickness; no uncertainty or probability overlays.'),static=True)
    finally:rr.disconnect()
    return count


def main(argv=None):
    from .bag_rendering import load_cache
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--models',nargs='+');parser.add_argument('--model-label',action='append',default=[])
    parser.add_argument('--start',type=float,required=True);parser.add_argument('--duration',type=float,required=True)
    parser.add_argument('--fps',type=float,default=30.);parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--horizon',type=float,default=6.);parser.add_argument('--top-k',type=int,default=1)
    parser.add_argument('--radius',type=float,default=60.);parser.add_argument('--track-id',type=int)
    parser.add_argument('--camera',choices=('heading-up','world'),default='heading-up')
    parser.add_argument('--smooth-camera',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--smooth-motion',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--show-labels',action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args(argv);metadata,frames=load_cache(args.cache)
    if args.models:metadata=dict(metadata,models={name:metadata['models'][name] for name in args.models})
    count=record(metadata,frames,args)
    print(json.dumps(dict(display_frames=count,output=str(args.output))))


if __name__=='__main__':main()