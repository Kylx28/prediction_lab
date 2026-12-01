"""Dark, ego-centered prediction comparison inspired by the supplied reference video.

Display-only transforms and metrics. Cached world paths and model inputs are
never modified. Hollow forecast samples represent positions, not uncertainty.
"""
from bisect import bisect_right
import math
from pathlib import Path

import numpy as np

from .bag_motion import display_frame,forecast_layers,continuous_actor,usable_pair

BG='#15181d'
FG='#e8e9ed'
MUTED='#989da7'
LANE='#777d87'
TRUTH='#c7c9ce'
CONSENSUS='#f053d9'
EGO='#35e6ef'
GOOD='#45ee40'
MEDIUM='#ffe32d'
BAD='#ff4a43'
UNKNOWN='#7d8490'
CLASS_COLORS=dict(car='#c28b11',truck='#c28b11',trailer='#c28b11',vehicle='#c28b11',
                  bus='#ca7d25',pedestrian='#419bce',bicycle='#20b69e',cyclist='#20b69e',
                  motorcycle='#ad6b92',motorcyclist='#ad6b92')
DISPLAY_NAMES=dict(original='Pretrained SIMPL (AV2)',finetuned='Fine-tuned SIMPL',
                   autoware='Autoware SIMPL',centerline='Centerline',cv='CV (unfiltered)')


def camera_transform(points,center,heading,heading_up=True):
    points=np.asarray(points,dtype=float).reshape(-1,2)-center
    if not heading_up:return points
    s,c=math.sin(heading),math.cos(heading)
    return points@np.array([[s,c],[-c,s]])


def ranked_modes(candidates):
    return sorted(candidates,key=lambda mode:-mode['probability'])


def consensus_index(paths,probabilities):
    """Choose an existing mode by probability-weighted endpoint agreement."""
    endpoints=np.asarray(paths,dtype=float)[:,-1]
    probabilities=np.asarray(probabilities,dtype=float)
    if not np.isfinite(endpoints).all() or not np.isfinite(probabilities).all() or probabilities.sum()<=0:
        raise ValueError('Consensus requires finite endpoints and positive probability mass')
    costs=np.linalg.norm(endpoints[:,None]-endpoints[None,:],axis=-1)@(probabilities/probabilities.sum())
    tied=np.flatnonzero(np.isclose(costs,costs.min(),rtol=0,atol=1e-10))
    return int(tied[np.argmax(probabilities[tied])])


def sample_modes(candidates,horizon):
    """Return paths on the positive 0.1 s evaluation grid, without extrapolation."""
    query=np.arange(1,round(horizon*10)+1)*.1
    paths=[]
    for mode in ranked_modes(candidates):
        points=np.asarray(mode['xy_m'],dtype=float)
        times=mode['start_s']+np.arange(len(points))*mode['dt_s']
        if (len(points)==0 or not np.isfinite(points).all() or times[0]>query[0]+1e-8
                or times[-1]<query[-1]-1e-8):return None
        paths.append(np.column_stack([np.interp(query,times,points[:,d]) for d in (0,1)]))
    return np.array(paths) if paths else None


def score_modes(candidates,reference,horizon):
    n=round(horizon*10)
    if not candidates or len(reference)<n+1 or any(point is None for point in reference[:n+1]):return None
    target=np.asarray(reference[1:n+1],dtype=float)
    paths=sample_modes(candidates,horizon)
    if paths is None or not np.isfinite(target).all():return None
    probability=[m['probability'] for m in ranked_modes(candidates)]
    chosen=consensus_index(paths,probability)
    distances=np.linalg.norm(paths-target[None],axis=-1)
    ade,fde=distances.mean(axis=1),distances[:,-1]
    return dict(minade=float(ade.min()),top_ade=float(ade[0]),top_fde=float(fde[0]),
                consensus_ade=float(ade[chosen]),consensus_fde=float(fde[chosen]),chosen=chosen)


def error_color(score):
    if score is None:return UNKNOWN
    return GOOD if score['top_fde']<1 else MEDIUM if score['top_fde']<=3 else BAD


def _view_state(frame,track_id):
    if track_id is not None:
        actor=next((a for a in frame['actors'] if a['track_id']==str(track_id)),None)
        if actor:return actor['current'],actor['generation_start_ns']
    if frame['ego'] is not None:return frame['ego'],None
    if frame['actors']:
        center=np.mean([[a['current']['x'],a['current']['y']] for a in frame['actors']],axis=0)
        return dict(x=center[0],y=center[1],heading_rad=0.),None
    return dict(x=0.,y=0.,heading_rad=0.),None


def camera_pose(frames,index,elapsed,args,sample_hz):
    state,generation=_view_state(frames[index],args.track_id)
    x,y,heading=state['x'],state['y'],state['heading_rad']
    if getattr(args,'smooth_camera',True) and index+1<len(frames):
        before,after=frames[index:index+2]
        other,next_generation=_view_state(after,args.track_id)
        dt=after['relative_s']-before['relative_s']
        if usable_pair(before,after,sample_hz) and generation==next_generation:
            alpha=float(np.clip((elapsed-before['relative_s'])/dt,0,1))
            x+=alpha*(other['x']-x);y+=alpha*(other['y']-y)
            delta=other['heading_rad']-heading
            heading+=alpha*math.atan2(math.sin(delta),math.cos(delta))
    return np.array([x,y]),heading


def metric_series(frames,name,args):
    """Prefix means count each stored actor/cutoff once, independent of video FPS."""
    times=[frame['relative_s'] for frame in frames]
    start=max(0,bisect_right(times,args.start)-1)
    totals=dict(n=0,minade=0.,top_ade=0.,top_fde=0.,top_miss=0.,consensus_ade=0.,consensus_fde=0.,consensus_miss=0.,same=0)
    result=[]
    for i,frame in enumerate(frames):
        state,_=_view_state(frame,args.track_id)
        scores={}
        for actor in frame['actors']:
            key=actor['track_id']
            if args.track_id is not None and key!=str(args.track_id):continue
            current=actor['current']
            if math.hypot(current['x']-state['x'],current['y']-state['y'])>args.radius:continue
            value=score_modes(frame['predictions'].get(name,{}).get(key,[]),frame['reference'].get(key,[]),args.horizon)
            if value is not None:scores[key]=value
        if i>=start and frame['relative_s']<=args.start+args.duration+1e-9:
            for score in scores.values():
                totals['n']+=1
                for key in ('minade','top_ade','top_fde','consensus_ade','consensus_fde'):totals[key]+=score[key]
                totals['top_miss']+=score['top_fde']>2.
                totals['consensus_miss']+=score['consensus_fde']>2.
                totals['same']+=score['chosen']==0
        result.append((scores,dict(totals)))
    return result


def create_dark_scene(metadata,frames,args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection,PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle,Patch
    from matplotlib.colors import to_rgba
    from .bag_rendering import box

    names=list(metadata['models']);count=len(names)
    fig,axes=plt.subplots(1,count,figsize=(19.2,10.8),dpi=args.dpi,squeeze=False,facecolor=BG)
    fig.subplots_adjust(left=.02,right=.98,top=.925,bottom=.285,wspace=.045)
    times=[frame['relative_s'] for frame in frames]
    history={name:metric_series(frames,name,args) for name in names}
    labels={}
    for item in getattr(args,'model_label',[]) or []:
        name,_,text=item.partition('=');labels[name]=text
    footer=fig.text(.5,.018,'',ha='center',va='bottom',color=FG,fontsize=14)
    caption=fig.text(.5,.048,f'Tracker future = pseudo GT · complete refs within {args.radius:g} m · miss: FDE > 2 m · metrics use actual cutoffs'+
                     (' · display motion interpolated' if getattr(args,'smooth_motion',False) else '')+
                     (' · forecasts cross-faded' if getattr(args,'forecast_fade',0)>0 else ''),
                     ha='center',color=MUTED,fontsize=9)
    groups=[]
    for ax,name in zip(axes[0],names):
        ax.set_facecolor(BG);ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title(labels.get(name,DISPLAY_NAMES.get(name,name)),fontsize=21 if count<=2 else 17,color=FG,pad=17)
        aspect=ax.get_position(original=True).height*10.8/(ax.get_position(original=True).width*19.2)
        xhalf=args.radius*1.12/min(aspect,1.)
        yhalf=args.radius*1.12*max(aspect,1.)
        ax.set(xlim=(-xhalf,xhalf),ylim=(-yhalf,yhalf))
        for radius in np.arange(args.range_step,args.radius+1e-8,args.range_step):
            ax.add_patch(Circle((0,0),radius,fill=False,color='#343941',linewidth=.7,alpha=.7,zorder=0))
            # Short range labels at the right edge, kept within the map viewport.
            if radius<yhalf*.95:
                ax.text(xhalf*.96,radius,f'{radius:g} m ─',ha='right',va='center',fontsize=8,color=MUTED,clip_on=True)
        lane=LineCollection([],colors=LANE,linewidths=.65,alpha=.7,zorder=1)
        observed=LineCollection([],colors='#64707d',linewidths=.65,alpha=.22,zorder=2)
        truth=LineCollection([],colors=TRUTH,linewidths=1.4,linestyles='solid',zorder=3)
        forecast=LineCollection([],linestyles='--',zorder=4)
        selected=LineCollection([],colors=CONSENSUS,linewidths=1.2,linestyles=(0,(4,2)),zorder=6)
        objects=PolyCollection([],linewidths=1.8,zorder=7)
        for collection in (lane,observed,truth,forecast,selected,objects):ax.add_collection(collection)
        samples=ax.scatter([],[],s=10,linewidths=.45,zorder=5)
        endpoints=ax.scatter([],[],s=36,facecolors='none',edgecolors=CONSENSUS,linewidths=1.5,zorder=8)
        ego=PolyCollection([],facecolors=BG,edgecolors=EGO,linewidths=2.,zorder=10)
        ax.add_collection(ego)
        notice=ax.text(.02,.025,'',transform=ax.transAxes,color=MUTED,fontsize=8)
        position=ax.get_position();mid=(position.x0+position.x1)/2
        fontsize=11 if count<=2 else 8.5
        metrics=[fig.text(mid,y,'',ha='center',va='center',color=FG if j==0 else MUTED,
                          fontsize=fontsize+1 if j==0 else fontsize)
                 for j,y in enumerate((.120,.096,.074))]
        handles=[Patch(facecolor=CLASS_COLORS['car'],label='vehicle / truck'),
            Patch(facecolor=CLASS_COLORS['pedestrian'],label='pedestrian'),
            Patch(facecolor=CLASS_COLORS['bus'],label='bus'),
            Patch(facecolor=CLASS_COLORS['bicycle'],label='cyclist'),
            Patch(facecolor=CLASS_COLORS['motorcycle'],label='motorcyclist'),
            Line2D([0],[0],color=MUTED,marker='o',markerfacecolor='none',linestyle='none',label='1 s forecast samples'),
            Line2D([0],[0],color=CONSENSUS,linestyle='--',marker='o',markerfacecolor='none',label='consensus mode'),
            Line2D([0],[0],color=TRUTH,linestyle='-',label='tracker future'),
            Patch(facecolor='none',edgecolor=GOOD,label='top-1 FDE < 1 m'),
            Patch(facecolor='none',edgecolor=MEDIUM,label='top-1 FDE 1–3 m'),
            Patch(facecolor='none',edgecolor=BAD,label='top-1 FDE > 3 m'),
            Patch(facecolor='none',edgecolor=UNKNOWN,label='FDE unavailable'),
            Line2D([0],[0],color=MUTED,linestyle='--',label='modes: opacity/width ∝ p'),
            Line2D([0],[0],color=EGO,marker='^',markerfacecolor=BG,label='ego')]
        legend=fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(mid,.148),ncol=2,
                          fontsize=8.5 if count<=2 else 7.,frameon=True,labelcolor=FG,
                          facecolor=BG,edgecolor='#33373e',columnspacing=1.6,handlelength=1.7)
        groups.append(dict(ax=ax,name=name,lanes=lane,history=observed,reference=truth,forecast=forecast,
            consensus=selected,objects=objects,samples=samples,endpoints=endpoints,ego=ego,
            notice=notice,metrics=metrics,legend=legend,labels=[]))

    def update(frame,elapsed):
        index=max(0,bisect_right(times,frame['relative_s'])-1)
        visual=display_frame(frames,index,elapsed,args,metadata['sample_hz'])
        center,heading=camera_pose(frames,index,elapsed,args,metadata['sample_hz'])
        heading_up=getattr(args,'camera','heading-up')=='heading-up'
        def local(points):return camera_transform(points,center,heading,heading_up)
        xhalf=max(abs(v) for v in groups[0]['ax'].get_xlim())
        yhalf=max(abs(v) for v in groups[0]['ax'].get_ylim())
        visible=[]
        for actor in visual['actors']:
            position=local([[actor['current']['x'],actor['current']['y']]])[0]
            if abs(position[0])<=xhalf and abs(position[1])<=yhalf:visible.append(actor)
        chosen=[a for a in visible if args.track_id is None or a['track_id']==str(args.track_id)]
        lanes=[]
        yhalf=max(abs(v) for v in groups[0]['ax'].get_ylim())
        for lane in frame['lanes'].values():
            for key in ('left_lane_boundary','right_lane_boundary'):
                points=local([[p['x'],p['y']] for p in lane[key]])
                if (points[:,0].max()>=-xhalf and points[:,0].min()<=xhalf
                        and points[:,1].max()>=-yhalf and points[:,1].min()<=yhalf):lanes.append(points)
        def path(points):return local([[np.nan,np.nan] if p is None else p for p in points])
        observed=[path([None if s is None else [s['x'],s['y']] for s in a['history']]) for a in chosen]
        current_ego=visual['ego']
        for group in groups:
            group['lanes'].set_segments(lanes)
            group['history'].set_segments(observed)
            paths=[];colors=[];widths=[];dots=[];dotcolors=[];consensus=[];ends=[];consensus_colors=[];truth_paths=[];truth_colors=[]
            prediction=frame['predictions'].get(group['name'],{})
            scores,totals=history[group['name']][index]
            current_actors={a['track_id']:a for a in frame['actors']}
            layers=forecast_layers(frames,index,elapsed,args,metadata['sample_hz'])
            for displayed_actor in chosen:
                key=displayed_actor['track_id']
                current_actor=current_actors[key]
                previous=frames[index-1] if index else None
                old_actor=next((a for a in previous['actors'] if a['track_id']==key),None) if previous else None
                can_fade=(len(layers)==2 and old_actor is not None
                    and continuous_actor(old_actor,current_actor,frame['relative_s']-previous['relative_s'])
                    and previous['predictions'].get(group['name'],{}).get(key)
                    and prediction.get(key))
                actor_layers=layers if can_fade else [(frame,1.)]
                for source,weight in actor_layers:
                    if weight<=0:continue
                    actor=old_actor if source is previous else current_actor
                    layer_prediction=source['predictions'].get(group['name'],{})
                    reference=source['reference'].get(actor['track_id'])
                    if reference is not None:
                        truth_paths.append(path(reference[:round(args.horizon*10)+1]));truth_colors.append(to_rgba(TRUTH,.9*weight))
                    candidates=ranked_modes(layer_prediction.get(actor['track_id'],[]))
                    rendered=[]
                    base=CLASS_COLORS.get(actor['class_id'].lower(),UNKNOWN)
                    for rank,mode in enumerate(candidates):
                        times_mode=mode['start_s']+np.arange(len(mode['xy_m']))*mode['dt_s']
                        values=np.asarray(mode['xy_m'],dtype=float)[times_mode<=args.horizon+1e-9]
                        if not len(values):continue
                        if mode['start_s']>0:values=np.vstack([[actor['current']['x'],actor['current']['y']],values])
                        rendered.append(values)
                        if rank>=args.top_k:continue
                        probability=float(np.clip(mode['probability'],0,1))
                        color=to_rgba(base,(.15+.8*probability)*weight)
                        paths.append(local(values));colors.append(color);widths.append(.6+2.8*math.sqrt(probability))
                        query=np.arange(1,math.floor(args.horizon)+1,dtype=float)
                        original=np.asarray(mode['xy_m'])
                        query=query[(query>=times_mode[0]-1e-9)&(query<=times_mode[-1]+1e-9)]
                        if len(query):
                            points=np.column_stack([np.interp(query,times_mode,original[:,d]) for d in (0,1)])
                            dots.extend(local(points));dotcolors.extend([color]*len(points))
                    if rendered:
                        # Selection is based on forecast agreement, never future tracking.
                        lengths={len(p) for p in rendered}
                        if len(lengths)==1:
                            selected=consensus_index(rendered,[m['probability'] for m in candidates[:len(rendered)]])
                            values=local(rendered[selected]);consensus.append(values);ends.append(values[-1]);consensus_colors.append(to_rgba(CONSENSUS,.95*weight))
            group['reference'].set_segments(truth_paths);group['reference'].set_colors(truth_colors)
            group['forecast'].set_segments(paths);group['forecast'].set_colors(colors);group['forecast'].set_linewidths(widths)
            group['consensus'].set_segments(consensus);group['consensus'].set_colors(consensus_colors)
            group['samples'].set_offsets(np.array(dots).reshape(-1,2))
            group['samples'].set_facecolors('none');group['samples'].set_edgecolors(dotcolors)
            group['endpoints'].set_offsets(np.array(ends).reshape(-1,2));group['endpoints'].set_edgecolors(consensus_colors)
            group['objects'].set_verts([local(box(actor,np.zeros(2))) for actor in visible])
            group['objects'].set_facecolors([to_rgba(CLASS_COLORS.get(a['class_id'].lower(),UNKNOWN),.12) for a in visible])
            group['objects'].set_edgecolors([error_color(scores.get(a['track_id'])) for a in visible])
            if current_ego is not None:
                # The ego glyph follows the interpolated display camera; actor
                # boxes are display-interpolated; forecast coordinates stay at their cutoff.
                display_ego=dict(current_ego,x=center[0],y=center[1],heading_rad=heading) if args.track_id is None and getattr(args,'smooth_camera',True) else current_ego
                angle=display_ego['heading_rad'];s,c=math.sin(angle),math.cos(angle)
                arrow=np.array([[0.,2.2],[-.85,-1.6],[0.,-1.05],[.85,-1.6]])
                world=arrow@np.array([[s,-c],[c,s]])+[display_ego['x'],display_ego['y']]
                group['ego'].set_verts([local(world)])
            else:group['ego'].set_verts([])
            now=np.mean([v['minade'] for v in scores.values()]) if scores else None
            n=totals['n']
            value=lambda x:'—' if x is None else f'{x:.2f} m'
            group['metrics'][0].set_text(f'minADE per target   now {value(now)}   clip mean {value(totals["minade"]/n if n else None)}')
            def metric_line(label,prefix):
                if not n:return f'{label}   no complete {args.horizon:g} s reference'
                return (f'{label}   ADE {totals[prefix+"_ade"]/n:.2f}   FDE {totals[prefix+"_fde"]/n:.2f} m'
                        f'   miss {100*totals[prefix+"_miss"]/n:.0f}%   (n={n})')
            group['metrics'][1].set_text(metric_line('top-1 (argmax p)','top'))
            group['metrics'][2].set_text(metric_line('consensus','consensus'))
            message=frame['errors'].get(group['name'],'')
            if not message and not lanes and frame['lanes']:message='Map lanes outside view; increase --radius'
            group['notice'].set_text(message[:100])
            for text in group['labels']:text.remove()
            group['labels']=[]
            if getattr(args,'show_labels',False):
                occupied=[]
                for actor in chosen:
                    position=local([[actor['current']['x'],actor['current']['y']]])[0]
                    if any(np.linalg.norm(position-p)<args.radius*.18 for p in occupied):continue
                    if len(occupied)>=args.max_labels:break
                    occupied.append(position)
                    speed=math.hypot(actor['current']['vx_mps'],actor['current']['vy_mps'])
                    group['labels'].append(group['ax'].text(position[0]+.8,position[1]+.8,
                        f'{actor["class_id"]}_{actor["track_id"]} {speed:.1f} m/s',color=FG,fontsize=7,clip_on=True))
            group['scores']=scores;group['totals']=totals;group['camera']=(center,heading);group['display_actors']=visible
        speed=math.hypot(current_ego['vx_mps'],current_ego['vy_mps']) if current_ego else None
        velocity='—' if speed is None else f'{speed:.1f} m/s'
        footer.set_text(f'{Path(metadata["bag"]["uri"]).stem}   t = {elapsed:.1f} s   ego {velocity}   cutoff {frame["relative_s"]:.2f} s')
        return groups
    return fig,update