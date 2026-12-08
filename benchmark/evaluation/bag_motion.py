"""Display-only motion interpolation and cross-fades of actual forecast snapshots."""
import math
import numpy as np


def blend_state(before,after,alpha):
    result=dict(before)
    for key in ('x','y','z','vx_mps','vy_mps','vz_mps'):
        if key in before and key in after:result[key]=before[key]+alpha*(after[key]-before[key])
    delta=after['heading_rad']-before['heading_rad']
    result['heading_rad']=before['heading_rad']+alpha*math.atan2(math.sin(delta),math.cos(delta))
    return result


def fill_display_ego(frames, sample_hz):
    """Fill missing ego poses for drawing, using poses from the same clock epoch."""
    display = list(frames)
    index = 0
    while index < len(frames):
        if frames[index]['ego'] is not None:
            index += 1
            continue

        start = index
        reset = frames[start]['reset_index']
        while index < len(frames) and frames[index]['reset_index'] == reset and frames[index]['ego'] is None:
            index += 1

        before = frames[start-1] if start and frames[start-1]['reset_index'] == reset else None
        after = frames[index] if index < len(frames) and frames[index]['reset_index'] == reset else None
        anchor = before if before is not None else after
        if anchor is None:
            continue

        # A missing cutoff can leave a longer gap than adjacent display frames.
        gap = after['relative_s'] - before['relative_s'] if before is not None and after is not None else 0.
        interpolate = 0 < gap <= max(.5, 2.5/sample_hz)
        for i in range(start, index):
            ego = anchor['ego']
            if interpolate:
                alpha = (frames[i]['relative_s'] - before['relative_s'])/gap
                ego = blend_state(before['ego'], after['ego'], alpha)
            display[i] = dict(frames[i], ego=ego)
    return display


def same_track(before,after):
    return (before['track_id']==after['track_id'] and before['class_id']==after['class_id']
            and before['generation_start_ns']==after['generation_start_ns'])


def usable_pair(before,after,sample_hz):
    dt=after['relative_s']-before['relative_s']
    return 0<dt<=max(.25,2.5/sample_hz) and before['reset_index']==after['reset_index']


def continuous_actor(before,after,dt):
    if not same_track(before,after):return False
    history=after.get('history',[])
    # Dense cached observation grids expose tracking gaps even when inference
    # snapshots are farther apart (e.g. a model rendered at only 2 Hz).
    if len(history)==50:
        count=min(50,max(2,round(dt/.1)+1))
        if any(state is None for state in history[-count:]):return False
    return True


def display_frame(frames,index,elapsed,args,sample_hz):
    """Interpolate observed boxes/ego; retain actual forecast/reference snapshots."""
    before=frames[index]
    if not getattr(args,'smooth_motion',False):return before
    after=frames[index+1] if index+1<len(frames) else None
    pair=after is not None and usable_pair(before,after,sample_hz)
    dt=after['relative_s']-before['relative_s'] if pair else 0.
    alpha=float(np.clip((elapsed-before['relative_s'])/dt,0,1)) if pair else 0.
    next_actors={a['track_id']:a for a in after['actors']} if pair else {}
    actors=[]
    for actor in before['actors']:
        other=next_actors.get(actor['track_id'])
        continuous=other is not None and continuous_actor(actor,other,dt)
        if continuous:
            actor=dict(actor,current=blend_state(actor['current'],other['current'],alpha),
                size=[(1-alpha)*a+alpha*b for a,b in zip(actor['size'],other['size'])])
        actors.append(actor)
    ego=before['ego']
    if pair and ego is not None and after['ego'] is not None:ego=blend_state(ego,after['ego'],alpha)
    return dict(before,actors=actors,ego=ego)


def forecast_layers(frames,index,elapsed,args,sample_hz):
    """Fade between real snapshots; no path morphing, mode matching or lookahead."""
    current=frames[index]
    duration=getattr(args,'forecast_fade',0.)
    if index==0 or duration<=0:return [(current,1.)]
    previous=frames[index-1]
    if not usable_pair(previous,current,sample_hz):return [(current,1.)]
    duration=min(duration,(current['relative_s']-previous['relative_s'])*.8)
    progress=float(np.clip((elapsed-current['relative_s'])/duration,0,1))
    if progress>=1:return [(current,1.)]
    return [(previous,1-progress),(current,progress)]
