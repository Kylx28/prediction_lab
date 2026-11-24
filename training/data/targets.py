"""Quality-segmented future tracker targets; never supplied to input preprocessing."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def identity(row):
    return (row["bag_id"],int(row["reset_index"]),str(row["track_id"]),int(row["generation_start_ns"]))


@dataclass(frozen=True)
class Segment:
    key: tuple
    ordinal: int
    rows: tuple
    times: tuple
    break_before: str | None

    @property
    def segment_id(self):
        return digest([self.key,self.ordinal,self.times[0]])

    def at(self,t,tolerance):
        i=bisect_left(self.times,t)
        candidates=[j for j in (i-1,i) if 0 <= j < len(self.times)]
        if candidates:
            closest=min(candidates,key=lambda j:abs(self.times[j]-t))
            if abs(self.times[closest]-t) <= tolerance:
                row=self.rows[closest]
                return [row['x'],row['y']],"exact" if self.times[closest]==t else "rounded"
        if i==0 or i==len(self.times):return None,"missing"
        a,b=self.rows[i-1],self.rows[i]
        alpha=(t-self.times[i-1])/(self.times[i]-self.times[i-1])
        return [a['x']+alpha*(b['x']-a['x']),a['y']+alpha*(b['y']-a['y'])],"interpolated"


class ReferenceIndex:
    def __init__(self,rows,quality,working_frame):
        self.quality,self.working_frame=quality,working_frame
        self.diagnostics=Counter()
        groups=defaultdict(list)
        seen=set()
        for row in rows:
            key=identity(row)
            stamp=row['observation_time_ns']
            if type(stamp) is not int or stamp < 0:
                raise ValueError("Label timestamps must be nonnegative integers")
            if (key,stamp) in seen:raise ValueError("Duplicate label identity/timestamp")
            seen.add((key,stamp))
            groups[key].append(row)
        self.segments,self.starts={},{}
        for key,values in groups.items():
            values.sort(key=lambda row:row['observation_time_ns'])
            segments=[];current=[];previous=None;pending_reason=None
            def close():
                if current:
                    segments.append(Segment(key,len(segments),tuple(current),
                                            tuple(r['observation_time_ns'] for r in current),pending_reason))
            for row in values:
                invalid=self._invalid(row)
                if invalid:
                    self.diagnostics[invalid]+=1
                    close();current=[];previous=None;pending_reason=invalid
                    continue
                reason=None
                if previous is not None:
                    dt=row['observation_time_ns']-previous['observation_time_ns']
                    if row['class_id']!=previous['class_id']:reason='class_change'
                    elif dt>quality['max_gap_ns']+quality['timestamp_tolerance_ns']:reason='long_gap'
                    else:
                        limit=max(quality['jump_floor_m'],quality['max_speed_mps'].get(row['class_id'],55.)*dt/1e9)
                        if math.hypot(row['x']-previous['x'],row['y']-previous['y'])>limit:reason='position_jump'
                if reason:
                    self.diagnostics[reason]+=1
                    close();current=[];pending_reason=reason
                current.append(row);previous=row
            close()
            self.segments[key]=segments
            self.starts[key]=[s.times[0] for s in segments]
        self.diagnostics['observations']=len(seen)
        self.diagnostics['track_generations']=len(groups)
        self.diagnostics['quality_segments']=sum(len(s) for s in self.segments.values())

    def _invalid(self,row):
        if row['frame_id']!=self.working_frame:return 'wrong_frame'
        if not all(isinstance(row.get(k),(float,int)) and math.isfinite(row[k]) for k in ('x','y','z')):
            return 'invalid_position'
        if row['observation_time_ns']>row['tracking_epoch_ns']+self.quality['timestamp_tolerance_ns']:
            return 'future_observation_stamp'
        if row['class_id'] not in self.quality['max_speed_mps']:return 'unsupported_class'
        return None

    def segment_at(self,key,epoch):
        segments=self.segments.get(key,[])
        tolerance=self.quality['timestamp_tolerance_ns']
        i=bisect_right(self.starts.get(key,[]),epoch+tolerance)-1
        if i>=0 and segments[i].times[0]-tolerance <= epoch <= segments[i].times[-1]+tolerance:
            return segments[i]
        return None


def observed_quality(actor,quality):
    states=[s for s in actor['states'] if s is not None]
    result=dict(history_steps=len(states),motion_bucket='unknown',history_displacement_m=None,
                history_path_length_m=0.,reported_speed_mps=None)
    if not states:return result
    result['history_path_length_m']=sum(math.hypot(b['x']-a['x'],b['y']-a['y']) for a,b in zip(states,states[1:]))
    end=states[-1]
    result['reported_speed_mps']=math.hypot(end['vx_mps'],end['vy_mps'])
    before=[s for s in states if s['time_s']<=-quality['motion_window_s']+1e-9]
    if before:
        start=before[-1]
        displacement=math.hypot(end['x']-start['x'],end['y']-start['y'])
        result.update(history_displacement_m=displacement,
                      motion_bucket='moving' if displacement>=quality['motion_min_displacement_m'] else 'stationary')
    return result


def actor_target(frame,actor,metadata,index,quality):
    steps=quality['future_steps']
    observed=observed_quality(actor,quality)
    result=dict(track_id=actor['track_id'],class_id=metadata.get('class_id','ego'),
                xy_m=[[0.,0.] for _ in range(steps)],valid=[False]*steps,
                train_mask=False,reasons=[],quality=observed,reference_segment_id=None,
                encounter_id=None,valid_future_steps=0,effective_horizon_s=0.)
    if actor.get('is_ego') or actor['track_id']=='AV':
        result['reasons']=['ego_context_only'];return result
    key=(frame.bag_id,frame.reset_index,actor['track_id'],metadata['generation_start_ns'])
    result['encounter_id']=digest(key)
    segment=index.segment_at(key,frame.epoch_ns)
    if observed['history_steps']<quality['min_history_steps']:result['reasons'].append('insufficient_history')
    if segment is None:
        result['reasons'].append('no_reference_segment_at_cutoff');return result
    if result['class_id']!=segment.rows[0]['class_id']:
        result['reasons'].append('reference_class_mismatch');return result
    result['reference_segment_id']=segment.segment_id
    history=[s for s in actor['states'] if s is not None]
    if quality['reject_history_crossing_break'] and segment.break_before and history:
        earliest=frame.epoch_ns+round(history[0]['time_s']*1e9)
        if earliest<segment.times[0]-quality['timestamp_tolerance_ns']:
            result['reasons'].append('history_crosses_quality_break')
    sampling=Counter()
    for i in range(steps):
        xy,method=segment.at(frame.epoch_ns+(i+1)*quality['dt_ns'],quality['timestamp_tolerance_ns'])
        sampling[method]+=1
        if xy is not None:result['xy_m'][i]=xy;result['valid'][i]=True
    count=sum(result['valid'])
    result.update(valid_future_steps=count,effective_horizon_s=count*quality['dt_ns']/1e9,
                  future_sampling=dict(sampling))
    if quality['require_full_future'] and count!=steps:result['reasons'].append('incomplete_future')
    elif count<quality['min_future_steps']:result['reasons'].append('insufficient_future')
    result['train_mask']=not result['reasons']
    return result


def build_scene(frame,index,quality,actor_ids):
    """Inputs are copied/hashable before any future lookup and never modified by it."""
    from copy import deepcopy
    from .bag_reader import input_digest
    payload=deepcopy({k:v for k,v in frame.payload.items() if k!='map_cache_source'})
    input_hash=input_digest(payload)
    actors={actor['track_id']:actor for actor in payload['actors']}
    metadata={actor['track_id']:actor for actor in frame.snapshot['actors']}
    targets=[actor_target(frame,actors[key],metadata.get(key,{}),index,quality) for key in actor_ids]
    assert input_hash==input_digest(payload)
    return dict(schema_version=1,scene_id=digest([frame.bag_id,frame.reset_index,frame.epoch_ns,frame.event_index]),
                bag_id=frame.bag_id,reset_index=frame.reset_index,epoch_ns=frame.epoch_ns,
                available_record_ns=frame.available_record_ns,event_index=frame.event_index,
                input=payload,input_sha256=input_hash,map_metadata=deepcopy(frame.active_map['metadata']),
                targets=dict(frame_id=payload['frame_id'],offsets_s=[(i+1)*quality['dt_ns']/1e9 for i in range(quality['future_steps'])],
                             actor_track_ids=list(actor_ids),actors=targets))
