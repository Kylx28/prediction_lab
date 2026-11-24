"""Explicit session or temporal-block assignments with documented validation scope."""
from collections import Counter, defaultdict
from fnmatch import fnmatch

PARTITIONS={'train','val','test','unassigned'}
VALIDATION_SCOPES={'independent_sessions','same_drive_temporal_holdout'}


def assign_bags(bag_ids,plan):
    if plan.get('schema_version')!=1 or type(plan.get('reviewed')) is not bool:
        raise ValueError('Split plan needs schema_version 1 and an explicit reviewed flag')
    if not plan.get('groups'):raise ValueError('Session groups must be explicit')
    if plan.get('validation_scope','independent_sessions') not in VALIDATION_SCOPES:
        raise ValueError('Unknown validation scope')
    assignments={}
    for bag in bag_ids:
        matches=[]
        for group,spec in plan['groups'].items():
            if spec.get('split') not in PARTITIONS:raise ValueError(f'Invalid split for {group}')
            if any(fnmatch(bag,pattern) for pattern in spec['bag_patterns']):matches.append((group,spec['split']))
        if len(matches)!=1:raise ValueError(f'Bag must belong to exactly one session group: {bag}; {matches}')
        assignments[bag]=dict(session_group=matches[0][0],split=matches[0][1])
    if plan['reviewed'] and not plan.get('review_notes','').strip():
        raise ValueError('Reviewed plans must record session review notes')
    return assignments


def validate_membership(records,assignments,plan=None):
    """A bag's complete history/future windows and actor encounters stay together."""
    groups=defaultdict(set)
    for row in records:
        expected=assignments[row['bag_id']]
        if row['split']!=expected['split'] or row['session_group']!=expected['session_group']:
            raise ValueError('Scene assignment differs from its whole-bag session assignment')
        groups[row['session_group']].add(row['split'])
    if any(len(s)>1 for s in groups.values()):raise ValueError('A session crosses partitions')
    scope=(plan or {}).get('validation_scope','independent_sessions')
    temporal={}
    if scope=='same_drive_temporal_holdout':
        ranges={}
        for split in ('train','val','test'):
            selected=[r for r in records if r['split']==split]
            if selected:ranges[split]=dict(start_ns=min(r['history_start_ns'] for r in selected),
                                           end_ns=max(r['future_end_ns'] for r in selected))
        minimum=(plan or {}).get('minimum_temporal_gap_s',0.)
        if not isinstance(minimum,(int,float)) or not 0<=minimum<float('inf'):
            raise ValueError('Invalid minimum temporal gap')
        gaps={}
        partitions=[s for s in ('train','val','test') if s in ranges]
        for left,right in zip(partitions,partitions[1:]):
            gap=(ranges[right]['start_ns']-ranges[left]['end_ns'])/1e9
            if gap<minimum:raise ValueError('Temporal split history/future windows overlap or violate the required buffer')
            gaps[left+'_to_'+right]=gap
        temporal=dict(observed_window_ranges=ranges,observed_window_gaps_s=gaps,minimum_temporal_gap_s=minimum)
    return dict(whole_bag_assignment=True,whole_session_assignment=scope=='independent_sessions',
                whole_temporal_block_assignment=scope=='same_drive_temporal_holdout',
                validation_scope=scope,
                overlapping_windows_across_splits=False,
                note=('Same-drive temporal blocks; physical actors and locations can recur across partitions'
                      if scope=='same_drive_temporal_holdout' else
                      'Based on declared session identities; repeated physical encounters across independently named sessions still require human review'),
                **temporal)


def split_readiness(plan,counts):
    reasons=[]
    if not plan['reviewed']:reasons.append('session_split_review_required')
    if counts.get('unassigned',0):reasons.append('unassigned_scenes')
    if not counts.get('train',0):reasons.append('no_training_scenes')
    scope=plan.get('validation_scope','independent_sessions')
    if scope not in VALIDATION_SCOPES:raise ValueError('Unknown validation scope')
    if not counts.get('val',0):reasons.append('no_independent_validation_scenes' if scope=='independent_sessions' else 'no_validation_scenes')
    return dict(training_ready=not reasons,blocking_reasons=reasons,
                validation_scope=scope,independent_validation=scope=='independent_sessions',
                final_test_available=bool(counts.get('test',0)))


def sampling_weights(rows):
    """Training-only weights balance class/motion buckets and repeated encounters."""
    selected=[r for r in rows if r['split']=='train']
    repetitions=Counter((r['class_id'],r['motion_bucket'],r['encounter_id']) for r in selected)
    encounters=defaultdict(set)
    for cls,motion,encounter in repetitions:encounters[cls,motion].add(encounter)
    weights={}
    for row in selected:
        bucket=(row['class_id'],row['motion_bucket'])
        key=(*bucket,row['encounter_id'])
        weights[row['sample_id']]=1/(len(encounters[bucket])*repetitions[key])
    scale=len(weights)/sum(weights.values()) if weights else 1.
    return {key:value*scale for key,value in weights.items()}
