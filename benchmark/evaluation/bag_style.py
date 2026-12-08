"""Heading-up BEV drawing and metrics for saved bag forecasts."""
import math
from pathlib import Path

import numpy as np

from benchmark.adapters import aligned_edges, clean_points, marking_label, resample
from .bag_motion import continuous_actor, display_frame, fill_display_ego, forecast_layers, usable_pair

BG = '#ffffff'
FG = '#172235'
LANE = '#aab5c3'
WHITE_MARKING = '#667588'
MARKING_COLORS = {'WHITE': WHITE_MARKING, 'YELLOW': '#ac7819', 'BLUE': '#3d6d9b'}
MARKING_STROKES = {
    'SOLID': ('solid',), 'DASHED': ('dashed',),
    'DOUBLE_SOLID': ('solid', 'solid'), 'DOUBLE_DASH': ('dashed', 'dashed'),
    'SOLID_DASH': ('solid', 'dashed'), 'DASH_SOLID': ('dashed', 'solid'),
}
LEGEND_BACKGROUND = '#f8fafc'
LEGEND_EDGE = '#d5dde7'
TRUTH = '#27384d'
CONSENSUS = '#a52382'
EGO = '#00738c'
EGO_FILL = '#e3f8fd'
GOOD = '#16844b'
MEDIUM = '#b58100'
BAD = '#bc2d37'
UNKNOWN = '#697587'
METRIC_RADIUS_M = 50.
CLASS_COLORS = dict(car='#9c5d00', truck='#9c5d00', trailer='#9c5d00', vehicle='#9c5d00',
                    bus='#a83d19', pedestrian='#185d91', bicycle='#087459', cyclist='#087459',
                    motorcycle='#783b73', motorcyclist='#783b73')
DISPLAY_NAMES = dict(original='Pretrained SIMPL (AV2)', finetuned='Fine-tuned SIMPL',
                     autoware='Autoware SIMPL', centerline='Centerline', cv='CV (unfiltered)',
                     recorded='Recorded predictions')


def camera_transform(points,center,heading,heading_up=True):
    points=np.asarray(points,dtype=float).reshape(-1,2)-center
    if not heading_up:return points
    s,c=math.sin(heading),math.cos(heading)
    return points@np.array([[s,c],[-c,s]])


def path_points(points):
    return np.array([[np.nan, np.nan] if point is None else point for point in points], dtype=float).reshape(-1, 2)


def _actor_box(actor):
    state = actor['current']
    length, width = actor['size'][:2]
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*[max(length, .5)/2, max(width, .4)/2]
    c, s = math.cos(state['heading_rad']), math.sin(state['heading_rad'])
    return corners @ np.array([[c, s], [-s, c]]) + [state['x'], state['y']]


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
    distances=np.linalg.norm(paths[0]-target,axis=-1)
    return dict(top_ade=float(distances.mean()),top_fde=float(distances[-1]))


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


def metric_series(frames, name, args):
    """Accumulate top-1 metrics once per stored cutoff."""
    totals = dict(n=0, top_ade=0., top_fde=0., top_miss=0)
    result = []
    for frame in frames:
        state, _ = _view_state(frame, args.track_id)
        timestamp = frame['relative_s']
        in_clip = args.start-1e-9 <= timestamp <= args.start+args.duration+1e-9 and not frame.get('display_only')
        scores = {}
        for actor in frame['actors']:
            key = actor['track_id']
            if args.track_id is not None and key != str(args.track_id):
                continue
            reference = frame['reference'].get(key, [])
            score = score_modes(frame['predictions'].get(name, {}).get(key, []), reference, args.horizon)
            if score is None:
                continue
            scores[key] = score
            current = actor['current']
            if in_clip and math.hypot(current['x']-state['x'], current['y']-state['y']) <= METRIC_RADIUS_M:
                totals['n'] += 1
                totals['top_ade'] += score['top_ade']
                totals['top_fde'] += score['top_fde']
                totals['top_miss'] += score['top_fde'] > 2.
        result.append((scores, dict(totals)))
    return result


def _ground_points(lane, key):
    return clean_points(dict(point, z=0.) for point in lane.get(key, []))


def lane_centerlines(lanes):
    """Use a stored centerline or derive it from aligned, arc-length sampled boundaries."""
    result = []
    for lane in lanes.values():
        center = _ground_points(lane, 'centerline')
        if len(center) < 2:
            left = _ground_points(lane, 'left_lane_boundary')
            right = _ground_points(lane, 'right_lane_boundary')
            if len(left) < 2 or len(right) < 2:
                continue
            left, right = aligned_edges(left, right)
            center = (np.asarray(resample(left, 20)) + np.asarray(resample(right, 20)))/2
        result.append(np.asarray(center)[:, :2])
    return result


def _double_marking_offset(points):
    tangents = np.diff(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    directions = np.vstack((tangents[0], tangents[:-1] + tangents[1:], tangents[-1]))
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return .16 * np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 1e-9)


def lane_markings(lanes):
    """Draw shared boundaries once and use their recorded marking styles."""
    unique = {}
    for lane in lanes.values():
        for side in ('left', 'right'):
            mark = lane.get(f'{side}_lane_mark_type') or 'UNKNOWN'
            if mark == 'NONE':
                continue
            points = tuple(point[:2] for point in _ground_points(lane, f'{side}_lane_boundary'))
            if len(points) < 2:
                continue
            pattern = marking_label(mark)
            strokes = MARKING_STROKES.get(pattern, ('solid',))
            reversed_points = points[::-1]
            if reversed_points < points:
                points, strokes = reversed_points, strokes[::-1]
            color = MARKING_COLORS.get(mark.rsplit('_', 1)[-1], LANE if pattern == 'UNKNOWN' else WHITE_MARKING)
            if points not in unique or unique[points][0] == 'UNKNOWN':
                unique[points] = (pattern, color, strokes)

    result = []
    for points, (_, color, strokes) in unique.items():
        xy = np.asarray(points)
        if len(strokes) == 1:
            result.append((xy, color, strokes[0]))
        else:
            offset = _double_marking_offset(xy)
            result.extend(((xy + offset, color, strokes[0]), (xy - offset, color, strokes[1])))
    return result


def _legend(axis, show_consensus):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    entries = [Patch(facecolor=CLASS_COLORS[kind], alpha=.7, label=kind)
               for kind in ('vehicle', 'bus', 'pedestrian', 'cyclist', 'motorcyclist')]
    entries.append(Line2D([], [], color=UNKNOWN, linewidth=3., label='mode (opacity, width = probability)'))
    if show_consensus:
        entries.append(Line2D([], [], color=CONSENSUS, linewidth=2.6, linestyle=(0, (5, 2)), marker='o',
                              markerfacecolor='none', label=r'consensus mode $j^*$'))
    entries.extend([
        Line2D([], [], color=WHITE_MARKING, linewidth=1., label='lane marking'),
        Line2D([], [], color=TRUTH, linewidth=1., linestyle=(0, (4, 3)), label='tracker future (pseudo GT)'),
        Patch(facecolor='none', edgecolor=GOOD, linewidth=2.2, label='top mode < 1 m off'),
        Patch(facecolor='none', edgecolor=MEDIUM, linewidth=2.2, label='top mode 1–3 m off'),
        Patch(facecolor='none', edgecolor=BAD, linewidth=2.2, label='top mode > 3 m off'),
        Line2D([], [], marker='^', color='none', markerfacecolor=EGO_FILL, markeredgecolor=EGO,
               markersize=11, label='ego'),
    ])
    legend = axis.legend(handles=entries, loc='lower left', fontsize=10.5, ncol=2,
                         columnspacing=1.2, framealpha=.95, facecolor=LEGEND_BACKGROUND, edgecolor=LEGEND_EDGE,
                         labelcolor=FG, borderpad=.5, labelspacing=.3)
    legend.set_zorder(20)
    return legend


def _mode_path(mode, current, horizon):
    values = np.asarray(mode['xy_m'], dtype=float)
    times = mode['start_s'] + np.arange(len(values))*mode['dt_s']
    values = values[times <= horizon+1e-6]
    if len(values) and mode['start_s'] > 0:
        values = np.vstack(([current['x'], current['y']], values))
    return values


def _forecast_artists(group, chosen, layers, frames, index, frame, args, local):
    from matplotlib.colors import to_rgba

    paths, colors, widths = [], [], []
    truths, truth_colors = [], []
    selected, ends, selected_colors = [], [], []
    actors = {actor['track_id']: actor for actor in frame['actors']}
    previous = frames[index-1] if len(layers) == 2 else None
    old_actors = {actor['track_id']: actor for actor in previous['actors']} if previous else {}
    name = group['name']
    points_per_metre = group['ax'].get_window_extent().width*72/(group['ax'].figure.dpi*2*args.radius)
    for displayed in chosen:
        key = displayed['track_id']
        current = actors[key]
        old = old_actors.get(key)
        can_fade = (old is not None and continuous_actor(old, current, frame['relative_s']-previous['relative_s'])
                    and previous['predictions'].get(name, {}).get(key)
                    and frame['predictions'].get(name, {}).get(key))
        for source, weight in layers if can_fade else [(frame, 1.)]:
            if weight <= 0:
                continue
            actor = old if source is previous else current
            state = actor['current']
            candidates = ranked_modes(source['predictions'].get(name, {}).get(key, []))
            rendered = [(mode['probability'], _mode_path(mode, state, args.horizon)) for mode in candidates]
            rendered = [(probability, values) for probability, values in rendered if len(values)]
            reference = source['reference'].get(key)
            if reference and (rendered or name == 'recorded'):
                truths.append(local(path_points(reference[:round(args.horizon*10)+1])))
                truth_colors.append(to_rgba(TRUTH, .9*weight))
            if not rendered:
                continue
            drawn = [(p, path) for rank, (p, path) in enumerate(rendered[:args.top_k])
                     if rank == 0 or p >= args.min_probability]
            base = CLASS_COLORS.get(actor['class_id'].lower(), UNKNOWN)
            start = np.array([state['x'], state['y']])
            speed = math.hypot(state['vx_mps'], state['vy_mps'])
            stationary = speed < .5 and all(np.linalg.norm(path[-1]-start) < 2. for _, path in drawn)
            for probability, values in drawn:
                paths.append(local(values))
                opacity = .15 if stationary else .25 + .75*probability
                colors.append(to_rgba(base, opacity*weight))
                widths.append(2*(.06 + .24*probability)*points_per_metre)

            if args.top_k > 1:
                probabilities, all_paths = zip(*rendered)
                # Consensus only uses endpoints, which can come from differently sampled modes.
                endpoints = np.array([path[-1:] for path in all_paths])
                choice = consensus_index(endpoints, probabilities)
                values = local(all_paths[choice])
                selected.append(values)
                ends.append(values[-1])
                selected_colors.append(to_rgba(CONSENSUS, .95*weight))

    group['forecast'].set_segments(paths)
    group['forecast'].set_colors(colors)
    group['forecast'].set_linewidths(widths)
    group['reference'].set_segments(truths)
    group['reference'].set_colors(truth_colors)
    group['consensus'].set_segments(selected)
    group['consensus'].set_colors(selected_colors)
    group['endpoints'].set_offsets(np.asarray(ends).reshape(-1, 2))
    group['endpoints'].set_edgecolors(selected_colors)


def _top1_text(totals):
    n = totals['n']
    if not n:
        return 'Top-1   ADE n/a   FDE n/a   Miss rate n/a'
    return (f'Top-1   ADE {totals["top_ade"]/n:.2f} m   FDE {totals["top_fde"]/n:.2f} m'
            f'   Miss rate {totals["top_miss"]/n:.0%}')


def create_scene(metadata, frames, args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import to_rgba

    names = list(metadata['models'])
    panel_count = len(names)
    figure = plt.figure(figsize=(9.6*panel_count, 10.8), dpi=args.dpi, facecolor=BG)
    metrics = {name: metric_series(frames, name, args) for name in names}
    labels = dict(item.split('=', 1) for item in args.model_label)
    indices = {frame['epoch_ns']: i for i, frame in enumerate(frames)}
    sample_hz = metadata['sample_hz']
    display_frames = fill_display_ego(frames, sample_hz)
    footer = figure.text(.5, .022, '', ha='center', va='center', color=FG, fontsize=22)
    groups = []
    for i, name in enumerate(names):
        axis = figure.add_axes([i/panel_count, .115, 1/panel_count, .815])
        axis.set(facecolor=BG, xlim=(-args.radius, args.radius), ylim=(-args.radius, args.radius),
                 aspect='equal', xticks=[], yticks=[])
        axis.apply_aspect()
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title(labels.get(name, DISPLAY_NAMES.get(name, name)), color=FG, fontsize=26, pad=10)

        lanes = LineCollection([], colors=LANE, linewidths=.65, alpha=.65, zorder=1)
        markings = LineCollection([], linewidths=1., alpha=.85, zorder=1.1)
        objects = PolyCollection([], edgecolors='none', zorder=3)
        fronts = LineCollection([], linewidths=2., zorder=3.1)
        reference = LineCollection([], linewidths=1., linestyles=(0, (4, 3)), zorder=5)
        forecast = LineCollection([], capstyle='round', zorder=6)
        consensus = LineCollection([], linewidths=2.6, linestyles=(0, (5, 2)), zorder=6.4)
        endpoints = axis.scatter([], [], s=81, facecolors='none', linewidths=1., zorder=6.5)
        outlines = PolyCollection([], facecolors='none', linewidths=2.6, zorder=7)
        ego = PolyCollection([], facecolors=EGO_FILL, edgecolors=EGO, linewidths=2.5, zorder=8)
        for artist in (lanes, markings, objects, fronts, reference, forecast, consensus, outlines, ego):
            axis.add_collection(artist)
        legend = _legend(axis, show_consensus=args.top_k > 1)
        metric_label = figure.text((i+.5)/panel_count, .075, '', ha='center', va='center', color=FG, fontsize=15)
        groups.append(dict(ax=axis, name=name, lanes=lanes, markings=markings,
                           objects=objects, fronts=fronts, reference=reference,
                           forecast=forecast, consensus=consensus, endpoints=endpoints, outlines=outlines,
                           ego=ego, legend=legend, metric_label=metric_label, labels=[]))

    previous_map = None
    centerlines = []
    marking_paths = []
    ego_arrow = np.array([[0., 3.25], [1.6, -2.25], [0., -1.25], [-1.6, -2.25]])

    def update(frame, elapsed):
        nonlocal previous_map, centerlines, marking_paths
        index = indices[frame['epoch_ns']]
        visual = display_frame(display_frames, index, elapsed, args, sample_hz)
        center, heading = camera_pose(display_frames, index, elapsed, args, sample_hz)
        heading_up = args.camera == 'heading-up'

        def local(points):
            return camera_transform(points, center, heading, heading_up)

        lanes = frame['lanes']
        if lanes is not previous_map and lanes != previous_map:
            centerlines = lane_centerlines(lanes)
            markings = lane_markings(lanes)
            marking_paths = [points for points, _, _ in markings]
            colors = [color for _, color, _ in markings]
            styles = [style for _, _, style in markings]
            for group in groups:
                group['markings'].set_color(colors)
                group['markings'].set_linestyle(styles or 'solid')
        previous_map = lanes
        local_lanes = [local(points) for points in centerlines]
        local_markings = [local(points) for points in marking_paths]
        visible = [actor for actor in visual['actors']
                   if np.linalg.norm(local([[actor['current']['x'], actor['current']['y']]])[0]) <= args.radius+10.]
        chosen = [actor for actor in visible if args.track_id is None or actor['track_id'] == str(args.track_id)]
        corners = [local(_actor_box(actor)) for actor in visible]
        box_colors = [CLASS_COLORS.get(actor['class_id'].lower(), UNKNOWN) for actor in visible]
        # Blending successive cutoffs would draw two paths even in top-1 mode.
        layers = forecast_layers(frames, index, elapsed, args, sample_hz) if args.top_k > 1 else [(frame, 1.)]
        ego_state = visual['ego']
        ego_box = []
        if ego_state is not None:
            if args.track_id is None and args.smooth_camera:
                position, angle = center, heading
            else:
                position, angle = np.array([ego_state['x'], ego_state['y']]), ego_state['heading_rad']
            s, c = math.sin(angle), math.cos(angle)
            ego_box = [local(ego_arrow @ np.array([[s, -c], [c, s]]) + position)]

        for group in groups:
            scores, totals = metrics[group['name']][index]
            group['lanes'].set_segments(local_lanes)
            group['markings'].set_segments(local_markings)
            group['objects'].set_verts(corners)
            group['objects'].set_facecolors([to_rgba(color, .55) for color in box_colors])
            # The second and third corners form the front edge.
            group['fronts'].set_segments([points[1:3] for points in corners])
            group['fronts'].set_colors(box_colors)
            scored = [(points, error_color(scores[actor['track_id']])) for actor, points in zip(visible, corners)
                      if actor['track_id'] in scores]
            group['outlines'].set_verts([points for points, _ in scored])
            group['outlines'].set_edgecolors([color for _, color in scored])
            group['ego'].set_verts(ego_box)
            _forecast_artists(group, chosen, layers, frames, index, frame, args, local)

            group['metric_label'].set_text(_top1_text(totals))
            group.update(totals=totals, camera=(center, heading))
            for label in group['labels']:
                label.remove()
            group['labels'] = []
            if args.show_labels:
                ordered = sorted(chosen, key=lambda actor: math.hypot(
                    actor['current']['x']-center[0], actor['current']['y']-center[1]))
                for actor in ordered[:args.max_labels]:
                    state = actor['current']
                    x, y = local([[state['x'], state['y']]])[0]
                    speed = math.hypot(state['vx_mps'], state['vy_mps'])
                    group['labels'].append(group['ax'].text(x+.6, y+.6, f'{actor["track_id"]} {speed:.1f} m/s',
                                                          color=FG, fontsize=8, zorder=9, clip_on=True))
        speed = f'{math.hypot(ego_state["vx_mps"], ego_state["vy_mps"]):.1f} m/s' if ego_state else 'n/a'
        footer.set_text(f'{Path(metadata["bag"]["uri"]).stem}   t = {elapsed:.1f} s   ego {speed}')
        return groups

    return figure, update
