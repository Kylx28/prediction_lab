#!/usr/bin/env python3
"""Portable live ROS 2 SIMPL latency benchmark. Run --help for examples."""
import argparse
from collections import Counter
import csv
import glob
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

SCRIPT = Path(__file__).resolve()
OPTIMIZATIONS = {'history', 'construction', 'top1'}
STAGES = ('preprocess_ms', 'transfer_ms', 'inference_ms', 'postprocess_ms',
          'serialization_ms', 'worker_ms', 'queue_wait_ms')
MANAGED = {'use_sim_time', 'python_executable', 'checkpoint_path', 'device', 'timing_output',
           'preprocessing_optimizations', 'skip_inactive_history', 'optimize_output_construction',
           'publish_top1_only', 'profile_preprocessing', 'tracking_topic', 'odometry_topic',
           'map_topic', 'predicted_objects_topic', 'inference_enabled', 'parked_vehicle_override'}


def save(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return dict(n=len(values), mean=statistics.mean(values), p50=statistics.median(values),
                p95=values[math.ceil(.95*len(values))-1], p99=values[math.ceil(.99*len(values))-1],
                maximum=values[-1])


def configurations(values):
    result = []
    for value in values or ['baseline=none', 'all=history,construction,top1']:
        name, separator, flags = value.partition('=')
        if not separator or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name):
            raise ValueError('Use --config NAME=none or NAME=history,construction,top1')
        selected = set(flags.split(','))
        if selected == {'all'}:
            selected = set(OPTIMIZATIONS)
        elif selected == {'none'}:
            selected = set()
        if not selected <= OPTIMIZATIONS:
            raise ValueError('Unknown optimization: '+','.join(sorted(selected-OPTIMIZATIONS)))
        if any(c['name'] == name for c in result):
            raise ValueError('Duplicate configuration name: '+name)
        result.append(dict(name=name, optimizations=sorted(selected)))
    return result


def select_bags(patterns, root=None):
    selected = []
    for pattern in patterns:
        candidate = Path(pattern).expanduser()
        if root and not candidate.is_absolute():
            candidate = Path(root).expanduser()/candidate
        matches = sorted(glob.glob(str(candidate)))
        if not matches:
            raise ValueError('No bag matches: '+str(candidate))
        for match in matches:
            path = Path(match).resolve()
            if not (path.is_file() and path.suffix in {'.mcap', '.db3'} or
                    path.is_dir() and (path/'metadata.yaml').is_file()):
                raise ValueError('Expected an MCAP/SQLite file or ROS bag directory: '+str(path))
            if path not in selected:
                selected.append(path)
    # Reject reading the same file through both its bag directory and file path.
    for path in selected:
        if path.is_file() and any(parent in selected for parent in path.parents):
            raise ValueError('Select the bag directory OR its file, not both: '+str(path))
    return [str(path) for path in selected]


def executable(value):
    resolved = shutil.which(value)
    if resolved is None:
        raise ValueError('Executable not found: '+value)
    return str(Path(resolved).absolute())  # Preserve venv symlinks/interpreter identity.


def make_plan(args):
    if os.name != 'posix':
        raise ValueError('Run this script inside Linux/WSL with ROS sourced.')
    for field in ('rate', 'startup_timeout', 'clock_hz'):
        if not math.isfinite(getattr(args, field)) or getattr(args, field) <= 0:
            raise ValueError(field+' must be positive and finite')
    for field in ('start_offset', 'warmup', 'settle_after_first', 'trim_end'):
        if not math.isfinite(getattr(args, field)) or getattr(args, field) < 0:
            raise ValueError(field+' must be finite and nonnegative')
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        raise ValueError('duration must be positive')
    if args.repeats < 1 or args.read_ahead < 1:
        raise ValueError('repeats and read-ahead must be positive integers')
    if not args.ready_text:
        raise ValueError('ready-text must identify model readiness in the node log')
    checkpoint = Path(args.checkpoint).expanduser().resolve(strict=True)
    if not checkpoint.is_file():
        raise ValueError('Checkpoint must be a file')
    common = {}
    for value in args.launch_arg:
        name, separator, text = value.partition('=')
        if not separator or not name or name in MANAGED or name in common:
            raise ValueError('Invalid/duplicate/managed --launch-arg: '+value)
        common[name] = text
    settings = dict(package=args.package, launch=args.launch, checkpoint=str(checkpoint), device=args.device,
        python=executable(args.python_executable or sys.executable),
        observer_python=executable(args.observer_python or sys.executable),
        rate=args.rate, duration=args.duration, start_offset=args.start_offset, warmup=args.warmup,
        settle_after_first=args.settle_after_first, trim_end=args.trim_end, startup_timeout=args.startup_timeout,
        ready_text=args.ready_text, read_ahead=args.read_ahead, clock_hz=args.clock_hz,
        profile_preprocessing=args.profile_preprocessing, parking=args.parking, launch_args=common,
        topics=dict(tracking=args.tracking_topic, prediction=args.prediction_topic, diagnostics=args.diagnostics_topic,
                    map=args.map_topic, odometry=args.odometry_topic, tf='/tf', tf_static='/tf_static'))
    for topic in settings['topics'].values():
        if not topic.startswith('/'):
            raise ValueError('Topic names must be absolute: '+topic)
    bags = select_bags(args.bags, args.bag_root)
    configs = configurations(args.config)
    config_args = {c['name']: {} for c in configs}
    for value in getattr(args, 'config_launch_arg', []):
        name, separator, argument = value.partition(':')
        key, equals, text = argument.partition('=')
        if (not separator or name not in config_args or not equals or not key or
                key in MANAGED or key in config_args[name]):
            raise ValueError('Invalid/duplicate/managed --config-launch-arg: '+value)
        config_args[name][key] = text
    jobs = []
    for index, bag in enumerate(bags):
        slug = re.sub(r'[^A-Za-z0-9_-]', '_', Path(bag).stem)
        for repeat in range(args.repeats):
            order = configs if (index+repeat) % 2 == 0 else list(reversed(configs))
            for config in order:
                jobs.append(dict(name=f'bag{index+1:02d}_{slug}__r{repeat+1}_{config["name"]}',
                    bag=bag, bag_index=index, repetition=repeat+1, configuration=config['name'],
                    optimizations=config['optimizations'], launch_args=config_args[config['name']],
                    domain=args.domain_base+len(jobs)))
    if args.domain_base < 0 or jobs[-1]['domain'] > 232:
        raise ValueError('ROS domains must be 0–232; reduce --domain-base for this many runs')
    return dict(schema_version=1, settings=settings, configurations=configs, jobs=jobs)


def launch_arguments(settings, job, directory):
    enabled = set(job['optimizations'])
    values = dict(settings['launch_args'])
    values.update(job.get('launch_args', {}))
    values.update(use_sim_time='true', inference_enabled='true', python_executable=settings['python'],
        checkpoint_path=settings['checkpoint'], device=settings['device'], timing_output=str(directory/'timing.csv'),
        preprocessing_optimizations=str('history' in enabled).lower(),
        skip_inactive_history=str('history' in enabled).lower(),
        optimize_output_construction=str('construction' in enabled).lower(),
        publish_top1_only=str('top1' in enabled).lower(),
        profile_preprocessing=str(settings['profile_preprocessing']).lower(),
        parked_vehicle_override=str(settings['parking']).lower(),
        tracking_topic=settings['topics']['tracking'], odometry_topic=settings['topics']['odometry'],
        map_topic=settings['topics']['map'], predicted_objects_topic=settings['topics']['prediction'])
    return ['ros2', 'launch', settings['package'], settings['launch']]+[k+':='+v for k,v in values.items()]


def playback_command(settings, job):
    command = ['ros2', 'bag', 'play', job['bag'], '--clock', str(settings['clock_hz']),
        '--rate', str(settings['rate']), '--read-ahead-queue-size', str(settings['read_ahead']),
        '--disable-keyboard-controls', '--delay', '1']
    if settings['start_offset']:
        command += ['--start-offset', str(settings['start_offset'])]
    if settings['duration'] is not None:
        command += ['--playback-duration', str(settings['duration'])]
    return command+['--topics']+[settings['topics'][k] for k in ('tracking','map','odometry','tf','tf_static')]


def bag_info(path, topics):
    import rosbag2_py
    source = Path(path)
    storage = {'.mcap':'mcap', '.db3':'sqlite3'}.get(source.suffix, '') if source.is_file() else ''
    info = rosbag2_py.Info().read_metadata(path, storage)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage), rosbag2_py.ConverterOptions('',''))
    declared = {t.name:t.type for t in reader.get_all_topics_and_types()}
    for role in ('tracking','map','odometry'):
        if topics[role] not in declared:
            raise ValueError(f'{path}: missing {role} topic {topics[role]}')
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topics['tracking']]))
    if not reader.has_next():
        raise ValueError(path+': no actual tracking records (regardless of metadata counts)')
    return dict(duration_s=info.duration.nanoseconds/1e9, topics=declared)


def source_hashes(package):
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.origin:
        return {}
    root = Path(spec.origin).resolve().parent
    return {str(p):digest(p) for p in root.rglob('*.py') if '__pycache__' not in p.parts}


def environment(plan):
    settings = plan['settings']
    if shutil.which('ros2') is None:
        raise ValueError('ros2 not found; source ROS and the built workspace first')
    import rclpy  # Verify the driver environment is ROS-compatible before launching jobs.
    from autoronto_msgs.msg import TrackedObjectArray
    bags = {p:bag_info(p, settings['topics']) for p in dict.fromkeys(j['bag'] for j in plan['jobs'])}
    for path, info in bags.items():
        if settings['start_offset'] >= info['duration_s']:
            raise ValueError('start-offset is beyond bag duration: '+path)
    probe=subprocess.run([settings['python'],'-c',
        'import sys,json,rclpy,torch,numpy,shapely; print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,numpy=numpy.__version__,shapely=shapely.__version__)))'],
        capture_output=True,text=True,timeout=60)
    if probe.returncode:
        raise ValueError('Model Python lacks compatible ROS/inference dependencies:\n'+probe.stderr)
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.used,utilization.gpu', '--format=csv'],
                         capture_output=True, text=True, timeout=10).stdout if shutil.which('nvidia-smi') else 'unavailable'
    return dict(checkpoint_sha256=digest(Path(settings['checkpoint'])), sources=source_hashes('simpl_original'),
                model_python_versions=probe.stdout.strip(),
                script_sha256=digest(SCRIPT), bags=bags, gpu=gpu, driver_python=sys.executable,
                ros_distro=os.environ.get('ROS_DISTRO'), created_unix_s=time.time())


def stop(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def observe(directory, topics):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from autoronto_msgs.msg import TrackedObjectArray,PredictedObjectArray
    from diagnostic_msgs.msg import DiagnosticArray
    rclpy.init();node=Node('simpl_benchmark_observer')
    with (directory/'observations.jsonl').open('w', buffering=1) as stream:
        def received(role, message):
            row=dict(role=role, wall_ns=time.perf_counter_ns(),
                     epoch_ns=int(message.header.stamp.sec)*1_000_000_000+int(message.header.stamp.nanosec))
            if role in ('tracking','prediction'):
                row['objects']=len(message.objects)
            if role=='prediction':
                row['published_track_ids']=sorted(o.track_id for o in message.objects)
                row['trajectory_counts']=[len(o.trajectories) for o in message.objects]
                row['stationary_track_ids']=sorted(o.track_id for o in message.objects
                    if len(o.trajectories)==1 and o.trajectories[0].probability==1. and o.trajectories[0].states
                    and all((s.x,s.y,s.yaw)==(o.trajectories[0].states[0].x,o.trajectories[0].states[0].y,
                                            o.trajectories[0].states[0].yaw) for s in o.trajectories[0].states))
            if role=='diagnostics':
                row['status']={s.name:{v.key:v.value for v in s.values} for s in message.status}
            stream.write(json.dumps(row)+'\n')
        subscriptions=[
            node.create_subscription(TrackedObjectArray, topics['tracking'], lambda m:received('tracking',m), qos_profile_sensor_data),
            node.create_subscription(PredictedObjectArray, topics['prediction'], lambda m:received('prediction',m), 100),
            node.create_subscription(DiagnosticArray, topics['diagnostics'], lambda m:received('diagnostics',m), 10)]
        (directory/'observer.ready').write_text('ready')
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
            pass
        finally:
            node.destroy_node()
            if rclpy.ok():rclpy.shutdown()


def run_job(root, plan, job, info):
    parent=root/'runs'/job['name'];parent.mkdir(parents=True,exist_ok=True)
    attempt=1
    while (parent/f'attempt_{attempt:03d}').exists():attempt+=1
    directory=parent/f'attempt_{attempt:03d}';directory.mkdir()
    save(directory/'job.json',job)
    settings=plan['settings'];env=dict(os.environ,ROS_DOMAIN_ID=str(job['domain']),PYTHONUNBUFFERED='1')
    env.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE','LOCALHOST')
    processes=[];streams=[]
    def launch(name, command):
        stream=(directory/(name+'.log')).open('w');streams.append(stream)
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        processes.append(process);return process
    def wait_until(condition, process, label):
        deadline=time.monotonic()+settings['startup_timeout']
        while not condition():
            if process.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(label+' failed or timed out; see '+str(directory))
            time.sleep(.1)
    commands=dict(observer=[settings['observer_python'],str(SCRIPT),'_observe','--directory',str(directory),
                            '--topics-json',json.dumps(settings['topics'])],
                  node=launch_arguments(settings,job,directory),playback=playback_command(settings,job))
    save(directory/'commands.json',commands)
    print('Starting '+job['name'],flush=True)
    try:
        observer=launch('observer',commands['observer'])
        wait_until(lambda:(directory/'observer.ready').exists(),observer,'Observer startup')
        node=launch('node',commands['node'])
        wait_until(lambda:settings['ready_text'] in (directory/'node.log').read_text(),node,'Model startup')
        print(job['name']+': ready; replaying',flush=True)
        player=launch('playback',commands['playback'])
        seconds=info['duration_s']-settings['start_offset']
        if settings['duration'] is not None:seconds=min(seconds,settings['duration'])
        deadline=time.monotonic()+seconds/settings['rate']+settings['startup_timeout']
        while player.poll() is None:
            if observer.poll() is not None or node.poll() is not None:
                raise RuntimeError('Node or observer stopped during replay; see '+str(directory))
            if time.monotonic()>deadline:raise TimeoutError('Playback timeout; see '+str(directory))
            time.sleep(.1)
        if player.returncode:raise RuntimeError('Playback failed; see '+str(directory/'playback.log'))
        time.sleep(1.5)
        if observer.poll() is not None or node.poll() is not None:
            raise RuntimeError('Node or observer stopped before output drain')
    except BaseException as error:
        save(directory/'failure.json',dict(error=str(error),type=type(error).__name__))
        raise
    finally:
        for process in reversed(processes):stop(process)
        for stream in streams:stream.close()
    if not (directory/'timing.csv').is_file():raise RuntimeError('Node produced no timing CSV: '+str(directory))
    observed=read_observations(directory)
    if not any(r['role']=='prediction' and r['objects'] for r in observed):
        raise RuntimeError('No nonempty predictions received: '+str(directory))
    return str(directory.relative_to(root))


def read_observations(directory):
    return [json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]


def frequency(rows):
    if len(rows)<2:return 0.
    return (len(rows)-1)*1e9/(rows[-1]['wall_ns']-rows[0]['wall_ns'])


def window_for(rows, settings):
    tracks=[r for r in rows if r['role']=='tracking']
    predictions=[r for r in rows if r['role']=='prediction' and r['objects']]
    if not tracks or not predictions:raise ValueError('Missing tracking/prediction observations')
    return (max(tracks[0]['epoch_ns']+round(settings['warmup']*1e9),
                predictions[0]['epoch_ns']+round(settings['settle_after_first']*1e9)),
            tracks[-1]['epoch_ns']-round(settings['trim_end']*1e9))


def analyze_run(directory, job, settings, window):
    rows=read_observations(directory)
    inside=lambda r:window[0]<=int(r['epoch_ns'])<=window[1]
    tracks=[r for r in rows if r['role']=='tracking' and inside(r)]
    predictions=[r for r in rows if r['role']=='prediction' and r['objects'] and inside(r)]
    if len(tracks)<2 or len(predictions)<2:raise ValueError('Too few warm observations: '+str(directory))
    arrivals={r['epoch_ns']:r['wall_ns'] for r in rows if r['role']=='tracking'}
    latency=[(r['wall_ns']-arrivals[r['epoch_ns']])/1e6 for r in predictions if r['epoch_ns'] in arrivals]
    timings=[r for r in csv.DictReader((directory/'timing.csv').open()) if r.get('epoch_ns') and inside(r)]
    workers=[r for r in timings if r['event']=='worker']
    warm=[r for r in workers if r['status']=='ok' and r.get('cold_start')!='True' and r.get('inference_ms')]
    if not warm:raise ValueError('No successful warm worker rows: '+str(directory))
    stages=list(STAGES)+[k for k in warm[0] if k.startswith('preprocess_') and k!='preprocess_ms']
    stage_stats={k:distribution([float(r[k]) for r in warm if r.get(k)]) for k in stages}
    expected=dict(preprocessing_optimizations='history' in job['optimizations'],
                  skip_inactive_history='history' in job['optimizations'],
                  optimize_output_construction='construction' in job['optimizations'],
                  publish_top1_only='top1' in job['optimizations'],
                  profile_preprocessing=settings['profile_preprocessing'])
    requested = dict(settings['launch_args'], **job.get('launch_args', {}))
    if 'history_sampling_mode' in requested:
        expected['sampling_mode'] = requested['history_sampling_mode']
    if 'history_direct_selection_tolerance_sec' in requested:
        expected['direct_selection_tolerance_ns'] = round(float(requested['history_direct_selection_tolerance_sec'])*1e9)
    checks=[]
    for row in rows:
        if row['role']!='diagnostics':continue
        values={k:v for fields in row['status'].values() for k,v in fields.items()}
        checks.append({key:values.get(key)==str(value) for key,value in expected.items()})
    controls_verified=bool(checks) and all(all(c.values()) for c in checks)
    mode_counts=Counter(n for p in predictions for n in p['trajectory_counts'])
    modes_verified=all(n==1 for n in mode_counts) if 'top1' in job['optimizations'] else all(n in (1,6) for n in mode_counts)
    track_counts={r['epoch_ns']:r['objects'] for r in tracks}
    expected_empty=[];errors=[]
    for row in workers:
        if not row.get('error'):continue
        if (row['status']=='not_ready' and row['error']=='No supported active target track at the cutoff'
                and track_counts.get(int(row['epoch_ns']))==0):expected_empty.append(int(row['epoch_ns']))
        else:errors.append(dict(epoch_ns=row['epoch_ns'],status=row['status'],error=row['error']))
    epochs={p['epoch_ns'] for p in predictions};track_epochs={r['epoch_ns'] for r in tracks}
    result=dict(window_ns=window,tracking_hz=frequency(tracks),output_hz=frequency(predictions),
        latency_ms=distribution(latency),within_50ms_percent=100*sum(0<=x<=50 for x in latency)/len(latency) if latency else None,
        cutoff_coverage_percent=100*len(epochs&track_epochs)/len(track_epochs),
        tracking_agent_counts=distribution([r['objects'] for r in tracks]),stages=stage_stats,
        warm_jobs=len(warm),worker_status=dict(Counter(r['status'] for r in workers)),
        expected_empty_scene_cutoffs_ns=expected_empty,worker_errors=errors,
        controls_verified=controls_verified,modes_verified=modes_verified,
        published_mode_counts=dict(mode_counts),unmatched_forecasts=sum(r['epoch_ns'] not in arrivals for r in predictions),
        negative_latencies=sum(x<0 for x in latency))
    save(directory/'summary.json',result)
    # Store a key for workload-matched cross-configuration construction comparisons.
    preds={str(r['epoch_ns']):r for r in predictions}
    matched={}
    for row in warm:
        p=preds.get(row['epoch_ns'])
        if p is not None:
            key=(row['epoch_ns'],row['map_epoch'],row['actor_tokens'],row['lane_tokens'],
                 tuple(p['published_track_ids']),tuple(p['stationary_track_ids']))
            matched[key]=row
    return result,matched


def analyze(root):
    plan=json.loads((root/'plan.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
    settings=plan['settings'];results={};indexes={};windows={};aggregate=[];pairs=[]
    for bag in dict.fromkeys(j['bag'] for j in plan['jobs']):
        group=[j for j in plan['jobs'] if j['bag']==bag]
        if any(manifest['jobs'].get(j['name'],{}).get('status')!='complete' for j in group):
            raise ValueError('Not all planned runs completed; use resume before final analysis')
        bounds=[window_for(read_observations(root/manifest['jobs'][j['name']]['directory']),settings) for j in group]
        window=(max(a for a,b in bounds),min(b for a,b in bounds))
        if window[1]<=window[0]:raise ValueError('No common warm window; use longer clips or smaller --warmup')
        windows[bag]=window
        for job in group:
            directory=root/manifest['jobs'][job['name']]['directory']
            results[job['name']],indexes[job['name']]=analyze_run(directory,job,settings,window)
        for config in plan['configurations']:
            chosen=[results[j['name']] for j in group if j['configuration']==config['name']]
            row=dict(bag=bag,configuration=config['name'],repeats=len(chosen),
                tracking_hz=statistics.mean(r['tracking_hz'] for r in chosen),
                output_hz=statistics.mean(r['output_hz'] for r in chosen),
                mean_latency_ms=statistics.mean(r['latency_ms']['mean'] for r in chosen),
                mean_per_run_p95_latency_ms=statistics.mean(r['latency_ms']['p95'] for r in chosen),
                within_50ms_percent=statistics.mean(r['within_50ms_percent'] for r in chosen),
                cutoff_coverage_percent=statistics.mean(r['cutoff_coverage_percent'] for r in chosen),
                mean_tracking_agents=statistics.mean(r['tracking_agent_counts']['mean'] for r in chosen),
                max_tracking_agents=max(r['tracking_agent_counts']['maximum'] for r in chosen),
                controls_verified=all(r['controls_verified'] and r['modes_verified'] for r in chosen),
                unexpected_worker_errors=sum(len(r['worker_errors']) for r in chosen))
            for stage in dict.fromkeys([*STAGES, *(k for r in chosen for k in r['stages'] if k.startswith('preprocess_'))]):
                values=[r['stages'][stage] for r in chosen if r['stages'].get(stage)]
                row[stage]=sum(v['mean']*v['n'] for v in values)/sum(v['n'] for v in values) if values else None
            aggregate.append(row)
        reference=plan['configurations'][0]['name']
        for config in plan['configurations'][1:]:
            for repeat in sorted({j['repetition'] for j in group}):
                a=next(j for j in group if j['configuration']==reference and j['repetition']==repeat)
                b=next(j for j in group if j['configuration']==config['name'] and j['repetition']==repeat)
                for key in indexes[a['name']].keys()&indexes[b['name']].keys():
                    left,right=indexes[a['name']][key],indexes[b['name']][key]
                    pairs.append(dict(bag=bag,reference=reference,configuration=config['name'],repetition=repeat,
                        epoch_ns=key[0],map_epoch=key[1],actor_tokens=key[2],lane_tokens=key[3],
                        reference_preprocess_ms=left['preprocess_ms'],configuration_preprocess_ms=right['preprocess_ms'],
                        reference_serialization_ms=left['serialization_ms'],configuration_serialization_ms=right['serialization_ms']))
    for name,rows in [('summary',aggregate),('matched_jobs',pairs)]:
        with (root/(name+'.csv')).open('w',newline='') as stream:
            if rows:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    comparisons=[]
    for bag in windows:
        for config in plan['configurations'][1:]:
            selected=[r for r in pairs if r['bag']==bag and r['configuration']==config['name']]
            if not selected:continue
            row=dict(bag=bag,reference=plan['configurations'][0]['name'],configuration=config['name'],matched_jobs=len(selected))
            for stage in ('preprocess_ms','serialization_ms'):
                before=statistics.mean(float(r['reference_'+stage]) for r in selected)
                after=statistics.mean(float(r['configuration_'+stage]) for r in selected)
                row['reference_'+stage]=before;row['configuration_'+stage]=after
                row[stage+'_reduction_percent']=100*(before-after)/before if before else None
            comparisons.append(row)
    with (root/'comparisons.csv').open('w',newline='') as stream:
        if comparisons:
            writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    verified=all(r['controls_verified'] and r['modes_verified'] and not r['negative_latencies'] for r in results.values())
    save(root/'summary.json',dict(aggregate=aggregate,comparisons=comparisons,runs=results,common_windows_ns=windows,controls_verified=verified))
    text=['# SIMPL latency benchmark\n',
        'Each configuration uses a fresh node and observer. Run order reverses on alternating repetitions/bags. '
        'Analysis uses common warm source-time windows. Latency is forecast receipt minus tracking receipt at the same exact cutoff. '
        'Rate and latency means average per-run statistics; stage means pool successful warm jobs. '
        'P95 in the table is the average of per-run p95 values, not a pooled percentile.\n',
        '| Bag | Configuration | Output Hz | Mean latency ms | Average p95 ms | Preprocess ms | Construction ms |',
        '|---|---|---:|---:|---:|---:|---:|']
    fmt=lambda x:'n/a' if x is None else f'{x:.2f}'
    for row in aggregate:
        text.append(f"| {Path(row['bag']).name} | {row['configuration']} | "+' | '.join(fmt(row[k]) for k in
            ('output_hz','mean_latency_ms','mean_per_run_p95_latency_ms','preprocess_ms','serialization_ms'))+' |')
    text+=['\nControls and mode counts verified: '+str(verified)+'. Unexpected/nonempty-scene worker events are retained in summary.json; '
        f'Total unexpected/nonempty-scene worker events: {sum(r["unexpected_worker_errors"] for r in aggregate)}. '
        'Stale/cancelled work is reported rather than silently removed. Empty-scene skips are listed separately. '
        'Successful-stage statistics exclude cold starts. matched_jobs.csv pairs jobs with identical cutoff, map epoch, actor/lane counts '
        'and published/stationary track IDs against the first configuration. It does not guarantee identical intermediate histories.\n',
        'Model inference always computes six modes. Top-1 changes publication; parking remains fixed by the run settings. '
        'These are latency measurements, not prediction-accuracy metrics or a worst-case deadline guarantee. '
        'comparisons.csv aggregates matched preprocessing/construction savings. '
        'Source/model provenance is in manifest.json; exact commands and logs are in each run attempt directory.\n']
    (root/'report.md').write_text('\n'.join(text)+'\n')
    print((root/'summary.csv').read_text(),flush=True)
    if not verified:raise ValueError('Configuration/mode/latency verification failed; inspect summary.json')


def execute(root,plan,manifest):
    settings=plan['settings'];original=manifest['environment']
    if digest(Path(settings['checkpoint']))!=original['checkpoint_sha256']:
        raise ValueError('Checkpoint changed since benchmark creation')
    for name,value in original['sources'].items():
        if digest(Path(name))!=value:raise ValueError('Runtime source changed: '+name)
    for job in plan['jobs']:
        if manifest['jobs'].get(job['name'],{}).get('status')=='complete':continue
        manifest['status']='running';save(root/'manifest.json',manifest)
        try:
            directory=run_job(root,plan,job,original['bags'][job['bag']])
            manifest['jobs'][job['name']]=dict(status='complete',directory=directory)
        except BaseException as error:
            manifest['status']='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed'
            manifest['jobs'][job['name']]=dict(status=manifest['status'],error=str(error))
            save(root/'manifest.json',manifest)
            raise
        save(root/'manifest.json',manifest)
        done=sum(r['status']=='complete' for r in manifest['jobs'].values())
        print(f'Completed {done}/{len(plan["jobs"])}',flush=True)
    manifest['environment_preserved']=digest(Path(settings['checkpoint']))==original['checkpoint_sha256'] and all(
        digest(Path(name))==value for name,value in original['sources'].items())
    manifest['status']='complete';save(root/'manifest.json',manifest)
    if not manifest['environment_preserved']:raise ValueError('Model or runtime changed during benchmark')
    analyze(root)
    print('Report: '+str(root/'report.md'),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__,epilog='Start with: benchmark_simpl.py run --help')
    commands=p.add_subparsers(dest='command',required=True,metavar='{run,resume,analyze}')
    run=commands.add_parser('run',help='Run selected bags/configurations')
    run.add_argument('--bags',nargs='+',required=True,help='Bag files/directories or quoted glob patterns')
    run.add_argument('--bag-root',help='Base directory for relative --bags paths')
    run.add_argument('--checkpoint',required=True,help='Local model.pt; checked and SHA-256 recorded')
    run.add_argument('--output',required=True,type=Path,help='New result directory')
    run.add_argument('--config',action='append',help='NAME=none/history,construction,top1; repeat for comparisons; defaults baseline and all')
    run.add_argument('--repeats',type=int,default=2)
    run.add_argument('--duration',type=float,help='Source seconds per replay; omitted means full bag')
    run.add_argument('--start-offset',type=float,default=0.)
    run.add_argument('--rate',type=float,default=1.)
    run.add_argument('--warmup',type=float,default=8.,help='Source seconds after first tracking to exclude')
    run.add_argument('--settle-after-first',type=float,default=2.,help='Source seconds after first nonempty prediction')
    run.add_argument('--trim-end',type=float,default=1.,help='Source seconds excluded at end')
    run.add_argument('--package',default='simpl_original')
    run.add_argument('--launch',default='prediction.launch.py')
    run.add_argument('--python-executable',help='ROS-compatible model Python; defaults to this interpreter')
    run.add_argument('--observer-python',help='ROS-compatible observer Python; defaults to this interpreter')
    run.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    run.add_argument('--domain-base',type=int,default=120)
    run.add_argument('--read-ahead',type=int,default=10000)
    run.add_argument('--clock-hz',type=float,default=200.)
    run.add_argument('--startup-timeout',type=float,default=180.,help='Seconds allowed for startup/buffering beyond replay duration')
    run.add_argument('--ready-text',default='Original SIMPL ready in',help='Node log text indicating weights are loaded')
    run.add_argument('--profile-preprocessing',action='store_true')
    run.add_argument('--parking',action=argparse.BooleanOptionalAction,default=True)
    run.add_argument('--launch-arg',action='append',default=[],help='Shared extra launch argument KEY=VALUE')
    run.add_argument('--config-launch-arg',action='append',default=[],
                     help='Per-configuration extra launch argument NAME:KEY=VALUE; overrides shared extras')
    run.add_argument('--tracking-topic',default='/tracking/objects')
    run.add_argument('--prediction-topic',default='/prediction/objects')
    run.add_argument('--diagnostics-topic',default='/prediction/simpl_original/diagnostics')
    run.add_argument('--map-topic',default='/map/local')
    run.add_argument('--odometry-topic',default='/odom')
    run.add_argument('--dry-run',action='store_true',help='Print plan without importing ROS, launching processes or writing output')
    for name in ('resume','analyze'):
        sub=commands.add_parser(name);sub.add_argument('output',type=Path)
    observer=commands.add_parser('_observe')
    observer.add_argument('--directory',type=Path,required=True);observer.add_argument('--topics-json',required=True)
    return p


def main():
    p=parser();args=p.parse_args()
    try:
        if args.command=='_observe':observe(args.directory,json.loads(args.topics_json));return
        if args.command=='analyze':analyze(args.output.expanduser().resolve());return
        if args.command=='resume':
            root=args.output.expanduser().resolve(strict=True)
            plan=json.loads((root/'plan.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
            execute(root,plan,manifest);return
        plan=make_plan(args)
        if args.dry_run:
            print(json.dumps(plan,indent=2));return
        root=args.output.expanduser().resolve()
        if root.exists() and any(root.iterdir()):raise ValueError('Output exists; choose a new directory or use resume')
        env=environment(plan)
        root.mkdir(parents=True,exist_ok=True)
        save(root/'plan.json',plan)
        manifest=dict(status='created',environment=env,jobs={})
        save(root/'manifest.json',manifest)
        execute(root,plan,manifest)
    except KeyboardInterrupt:
        print('Interrupted. Completed runs are preserved; use resume OUTPUT.',file=sys.stderr);sys.exit(130)
    except (ValueError,RuntimeError,OSError,ImportError,subprocess.SubprocessError) as error:
        p.exit(1,str(error)+'\n')


if __name__=='__main__':main()
