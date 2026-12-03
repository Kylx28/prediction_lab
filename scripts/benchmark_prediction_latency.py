#!/usr/bin/env python3
"""Isolated, normal-speed ROS replay latency measurements; no production edits."""
import argparse,csv,hashlib,json,math,os,signal,statistics,subprocess,sys,time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
WS=ROOT.parent/'artemis_ws'
REPO=WS/'src/artemis'
PYTHON=ROOT/'.venv-original/bin/python'
MODELS=REPO/'prediction/models/model.pt'
SCRIPT=Path(__file__).resolve()
MANUAL_BAGS = (25, 26, 27, 28)
AGENT_BUCKETS = (('0-10', 10), ('11-25', 25), ('26+', math.inf))

def stamp(value):return int(value.sec)*1_000_000_000+int(value.nanosec)

def distribution(values):
    values=sorted(values)
    if not values:return None
    return dict(n=len(values),mean=statistics.mean(values),p50=statistics.median(values),
        p95=values[math.ceil(.95*len(values))-1],p99=values[math.ceil(.99*len(values))-1],maximum=max(values))

def frequency(rows):
    times=[r['wall_ns']/1e9 for r in rows]
    return dict(count=len(rows),hz=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0.,
        interval_ms=distribution([(b-a)*1000 for a,b in zip(times,times[1:])]))

def tracking_load_rates(tracking, forecast_epochs):
    """Attribute each tracking interval and its matched forecast to its starting cutoff."""
    latest_arrivals = {row['epoch_ns']: row for row in tracking}
    cutoffs = [row for row in tracking if row is latest_arrivals[row['epoch_ns']]]
    buckets = {name: dict(duration_ns=0, tracking_cutoffs=0, matched_forecasts=0)
               for name, _ in AGENT_BUCKETS}
    # The last cutoff has no following interval. Each other cutoff contributes once.
    for row, following in zip(cutoffs, cutoffs[1:]):
        name = next(name for name, maximum in AGENT_BUCKETS if row['objects'] <= maximum)
        bucket = buckets[name]
        bucket['duration_ns'] += following['wall_ns'] - row['wall_ns']
        bucket['tracking_cutoffs'] += 1
        bucket['matched_forecasts'] += row['epoch_ns'] in forecast_epochs

    for bucket in buckets.values():
        seconds = bucket.pop('duration_ns') / 1e9
        cutoffs_in_bucket = bucket['tracking_cutoffs']
        forecasts = bucket['matched_forecasts']
        bucket.update(tracking_time_s=seconds,
                      tracking_cutoff_hz=cutoffs_in_bucket / seconds if seconds else None,
                      matched_forecast_hz=forecasts / seconds if seconds else None,
                      coverage_percent=100 * forecasts / cutoffs_in_bucket if cutoffs_in_bucket else None)
    return buckets

def observe(out):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from autoronto_msgs.msg import TrackedObjectArray,PredictedObjectArray
    from diagnostic_msgs.msg import DiagnosticArray
    rclpy.init()
    node=Node('latency_observer')
    stream=out.open('w',buffering=1)
    def write(role,message):
        record=dict(role=role,wall_ns=time.perf_counter_ns(),epoch_ns=stamp(message.header.stamp))
        if role in ('tracking','prediction'):record['objects']=len(message.objects)
        if role=='diagnostics':
            record['status']={s.name:dict(message=s.message,level=s.level[0] if isinstance(s.level,bytes) else int(s.level),
                values={v.key:v.value for v in s.values}) for s in message.status}
        stream.write(json.dumps(record)+'\n')
    subscriptions=[
        node.create_subscription(TrackedObjectArray,'/tracking/objects',lambda m:write('tracking',m),qos_profile_sensor_data),
        node.create_subscription(PredictedObjectArray,'/prediction/objects',lambda m:write('prediction',m),100),
        node.create_subscription(DiagnosticArray,'/prediction/simpl_original/diagnostics',lambda m:write('diagnostics',m),10)]
    (out.parent/'observer.ready').write_text('ready')
    try:rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        stream.close()

def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid,signal.SIGINT)
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()

def analyze(directory):
    observed=[json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
    tracking=[r for r in observed if r['role']=='tracking']
    predictions=[r for r in observed if r['role']=='prediction' and r['objects']]
    if not tracking or not predictions:raise RuntimeError('No tracking or nonempty predictions: '+str(directory))
    run_file = directory / 'run.json'
    whole_bag = run_file.is_file() and json.loads(run_file.read_text()).get('whole_bag', False)
    if whole_bag:
        begin, end = tracking[0]['epoch_ns'], tracking[-1]['epoch_ns']
    else:
        begin=max(tracking[0]['epoch_ns']+8_000_000_000,predictions[0]['epoch_ns']+2_000_000_000)
        end=tracking[-1]['epoch_ns']-1_000_000_000
    def inside(row):return begin<=row['epoch_ns']<=end
    tracks=[r for r in tracking if inside(r)]
    preds=[r for r in predictions if inside(r)]
    if not tracks:
        raise RuntimeError('No tracking messages in the analysis window: ' + str(directory))
    arrivals={r['epoch_ns']:r for r in tracking}
    latency=[(r['wall_ns']-arrivals[r['epoch_ns']]['wall_ns'])/1e6 for r in preds if r['epoch_ns'] in arrivals]
    rows=list(csv.DictReader((directory/'timing.csv').open()))
    rows=[r for r in rows if r.get('epoch_ns') and begin<=int(r['epoch_ns'])<=end]
    workers=[r for r in rows if r['event']=='worker']
    successful = [r for r in workers if r['status'] == 'ok' and r.get('inference_ms')]
    warm = [r for r in successful if r.get('cold_start') != 'True']
    pubs=[r for r in rows if r['event']=='publication' and r['status']=='published']
    stages={key:distribution([float(r[key]) for r in warm if r.get(key)]) for key in (
        'preprocess_ms','transfer_ms','inference_ms','postprocess_ms','serialization_ms','worker_ms','queue_wait_ms',
        'actor_tokens','lane_tokens')}
    stages.update({key:distribution([float(r[key]) for r in pubs if r.get(key)]) for key in ('total_ms','input_age_ms')})
    if whole_bag:
        stages['inference_ms_including_cold_start'] = distribution([float(r['inference_ms']) for r in successful])
    callbacks={role:distribution([float(r['callback_ms']) for r in rows if r['event']==role and r.get('callback_ms')])
               for role in ('tracking_callback','odometry_callback','map_callback','publication_callback','dispatch_callback')}
    published_epochs={r['epoch_ns'] for r in preds};track_epochs={r['epoch_ns'] for r in tracks}
    result=dict(window=dict(start_offset_s=(begin-tracking[0]['epoch_ns'])/1e9,
            end_offset_s=(end-tracking[0]['epoch_ns'])/1e9,duration_s=(end-begin)/1e9),
        tracking=frequency(tracks),predictions=frequency(preds),
        tracking_load_buckets=tracking_load_rates(tracks,published_epochs),
        prediction_tracking_arrival_latency_ms=distribution(latency),
        percent_tracking_cutoffs_predicted=100*len(published_epochs&track_epochs)/len(track_epochs),
        percent_predictions_arriving_within_50ms=100*sum(0<=v<=50 for v in latency)/len(latency) if latency else None,
        stages=stages,callbacks=callbacks,worker_status=dict(Counter(r['status'] for r in workers)),
        skipped_status=dict(Counter(r['status'] for r in rows if r['event']=='skipped')),
        publication_status=dict(Counter(r['status'] for r in rows if r['event']=='publication')),
        empty_arrays_total=sum(r['role']=='prediction' and not r['objects'] for r in observed),
        matched_arrivals=len(latency),unmatched_forecasts=sum(r['epoch_ns'] not in arrivals for r in preds),
        negative_arrival_latencies=sum(v<0 for v in latency))
    result['worker_errors']=dict(Counter(r['error'] for r in workers if r.get('error')))
    result['deadline']=dict(
        percent_worker_under_50ms=100*sum(float(r['worker_ms'])<=50 for r in warm)/len(warm) if warm else None,
        percent_network_under_50ms=100*sum(float(r['inference_ms'])<=50 for r in warm)/len(warm) if warm else None)
    result['load_buckets']={}
    for name,minimum,maximum in [('up_to_10_actors',0,10),('11_to_25_actors',11,25),('over_25_actors',26,100000)]:
        selected=[r for r in warm if minimum<=float(r['actor_tokens'])<=maximum]
        if selected:
            result['load_buckets'][name]={key:distribution([float(r[key]) for r in selected if r.get(key)])
                for key in ('actor_tokens','lane_tokens','preprocess_ms','inference_ms','serialization_ms','worker_ms')}
    diagnostics=[r for r in observed if r['role']=='diagnostics']
    if diagnostics:result['last_diagnostics']=diagnostics[-1]['status']
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

def bag_duration_seconds(bag):
    from rosbag2_py import Info

    storage = {'.mcap': 'mcap', '.db3': 'sqlite3'}.get(bag.suffix, '') if bag.is_file() else ''
    metadata = Info().read_metadata(str(bag), storage)
    return metadata.duration.nanoseconds / 1e9


def run_one(root, name, bag, duration, domain, *, python=None):
    whole_bag = duration is None
    replay_seconds = bag_duration_seconds(bag) if whole_bag else duration
    directory=root/name;directory.mkdir()
    env=dict(os.environ,ROS_DOMAIN_ID=str(domain),PYTHONUNBUFFERED='1')
    env.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
    (directory/'run.json').write_text(json.dumps(dict(
        bag=str(bag), playback_rate=1, duration_s=replay_seconds, whole_bag=whole_bag,
        domain=domain, model=str(MODELS)), indent=2)+'\n')
    streams=[];processes=[]
    def launch(label,command):
        stream=(directory/(label+'.log')).open('w');streams.append(stream)
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        processes.append(process);return process
    print('Starting '+name,flush=True)
    try:
        observer=launch('observer',['/usr/bin/python3',str(SCRIPT),'observe','--output',str(directory/'observations.jsonl')])
        deadline=time.monotonic()+10
        while not (directory/'observer.ready').exists():
            if observer.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f'Observer startup failed. See {directory / "observer.log"}')
            time.sleep(.05)
        node=launch('node',['ros2','launch','simpl_original','prediction.launch.py',
            'python_executable:='+str(python or PYTHON),'device:=cuda','use_sim_time:=true',
            'timing_output:='+str(directory/'timing.csv')])
        deadline=time.monotonic()+40
        while 'Original SIMPL ready in' not in (directory/'node.log').read_text():
            if node.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f'Node startup failed. See {directory / "node.log"}')
            time.sleep(.1)
        print(name+': model ready; playing native timestamps at 1x',flush=True)
        command = ['ros2', 'bag', 'play', str(bag), '--clock', '200', '--rate', '1',
                   '--read-ahead-queue-size', '10000', '--disable-keyboard-controls', '--delay', '1']
        if not whole_bag:
            command.extend(['--playback-duration', str(duration)])
        command.extend(['--topics', '/tracking/objects', '/map/local', '/odom', '/tf', '/tf_static'])
        playback = launch('bag', command)
        deadline = time.monotonic() + replay_seconds + 25
        while playback.poll() is None:
            if observer.poll() is not None:raise RuntimeError('Observer stopped during replay')
            if node.poll() is not None:raise RuntimeError('Prediction stopped during replay')
            if time.monotonic()>deadline:raise TimeoutError('Replay did not finish')
            time.sleep(.1)
        if playback.returncode:raise RuntimeError('Bag replay failed')
        time.sleep(1.5)
    finally:
        for process in reversed(processes):stop(process)
        for stream in streams:stream.close()
    result=analyze(directory)
    headline = {key: result[key] for key in ('tracking', 'predictions', 'prediction_tracking_arrival_latency_ms',
                                               'percent_tracking_cutoffs_predicted')}
    headline['inference_ms'] = result['stages']['inference_ms']
    print(name+': '+json.dumps(headline),flush=True)
    return result

def write_environment(output, python, method):
    env=dict(git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        dirty_status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),
        model_sha256=hashlib.sha256(MODELS.read_bytes()).hexdigest(),
        runtime_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (REPO/'prediction').rglob('*.py') if '__pycache__' not in p.parts},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu',
            '--format=csv'],text=True),
        torch=subprocess.check_output([str(python),'-c','import torch;print(torch.__version__,torch.version.cuda)'],text=True),
        method=method)
    (output/'environment.json').write_text(json.dumps(env,indent=2)+'\n')


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    write_environment(output, PYTHON,
        'Native 1x replay, matching ROS tracking and forecast receipt times by exact cutoff. '
        'Exclude warmup and the final second. Use current vehicle defaults with no visualizer.')
    bags=ROOT.parent/'data/rosbags'
    selected=[
        ('sheppard_left_20hz',bags/'autoronto_left_turns/2026-11-05_dufferin_shep_west_left_0.mcap',45),
        ('dufferin20_20hz',bags/'autoronto_left_turns/2026-11-21_dufferin20_slow_traffic_ahead_0.mcap',30),
        ('manual15_native',bags/'2026-10-28_manual_driving_full/2026-10-28_manual_driving_15.mcap',45)]
    results={}
    for i,(name,bag,duration) in enumerate(selected):
        results[name]=run_one(output,name,bag,duration,174+i)
        (output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print('All baseline measurements complete: '+str(output),flush=True)


def run_manual_bags(output, bag_root, numbers):
    output.mkdir(parents=True, exist_ok=False)
    python = Path(sys.executable)
    write_environment(output, python,
        'Full native 1x bag replays with one fresh SIMPL node per bag and no visualizer. '
        'Match tracking and forecast receipt times by exact cutoff across the full observed window. '
        'Report warm forward latency and forward latency including cold start separately.')
    results = {}
    for offset, number in enumerate(numbers):
        name = f'manual{number}'
        try:
            bag = (bag_root / f'2026-10-28_manual_driving_{number}.mcap').resolve(strict=True)
            summary = run_one(output, name, bag, None, 191 + offset, python=python)
            results[name] = dict(summary, status='ok')
        except (OSError, RuntimeError, ValueError) as error:
            results[name] = dict(status='failed', error=str(error))
            print(f'{name} failed. {error}', file=sys.stderr, flush=True)
        (output / 'summary.json').write_text(json.dumps(results, indent=2)+'\n')
    print(f'Per-bag results: {output}', flush=True)
    return int(any(result['status'] == 'failed' for result in results.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['observe','run','analyze','manual-bags'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--bag-root', type=Path, help='Directory containing the manual-driving MCAP files')
    parser.add_argument('--bags', type=int, nargs='+', help='Manual-driving bag numbers (default: 25 26 27 28)')
    args=parser.parse_args()
    if args.action == 'manual-bags':
        if args.bag_root is None:
            parser.error('manual-bags requires --bag-root')
        numbers = args.bags or MANUAL_BAGS
        if any(n < 0 for n in numbers) or len(numbers) != len(set(numbers)) or len(numbers) > 42:
            parser.error('Provide up to 42 distinct, nonnegative bag numbers')
        sys.exit(run_manual_bags(args.output.resolve(), args.bag_root, numbers))
    elif args.bag_root is not None or args.bags is not None:
        parser.error('--bag-root and --bags are only available for manual-bags')
    elif args.action=='observe':observe(args.output)
    elif args.action=='analyze':print(json.dumps(analyze(args.output),indent=2))
    else:run(args.output)
