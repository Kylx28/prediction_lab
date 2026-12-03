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
    begin=max(tracking[0]['epoch_ns']+8_000_000_000,predictions[0]['epoch_ns']+2_000_000_000)
    end=tracking[-1]['epoch_ns']-1_000_000_000
    def inside(row):return begin<=row['epoch_ns']<=end
    tracks=[r for r in tracking if inside(r)]
    preds=[r for r in predictions if inside(r)]
    arrivals={r['epoch_ns']:r for r in tracking}
    latency=[(r['wall_ns']-arrivals[r['epoch_ns']]['wall_ns'])/1e6 for r in preds if r['epoch_ns'] in arrivals]
    rows=list(csv.DictReader((directory/'timing.csv').open()))
    rows=[r for r in rows if r.get('epoch_ns') and begin<=int(r['epoch_ns'])<=end]
    workers=[r for r in rows if r['event']=='worker']
    warm=[r for r in workers if r['status']=='ok' and r.get('inference_ms') and r.get('cold_start')!='True']
    pubs=[r for r in rows if r['event']=='publication' and r['status']=='published']
    stages={key:distribution([float(r[key]) for r in warm if r.get(key)]) for key in (
        'preprocess_ms','transfer_ms','inference_ms','postprocess_ms','serialization_ms','worker_ms','queue_wait_ms',
        'actor_tokens','lane_tokens')}
    stages.update({key:distribution([float(r[key]) for r in pubs if r.get(key)]) for key in ('total_ms','input_age_ms')})
    callbacks={role:distribution([float(r['callback_ms']) for r in rows if r['event']==role and r.get('callback_ms')])
               for role in ('tracking_callback','odometry_callback','map_callback','publication_callback','dispatch_callback')}
    published_epochs={r['epoch_ns'] for r in preds};track_epochs={r['epoch_ns'] for r in tracks}
    result=dict(window=dict(start_offset_s=(begin-tracking[0]['epoch_ns'])/1e9,
            end_offset_s=(end-tracking[0]['epoch_ns'])/1e9,duration_s=(end-begin)/1e9),
        tracking=frequency(tracks),predictions=frequency(preds),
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

def run_one(root,name,bag,duration,domain):
    directory=root/name;directory.mkdir()
    env=dict(os.environ,ROS_DOMAIN_ID=str(domain),PYTHONUNBUFFERED='1')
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
            if observer.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Observer failed')
            time.sleep(.05)
        node=launch('node',['ros2','launch','simpl_original','prediction.launch.py',
            'python_executable:='+str(PYTHON),'device:=cuda','use_sim_time:=true',
            'timing_output:='+str(directory/'timing.csv')])
        deadline=time.monotonic()+40
        while 'Original SIMPL ready in' not in (directory/'node.log').read_text():
            if node.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Node startup failed')
            time.sleep(.1)
        print(name+': model ready; playing native timestamps at 1x',flush=True)
        playback=launch('bag',['ros2','bag','play',str(bag),'--clock','200','--rate','1',
            '--read-ahead-queue-size','10000','--disable-keyboard-controls','--delay','1',
            '--playback-duration',str(duration),'--topics','/tracking/objects','/map/local','/odom','/tf','/tf_static'])
        deadline=time.monotonic()+duration+25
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
    (directory/'run.json').write_text(json.dumps(dict(bag=str(bag),playback_rate=1,duration_s=duration,
        domain=domain,model=str(MODELS)),indent=2)+'\n')
    print(name+': '+json.dumps({key:result[key] for key in ('tracking','predictions','prediction_tracking_arrival_latency_ms','percent_tracking_cutoffs_predicted')}),flush=True)
    return result

def run(output):
    output.mkdir(parents=True,exist_ok=False)
    env=dict(git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        dirty_status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),
        model_sha256=hashlib.sha256(MODELS.read_bytes()).hexdigest(),
        runtime_sha256={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (REPO/'prediction').rglob('*.py') if '__pycache__' not in p.parts},
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu',
            '--format=csv'],text=True),
        torch=subprocess.check_output([str(PYTHON),'-c','import torch;print(torch.__version__,torch.version.cuda)'],text=True),
        method='Native 1x replay; separate ROS process observers; wall-clock receipt-to-receipt matches by exact cutoff; '
               'discard first 8 source seconds or 2s after first forecast, whichever is later, and final second; nonempty forecasts only; '
               'no visualizer; current vehicle defaults, all actors and all modes.')
    (output/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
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

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['observe','run','analyze'])
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.action=='observe':observe(args.output)
    elif args.action=='analyze':print(json.dumps(analyze(args.output),indent=2))
    else:run(args.output)