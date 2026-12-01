"""Observed-only model adapters for raw Artemis bag visualization."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import selectors
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from benchmark.project_paths import PROJECT_ROOT, project_path


KINDS = ('original','finetuned','autoware','centerline','cv')


def modes(probabilities,paths,dt=.1,start=.1):
    probabilities=np.asarray(probabilities,dtype=float)
    paths=np.asarray(paths,dtype=float)
    if (paths.ndim!=3 or paths.shape[-1]!=2 or len(paths)!=len(probabilities)
            or not np.isfinite(paths).all() or not np.isfinite(probabilities).all()
            or np.any(probabilities<0)):
        raise ValueError('Invalid model paths or probabilities')
    order=np.argsort(-probabilities,kind='stable')
    return [dict(probability=float(probabilities[i]),xy_m=paths[i].tolist(),dt_s=dt,start_s=start)
            for i in order]


class NativeModel:
    def __init__(self,kind,path,device,modules,max_tokens):
        import torch
        from simpl_original.model_loader import ModelConfig,load_predictor
        from simpl_original.inference import NativeInference
        settings=json.loads((PROJECT_ROOT/'config/original_model.json').read_text())
        if path is None:
            path=(PROJECT_ROOT/'checkpoints/original_joint_lora_r4_full_mlp_6s_v1_native_v2/model.pt'
                  if kind=='finetuned' else project_path(settings['checkpoint']))
        path=project_path(path).resolve(strict=True)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        metadata=torch.load(path,map_location='cpu',weights_only=True)
        if metadata.get('model_type')=='original_simpl_lora':
            from training.joint_checkpoints import load_joint_checkpoint,restore_joint_adapter
            adapter=restore_joint_adapter(load_joint_checkpoint(path),device=device).eval()
            predictor=SimpleNamespace(model=adapter.model,device=adapter.device)
        else:
            sidecar=path.with_suffix(path.suffix+'.sha256')
            expected=sidecar.read_text().strip() if sidecar.exists() else digest
            if kind=='original' and path==project_path(settings['checkpoint']).resolve():
                expected=settings['checkpoint_sha256']
            predictor=load_predictor(ModelConfig(checkpoint_path=str(path),checkpoint_sha256=expected,device=device))
        self.preprocessor=modules['preprocessing'].NativePreprocessor(max_scene_tokens=max_tokens)
        self.engine=NativeInference(predictor)
        self.provenance=dict(kind=kind,checkpoint=str(path),checkpoint_sha256=digest,device=device)

    def predict(self,payload,track_id=None):
        forecast=self.engine.infer(self.preprocessor.prepare(payload))
        return {key:modes(forecast.probabilities[i],forecast.xy_m[i])
                for i,key in enumerate(forecast.actor_track_ids) if key!='AV'}

    def close(self):pass


class CppModel:
    def __init__(self,kind,path,timeout=60):
        self.kind,self.timeout=kind,timeout
        self.config=json.loads((PROJECT_ROOT/'config/experiment.json').read_text())
        self.config['simpl'].update(history_dt_s=.1,num_past=8,score_threshold=0.,output_crop_steps=60,
                                   pedestrian_heading='dataset_heading',stationary_override=False)
        if path is not None:
            if kind!='autoware':raise ValueError('Only autoware accepts an ONNX checkpoint path')
            self.config['paths']['onnx']=str(project_path(path).resolve(strict=True))
        self.executable=PROJECT_ROOT/'build'/('simpl_scene_adapter' if kind=='autoware' else 'centerline_adapter')
        if not self.executable.is_file():raise ValueError(f'Build {self.executable.name} first; see README')
        self.environment=os.environ.copy()
        self.environment['LD_LIBRARY_PATH']=os.pathsep.join(
            self.config.get('runtime',{}).get('library_directories',[])+[self.environment.get('LD_LIBRARY_PATH','')])
        self.work=tempfile.TemporaryDirectory(prefix='bag-render-model-')
        self.process=None
        self.errors=tempfile.TemporaryFile(mode='w+')
        self.provenance=dict(kind=kind,executable=str(self.executable),
            executable_sha256=hashlib.sha256(self.executable.read_bytes()).hexdigest(),config=self.config)
        if kind=='autoware':
            model=Path(self.config['paths']['onnx'])
            self.provenance['checkpoint_sha256']=hashlib.sha256(model.read_bytes()).hexdigest()
            self.process=subprocess.Popen([str(self.executable)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=self.errors,text=True,bufsize=1,cwd=self.work.name,env=self.environment)

    def predict(self,payload,track_id=None):
        from benchmark.adapters import adapt_map,adapt_actors
        from training.autoware_evaluation import prepare_request,MODEL_CLASSES,PREPROCESS
        if self.kind=='autoware':
            request=prepare_request(payload,self.config)
            self.process.stdin.write(json.dumps(request,allow_nan=False)+'\n');self.process.stdin.flush()
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdout,selectors.EVENT_READ)
                if not selector.select(self.timeout):raise TimeoutError('Autoware inference timed out')
            line=self.process.stdout.readline()
            if not line:raise RuntimeError('Autoware inference process ended')
            response=json.loads(line)
            if response['status']!='ok':raise ValueError(response.get('reason',response['status']))
            if response['scenario_id']!=payload['scenario_id'] or response['frame_id']!=payload['frame_id']:
                raise ValueError('Autoware response identity/frame mismatch')
            return {o['track_id']:modes([m['probability'] for m in o['modes']],
                    [m['xy_m'] for m in o['modes']]) for o in response['objects']}
        actors=[SimpleNamespace(**dict(a,numeric_id=i+1,model_class=MODEL_CLASSES.get(a['object_type']),
                    states=[None if s is None else SimpleNamespace(**s) for s in a['states']],
                    active_at_cutoff=a['states'][-1] is not None)) for i,a in enumerate(payload['actors'])]
        scenario=SimpleNamespace(actors=actors,cutoff_timestep=49,dt_s=.1,frame_id=payload['frame_id'],
                                 observed_times_s=payload['observed_times_s'])
        _,history=adapt_actors(scenario,self.config,PREPROCESS)
        history['lane_map']=adapt_map(payload['map_geometry'],self.config['adapters'])[0]
        output={}
        for actor in actors:
            if actor.is_ego or not actor.active_at_cutoff or (track_id is not None and actor.track_id!=str(track_id)):
                continue
            history['target_numeric_id']=actor.numeric_id
            request=dict(schema_version=1,scenario=dict(scenario_id=payload['scenario_id'],target_track_id=actor.track_id,
                frame_id=payload['frame_id'],dt_s=.1),adapted=dict(scenario_id=payload['scenario_id'],centerline=history),parameters=dict(centerline=self.config['centerline']))
            response=subprocess.run([str(self.executable)],input=json.dumps(request,allow_nan=False),text=True,
                capture_output=True,cwd=self.work.name,env=self.environment,timeout=self.timeout)
            if response.returncode:raise RuntimeError('Centerline inference failed: '+response.stderr[-2000:])
            result=json.loads(response.stdout)
            if result['status']=='ok':
                output[actor.track_id]=modes([m['probability'] for m in result['modes']],
                                             [m['xy_m'] for m in result['modes']])
        return output

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close();self.process.wait(timeout=5)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.process.kill();self.process.wait()
            self.process.stdout.close()
        self.errors.close();self.work.cleanup()


class ConstantVelocity:
    provenance=dict(kind='cv',description='Unfiltered XY constant-velocity diagnostic; not the ROS filtered CV node')
    def predict(self,payload,track_id=None):
        times=np.arange(1,61)*.1
        return {a['track_id']:modes([1.],[(np.array([a['states'][-1]['x'],a['states'][-1]['y']])+
                    times[:,None]*[a['states'][-1]['vx_mps'],a['states'][-1]['vy_mps']]).tolist()])
                for a in payload['actors'] if not a['is_ego'] and a['states'][-1] is not None}
    def close(self):pass


def create_model(spec,device,modules,max_tokens):
    kind,separator,path=spec.partition('=')
    if kind not in KINDS:raise ValueError(f'Unknown model {kind!r}; choose {", ".join(KINDS)}')
    if separator and not path:raise ValueError('Checkpoint path is empty')
    if kind in ('original','finetuned'):return kind,NativeModel(kind,path or None,device,modules,max_tokens)
    if kind in ('autoware','centerline'):return kind,CppModel(kind,path or None)
    if separator:raise ValueError('cv does not accept a checkpoint')
    return kind,ConstantVelocity()