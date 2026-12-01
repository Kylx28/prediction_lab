"""Autoware ONNX inference on prepared, observed-only Artemis scene inputs."""
from copy import deepcopy
from types import SimpleNamespace

from benchmark.adapters import adapt_actors,adapt_map

MODEL_CLASSES={'vehicle':'VEHICLE','pedestrian':'PEDESTRIAN','motorcyclist':'MOTORCYCLIST',
               'cyclist':'CYCLIST','bus':'LARGE_VEHICLE'}
PREPROCESS=dict(labels=list(MODEL_CLASSES.values()),max_num_agent=50,num_past=8,max_num_polyline=300,
                max_num_point=10,polyline_range_distance=150.,polyline_break_distance=5.)

def prepare_request(observed,config,polylines=None):
    """No future targets accepted: select ego-nearest supported actors as in AV2."""
    actors=[]
    for index,actor in enumerate(observed['actors']):
        states=[None if s is None else SimpleNamespace(**s) for s in actor['states']]
        actors.append(SimpleNamespace(track_id=actor['track_id'],numeric_id=index+1,
            model_class=MODEL_CLASSES.get(actor['object_type']),object_type=actor['object_type'],
            is_ego=actor['is_ego'],is_target=actor['is_target'],states=states,active_at_cutoff=states[-1] is not None))
    scenario=SimpleNamespace(actors=actors,cutoff_timestep=observed['cutoff_timestep'],dt_s=observed['dt_s'],
        frame_id=observed['frame_id'],observed_times_s=observed['observed_times_s'])
    data,_=adapt_actors(scenario,config,PREPROCESS)
    if not data['agent_histories']:raise ValueError('No supported active actors')
    # Focal ID is only an envelope/diagnostic anchor; native model predicts all retained actors.
    anchor=data['agent_histories'][0]['agent_id']
    data['target_status']='ready'
    if polylines is None:_,polylines,_=adapt_map(observed['map_geometry'],config['adapters'])
    data['polylines']=polylines
    return dict(schema_version=1,scenario=dict(scenario_id=observed['scenario_id'],target_track_id=anchor,
        frame_id=observed['frame_id'],dt_s=.1),adapted=dict(scenario_id=observed['scenario_id'],simpl=data),
        parameters=dict(simpl=deepcopy(config['simpl']),model_path=config['paths']['onnx']))
