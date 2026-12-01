"""BEV future reference integrity, mode selection, layout and real video tests."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from benchmark.evaluation.bag_models import ConstantVelocity,modes,create_model
from benchmark.evaluation.bag_rendering import resolve_bag,reference_paths,create_scene,save_cache,load_cache,render,path_points,collect
from training.data.targets import ReferenceIndex
import matplotlib.pyplot as plt


def example():
    state=dict(x=0.,y=0.,heading_rad=0.,vx_mps=2.,vy_mps=0.)
    actor=dict(track_id='7',class_id='car',size=[4,2,1],current=state,
               history=[dict(state,x=-1.),state],generation_start_ns=0)
    lane=dict(left_lane_boundary=[dict(x=-10.,y=2.),dict(x=20.,y=2.)],
              right_lane_boundary=[dict(x=-10.,y=-2.),dict(x=20.,y=-2.)])
    predictions=modes([.1,.4,.2,.15,.1,.05],[[[i+1.,j*.2] for i in range(60)] for j in range(6)])
    frame=dict(epoch_ns=10_000_000_000,relative_s=10.,bag_id='bag',reset_index=0,actors=[actor],ego=state,
               lanes={'1':lane},predictions={n:{'7':deepcopy(predictions)} for n in ('original','finetuned')},
               errors={},reference={'7':[[i*.2,0.] for i in range(61)]},status='ready')
    second=deepcopy(frame);second.update(epoch_ns=10_500_000_000,relative_s=10.5)
    metadata=dict(schema_version=1,models={'original':{},'finetuned':{}},bag={'uri':'bag.mcap'},
                  working_frame='odom',start_s=10.,duration_s=1.,sample_hz=2.,horizon_s=6.)
    args=SimpleNamespace(track_id=None,dpi=50,radius=20.,top_k=6,speed=1.,horizon=6.,max_labels=10,
                         fps=4.,start=10.,duration=1.,output=None)
    return metadata,[frame,second],args


class ReferenceTests(unittest.TestCase):
    def quality(self):
        return dict(max_gap_ns=250_000_000,timestamp_tolerance_ns=1000,jump_floor_m=2.,max_speed_mps={'car':55.})
    def row(self,t,generation=0,x=None):
        return dict(bag_id='bag',reset_index=0,track_id='7',generation_start_ns=generation,
            observation_time_ns=t,tracking_epoch_ns=t,frame_id='odom',class_id='car',x=t/1e9 if x is None else x,y=0.,z=0.)
    def test_reference_does_not_bridge_gaps_or_generations(self):
        _,frames,_=example()
        rows=[self.row(10_000_000_000),self.row(10_100_000_000),self.row(10_500_000_000),
              self.row(10_200_000_000,generation=10_200_000_000,x=99.)]
        index=ReferenceIndex(rows,self.quality(),'odom')
        paths=reference_paths(frames[0],index,self.quality(),.6)['7']
        self.assertEqual(paths[1],[10.1,0.])
        self.assertTrue(all(point is None for point in paths[2:]))
    def test_unknown_class_has_no_fabricated_reference(self):
        _,frames,_=example();frames[0]['actors'][0]['class_id']='unknown'
        index=ReferenceIndex([self.row(10_000_000_000)],self.quality(),'odom')
        self.assertEqual(reference_paths(frames[0],index,self.quality(),6),{})
    def test_missing_reference_keeps_nan_breaks(self):
        values=path_points([[1,2],None,[3,4]],np.array([1,1]))
        self.assertTrue(np.isnan(values[1]).all())
        np.testing.assert_array_equal(values[[0,2]],[[0,1],[2,3]])


class ModelTests(unittest.TestCase):
    def test_modes_are_stably_probability_ranked(self):
        result=modes([.2,.6,.2],[[[1,0]],[[2,0]],[[3,0]]])
        self.assertEqual([m['xy_m'][0][0] for m in result],[2,1,3])
        self.assertEqual(result[0]['start_s'],.1)
        with self.assertRaises(ValueError):modes([1.],[[[float('nan'),0.]]])
    def test_cv_uses_only_observed_state_and_excludes_ego(self):
        state=dict(x=2.,y=3.,vx_mps=1.,vy_mps=-2.)
        payload=dict(actors=[dict(track_id='7',is_ego=False,states=[state]),dict(track_id='AV',is_ego=True,states=[state])])
        original=deepcopy(payload);result=ConstantVelocity().predict(payload)
        self.assertEqual(list(result),['7'])
        np.testing.assert_allclose(result['7'][0]['xy_m'][-1],[8,-9])
        self.assertEqual(payload,original)
    def test_invalid_model_is_actionable(self):
        with self.assertRaisesRegex(ValueError,'Unknown model'):create_model('not-a-model','cpu',{},512)


class RenderTests(unittest.TestCase):
    def test_synchronized_scale_lanes_modes_and_outside_legend(self):
        metadata,frames,args=example();fig,update=create_scene(metadata,frames,args)
        try:
            groups=update(frames[0],10.1)
            self.assertEqual(len(groups[0]['lanes'].get_segments()),2)
            self.assertEqual(len(groups[0]['forecast'].get_segments()),6)
            self.assertEqual(len(groups[0]['reference'].get_segments()[0]),61)
            self.assertEqual(fig.axes[0].get_xlim(),fig.axes[1].get_xlim())
            self.assertEqual(fig.axes[0].get_ylim(),fig.axes[1].get_ylim())
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            legend=fig.legends[0].get_window_extent(renderer)
            self.assertLess(legend.y1,min(ax.get_window_extent(renderer).y0 for ax in fig.axes))
        finally:plt.close(fig)
    def test_light_camera_follows_ego_heading_and_uses_dashed_forecasts(self):
        metadata,frames,args=example();metadata['models']={'original':{}}
        args.camera='heading-up';args.smooth_camera=False;args.smooth_motion=False
        frame=frames[0];frame['ego']=dict(frame['ego'],x=10.,y=20.,heading_rad=0.)
        frame['actors'][0]['current']=dict(frame['actors'][0]['current'],x=12.,y=20.)
        frame['predictions']={'original':{'7':modes([1.],[[[10.+.1*i,20.] for i in range(1,61)]])}}
        frame['reference']={'7':[[10.+.2*i,20.] for i in range(61)]}
        before=deepcopy(frames)
        fig,update=create_scene(metadata,frames,args)
        try:
            group=update(frame,10.)[0]
            np.testing.assert_allclose(group['ego'].get_data(),[[0.],[0.]],atol=1e-10)
            np.testing.assert_allclose(group['forecast'].get_segments()[0][-1],[0.,6.],atol=1e-10)
            np.testing.assert_allclose(group['reference'].get_segments()[0][-1],[0.,12.],atol=1e-10)
            self.assertIsNotNone(group['forecast'].get_linestyles()[0][1])
            self.assertIsNone(group['reference'].get_linestyles()[0][1])
            self.assertEqual(group['ax'].get_xlim(),(-args.radius,args.radius))
            self.assertEqual(frames,before)
            # Moving/turning ego changes every displayed path by the same rigid transform.
            frame['ego'].update(x=14.,heading_rad=np.pi/2)
            group=update(frame,10.)[0]
            np.testing.assert_allclose(group['forecast'].get_segments()[0][-1],[2.,0.],atol=1e-10)
            np.testing.assert_allclose(group['reference'].get_segments()[0][-1],[8.,0.],atol=1e-10)
        finally:plt.close(fig)

    def test_light_world_camera_preserves_world_axes(self):
        metadata,frames,args=example();args.camera='world'
        fig,update=create_scene(metadata,frames,args)
        try:
            group=update(frames[0],10.)[0]
            np.testing.assert_allclose(group['forecast'].get_segments()[0][-1],[60.,.2])
            self.assertIn('World x',group['ax'].get_xlabel())
        finally:plt.close(fig)

    def test_cached_shorter_horizon_and_top_k(self):
        metadata,frames,args=example();args.horizon=3.;args.top_k=2
        fig,update=create_scene(metadata,frames,args)
        try:
            groups=update(frames[0],10.)
            self.assertEqual(len(groups[0]['forecast'].get_segments()),2)
            self.assertEqual(len(groups[0]['reference'].get_segments()[0]),31)
            self.assertEqual(len(groups[0]['forecast'].get_segments()[0]),31)
        finally:plt.close(fig)
    def test_cache_round_trip_and_nonmonotonic_rejection(self):
        metadata,frames,_=example()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'frames.gz';save_cache(path,metadata,frames)
            self.assertEqual(load_cache(path),(metadata,frames))
            save_cache(path,metadata,[frames[0],frames[0]])
            with self.assertRaisesRegex(ValueError,'increasing'):load_cache(path)
    def test_file_resolution_and_wrong_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bag.mcap';path.touch()
            self.assertEqual(resolve_bag(path)['uri'],str(path))
            wrong=Path(directory)/'bag.csv';wrong.touch()
            with self.assertRaises(ValueError):resolve_bag(wrong)
    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'requires ffmpeg')
    def test_real_mp4_duration_and_preview(self):
        metadata,frames,args=example()
        with tempfile.TemporaryDirectory() as directory:
            args.output=Path(directory)/'example.mp4';args.dpi=51
            count=render(metadata,frames,args)
            self.assertEqual(count,4)
            self.assertTrue(args.output.with_suffix('.png').is_file())
            result=subprocess.run(['ffprobe','-v','error','-show_entries','stream=nb_frames,width,height',
                '-of','json',str(args.output)],capture_output=True,text=True,check=True)
            stream=json.loads(result.stdout)['streams'][0]
            self.assertEqual(int(stream['nb_frames']),4)
            self.assertEqual(stream['width']%2,0);self.assertEqual(stream['height']%2,0)


class CausalCollectionTests(unittest.TestCase):
    def test_future_reference_is_never_supplied_to_model(self):
        calls=[]
        class FakeModel:
            provenance={'kind':'cv'}
            def predict(self,payload,track_id):
                calls.append(deepcopy(payload))
                return {'7':modes([1.],[[[payload['cutoff']/1e9+.1,0.]]])}
            def close(self):pass
        class Processor:
            def __init__(self,*a):self.store=SimpleNamespace(epoch_ns=None)
            def report(self):return {}
            def consume(self,event):
                epoch=event.index*100_000_000;self.store.epoch_ns=epoch
                state=dict(x=epoch/1e9,y=0.,heading_rad=0.,vx_mps=1.,vy_mps=0.)
                actor=dict(track_id='7',class_id='car',size=[4,2,1],states=[state],active_at_cutoff=True,generation_start_ns=0)
                snapshot=dict(actors=[actor],ego=dict(states=[state]))
                frame=SimpleNamespace(snapshot=snapshot,active_map=dict(geometry=dict(lane_segments={})),
                    epoch_ns=epoch,bag_id='bag',reset_index=0,status='ready',payload=dict(cutoff=epoch))
                label=dict(bag_id='bag',reset_index=0,track_id='7',generation_start_ns=0,
                    observation_time_ns=epoch,tracking_epoch_ns=epoch,frame_id='odom',class_id='car',x=epoch/1e9,y=0.,z=0.)
                return frame,[label]
        args=SimpleNamespace(reader_config=None,sample_hz=10.,track_id=None,tracking_topic=None,
            odometry_topic=None,map_topic=None,working_frame=None,bag='ignored',bag_root=None,model=['cv'],
            device='cpu',start=.1,duration=.1,horizon=.1)
        events=[SimpleNamespace(index=i,role='tracking') for i in range(5)]
        with patch('training.data.bag_reader.ros_modules',return_value={}), \
             patch('training.data.bag_reader.CausalProcessor',Processor), \
             patch('training.data.bag_reader.BagEvents',return_value=iter(events)), \
             patch('benchmark.evaluation.bag_rendering.resolve_bag',return_value=dict(bag_id='bag',uri='ignored')), \
             patch('benchmark.evaluation.bag_models.create_model',return_value=('cv',FakeModel())):
            metadata,frames=collect(args)
        self.assertEqual([p['cutoff'] for p in calls],[0,100_000_000,200_000_000])
        self.assertTrue(frames[-1]['display_only'])
        self.assertEqual(frames[-1]['predictions'],{})
        self.assertEqual(frames[-1]['epoch_ns'],300_000_000)
        self.assertTrue(all(set(p)=={'cutoff'} for p in calls))
        target=next(f for f in frames if f['epoch_ns']==100_000_000)
        np.testing.assert_allclose(target['reference']['7'][1],[.2,0.])


if __name__=='__main__':unittest.main()