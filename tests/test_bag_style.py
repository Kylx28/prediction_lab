"""Reference-video style: geometry, honest error overlays and display-only metrics."""
from copy import deepcopy
import math
import unittest

import numpy as np
import matplotlib.pyplot as plt

from benchmark.evaluation.bag_style import (camera_transform,camera_pose,consensus_index,
    score_modes,error_color,metric_series,GOOD,MEDIUM,BAD,UNKNOWN,BG)
from benchmark.evaluation.bag_rendering import create_scene,parser
from tests.test_bag_rendering import example


def options():
    metadata,frames,args=example()
    args.style='dark';args.camera='heading-up';args.smooth_camera=True
    args.show_labels=False;args.range_step=10.;args.model_label=[]
    return metadata,frames,args


def trajectories():
    truth=[[i*.1,0.] for i in range(61)]
    wrong=[[x+10.,y] for x,y in truth[1:]]
    correct=truth[1:]
    candidates=[dict(probability=.9,start_s=.1,dt_s=.1,xy_m=wrong),
                dict(probability=.1,start_s=.1,dt_s=.1,xy_m=correct)]
    return candidates,truth


class MetricTests(unittest.TestCase):
    def test_top1_and_oracle_remain_distinct(self):
        candidates,truth=trajectories()
        score=score_modes(candidates,truth,6.)
        self.assertAlmostEqual(score['minade'],0.)
        self.assertAlmostEqual(score['top_ade'],10.)
        self.assertAlmostEqual(score['top_fde'],10.)
        self.assertEqual(score['chosen'],0)
        self.assertAlmostEqual(score['consensus_fde'],10.)

    def test_partial_reference_and_short_forecast_are_not_scored(self):
        candidates,truth=trajectories()
        truth[30]=None
        self.assertIsNone(score_modes(candidates,truth,6.))
        candidates,truth=trajectories();candidates[0]['xy_m']=candidates[0]['xy_m'][:30]
        self.assertIsNone(score_modes(candidates,truth,6.))

    def test_consensus_does_not_use_reference_and_ties_prefer_probability(self):
        paths=np.array([[[0.,0.],[1.,0.]],[[0.,0.],[1.,0.]],[[0.,0.],[10.,0.]]])
        self.assertEqual(consensus_index(paths,[.1,.8,.1]),1)
        candidates,truth=trajectories()
        changed=[[x+100.,y] for x,y in truth]
        self.assertEqual(score_modes(candidates,truth,6.)['chosen'],score_modes(candidates,changed,6.)['chosen'])

    def test_box_thresholds_and_unavailable_reference(self):
        self.assertEqual(error_color(None),UNKNOWN)
        self.assertEqual(error_color({'top_fde':.99}),GOOD)
        self.assertEqual(error_color({'top_fde':1.}),MEDIUM)
        self.assertEqual(error_color({'top_fde':3.}),MEDIUM)
        self.assertEqual(error_color({'top_fde':3.01}),BAD)

    def test_clip_means_do_not_count_video_frames_or_other_clip_times(self):
        metadata,frames,args=options()
        results=metric_series(frames,'original',args)
        self.assertEqual([v[1]['n'] for v in results],[1,2])
        args.start=10.5;args.duration=.1
        results=metric_series(frames,'original',args)
        self.assertEqual([v[1]['n'] for v in results],[0,1])
        self.assertEqual(frames[0]['reference']['7'][0],[0.,0.])


class CameraTests(unittest.TestCase):
    def test_forward_is_up_and_rigid_distance_is_preserved(self):
        points=np.array([[2.,3.],[3.,3.],[2.,4.]])
        local=camera_transform(points,[2.,3.],0.)
        np.testing.assert_allclose(local,[[0,0],[0,1],[-1,0]],atol=1e-10)
        rotated=camera_transform(points,[2.,3.],math.pi/2)
        np.testing.assert_allclose(rotated,[[0,0],[1,0],[0,1]],atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(local,axis=1),np.linalg.norm(rotated,axis=1))

    def test_camera_smoothing_wraps_heading_and_leaves_data_unchanged(self):
        metadata,frames,args=options();frames=deepcopy(frames)
        frames[0]['ego']=dict(frames[0]['ego'],heading_rad=3.1)
        frames[1]['ego']=dict(frames[1]['ego'],x=2.,heading_rad=-3.1)
        original=deepcopy(frames)
        center,heading=camera_pose(frames,0,10.25,args,metadata['sample_hz'])
        np.testing.assert_allclose(center,[1,0])
        self.assertAlmostEqual(heading,math.pi)
        self.assertEqual(frames,original)
        args.smooth_camera=False
        self.assertAlmostEqual(camera_pose(frames,0,10.25,args,2.)[1],3.1)

    def test_no_camera_interpolation_across_track_generation(self):
        metadata,frames,args=options();args.track_id=7
        frames[1]['actors'][0]['generation_start_ns']=20
        frames[1]['actors'][0]['current']=dict(frames[1]['actors'][0]['current'],x=100.)
        center,_=camera_pose(frames,0,10.25,args,2.)
        np.testing.assert_allclose(center,[0,0])


class LayoutTests(unittest.TestCase):
    def test_dark_panels_preserve_data_and_keep_legends_outside_map(self):
        metadata,frames,args=options();before=deepcopy(frames)
        fig,update=create_scene(metadata,frames,args)
        try:
            groups=update(frames[0],10.)
            self.assertEqual(tuple(round(v,3) for v in fig.get_size_inches()),(19.2,10.8))
            self.assertEqual(len(groups[0]['forecast'].get_segments()),6)
            self.assertEqual(len(groups[0]['consensus'].get_segments()),1)
            colors=groups[0]['forecast'].get_colors()
            self.assertGreater(colors[0,3],colors[-1,3])
            self.assertEqual(frames,before)
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            for group in groups:
                self.assertLess(group['legend'].get_window_extent(renderer).y1,
                                group['ax'].get_window_extent(renderer).y0)
            previous=groups[0]['totals']['n']
            update(frames[0],10.1)
            self.assertEqual(groups[0]['totals']['n'],previous)
            self.assertFalse(groups[0]['labels'])
        finally:plt.close(fig)

    def test_cli_exposes_reference_style_controls(self):
        args=parser().parse_args(['15','--output','example.mp4'])
        self.assertEqual(args.style,'light');self.assertEqual(args.camera,'heading-up')
        self.assertTrue(args.smooth_camera)
        args=parser().parse_args(['--cache','cached.gz','--output','example.mp4','--style','light','--no-smooth-camera'])
        self.assertEqual(args.style,'light');self.assertFalse(args.smooth_camera)


if __name__=='__main__':unittest.main()