"""Smooth display motion while preserving actual forecast paths and metrics."""
from copy import deepcopy
import math
import unittest

import numpy as np
import matplotlib.pyplot as plt

from benchmark.evaluation.bag_motion import display_frame,forecast_layers
from benchmark.evaluation.bag_rendering import create_scene,parser
from tests.test_bag_style import options


def scene():
    metadata,frames,args=options()
    args.smooth_motion=True;args.forecast_fade=.12;args.smooth_camera=False;args.camera='world'
    frames=deepcopy(frames)
    first,second=frames
    first['actors'][0]['current']=dict(first['actors'][0]['current'],heading_rad=3.1)
    second['actors'][0]['current']=dict(second['actors'][0]['current'],x=1.,heading_rad=-3.1)
    second['ego']=dict(second['ego'],x=2.)
    second['reference']['7']=[[1.+i*.2,0.] for i in range(61)]
    for prediction in second['predictions'].values():
        for mode in prediction['7']:mode['xy_m']=[[x+10,y] for x,y in mode['xy_m']]
    return metadata,frames,args


class MotionTests(unittest.TestCase):
    def test_midpoint_position_yaw_and_ego_without_mutation(self):
        metadata,frames,args=scene();before=deepcopy(frames)
        visual=display_frame(frames,0,10.25,args,2.)
        actor=visual['actors'][0]
        self.assertAlmostEqual(actor['current']['x'],.5)
        self.assertAlmostEqual(actor['current']['heading_rad'],math.pi)
        self.assertAlmostEqual(visual['ego']['x'],1.)
        self.assertEqual(frames,before)
        self.assertIs(visual['predictions'],frames[0]['predictions'])

    def test_disabled_and_last_sample_do_not_invent_motion(self):
        metadata,frames,args=scene();args.smooth_motion=False
        self.assertIs(display_frame(frames,0,10.25,args,2.),frames[0])
        args.smooth_motion=True
        last=display_frame(frames,1,10.75,args,2.)
        self.assertEqual(last['actors'][0]['current'],frames[1]['actors'][0]['current'])

    def test_reset_reuse_class_change_and_long_gap_are_not_interpolated(self):
        for change in ('reset','generation','class','gap','missing_grid'):
            metadata,frames,args=scene()
            if change=='reset':frames[1]['reset_index']=1
            elif change=='generation':frames[1]['actors'][0]['generation_start_ns']=99
            elif change=='class':frames[1]['actors'][0]['class_id']='truck'
            elif change=='gap':frames[1]['relative_s']=20.
            else:frames[1]['actors'][0]['history']=[None]*49+[frames[1]['actors'][0]['current']]
            with self.subTest(change=change):
                visual=display_frame(frames,0,10.25,args,2.)
                self.assertEqual(visual['actors'][0]['current'],frames[0]['actors'][0]['current'])

    def test_reference_window_stays_aligned_with_actual_forecast_cutoff(self):
        metadata,frames,args=scene()
        visual=display_frame(frames,0,10.25,args,2.)
        self.assertIs(visual['reference'],frames[0]['reference'])
        self.assertEqual(visual['reference']['7'][0],[0.,0.])
        self.assertEqual(visual['reference']['7'][-1],[12.,0.])


class ForecastTests(unittest.TestCase):
    def test_crossfade_contains_only_actual_snapshots(self):
        metadata,frames,args=scene();before=deepcopy(frames)
        layers=forecast_layers(frames,1,10.56,args,2.)
        self.assertEqual(len(layers),2)
        self.assertIs(layers[0][0],frames[0]);self.assertIs(layers[1][0],frames[1])
        np.testing.assert_allclose([weight for _,weight in layers],[.5,.5])
        self.assertEqual(frames,before)
        self.assertEqual(forecast_layers(frames,1,10.8,args,2.),[(frames[1],1.)])
        args.forecast_fade=0
        self.assertEqual(forecast_layers(frames,1,10.56,args,2.),[(frames[1],1.)])

    def test_rendered_forecasts_are_not_morphed_and_metrics_stay_at_real_cutoff(self):
        metadata,frames,args=scene();fig,update=create_scene(metadata,frames,args)
        try:
            groups=update(frames[1],10.56)
            source_paths=groups[0]['forecast'].get_segments()
            self.assertEqual(len(source_paths),12)
            references=groups[0]['reference'].get_segments()
            self.assertEqual(len(references),2)
            np.testing.assert_allclose(references[0]+groups[0]['camera'][0],frames[0]['reference']['7'])
            np.testing.assert_allclose(references[1]+groups[0]['camera'][0],frames[1]['reference']['7'])
            # World camera at x=0: both original paths remain intact.
            np.testing.assert_allclose(source_paths[0][1]+groups[0]['camera'][0],frames[0]['predictions']['original']['7'][0]['xy_m'][0])
            np.testing.assert_allclose(source_paths[6][1]+groups[0]['camera'][0],frames[1]['predictions']['original']['7'][0]['xy_m'][0])
            total=groups[0]['totals'].copy()
            update(frames[1],10.58)
            self.assertEqual(groups[0]['totals'],total)
        finally:plt.close(fig)

    def test_new_generation_or_missing_forecast_never_fades_stale_output(self):
        for change in ('generation','missing'):
            metadata,frames,args=scene()
            if change=='generation':frames[1]['actors'][0]['generation_start_ns']=99
            else:frames[1]['predictions']['original']={}
            fig,update=create_scene(metadata,frames,args)
            try:
                groups=update(frames[1],10.56)
                self.assertEqual(len(groups[0]['forecast'].get_segments()),6 if change=='generation' else 0)
            finally:plt.close(fig)

    def test_cli_defaults_to_30fps_smoothing_with_opt_out(self):
        args=parser().parse_args(['15','--output','test.mp4'])
        self.assertEqual(args.fps,30.)
        self.assertTrue(args.smooth_motion);self.assertGreater(args.forecast_fade,0.)
        args=parser().parse_args(['15','--output','test.mp4','--no-smooth-motion','--forecast-fade','0'])
        self.assertFalse(args.smooth_motion);self.assertEqual(args.forecast_fade,0.)


if __name__=='__main__':unittest.main()