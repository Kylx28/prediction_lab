"""Plain Rerun paths: selection, missing data, and immutable forecast snapshots."""
from copy import deepcopy
import unittest
import numpy as np
from tests.test_bag_rendering import example
from benchmark.evaluation.bag_rerun import forecast_layers,split_path,map_layers,actor_layers
from benchmark.evaluation.bag_tracks import track_palette
from benchmark.evaluation.bag_rendering import parser

class RerunTests(unittest.TestCase):
    def test_defaults(self):
        args=parser().parse_args(['15'])
        self.assertEqual(args.output.suffix,'.rrd')
        self.assertEqual(args.top_k,1)

    def test_selection_and_fixed_style(self):
        _,frames,_=example();frame=frames[0]
        actor=frame['actors'][0];key=actor['track_id']
        mode=dict(probability=.1,start_s=.1,dt_s=.1,xy_m=[[1.,0.],[2.,0.]])
        best=dict(probability=.9,start_s=.1,dt_s=.1,xy_m=[[10.,0.],[20.,0.]])
        frame['predictions']={'test':{key:[mode,best]}}
        palette=track_palette(frames);before=deepcopy(frame)
        paths,colors,_=forecast_layers(frame,'test',palette,6)
        self.assertEqual(len(paths),1)
        np.testing.assert_allclose(paths[0][-1],[20.,0.,.1])
        self.assertEqual(frame,before)
        best['probability']=.8
        other,other_colors,_=forecast_layers(frame,'test',palette,6)
        self.assertEqual(colors,other_colors)
        np.testing.assert_array_equal(paths[0],other[0])
        self.assertEqual(len(forecast_layers(frame,'test',palette,6,2)[0]),2)
        frame['predictions']={}
        self.assertEqual(forecast_layers(frame,'test',palette,6)[0],[])

    def test_missing_reference_not_joined(self):
        parts=split_path([[0,0],[1,0],None,[3,0],[4,0]])
        self.assertEqual(len(parts),2)
        self.assertEqual([len(p) for p in parts],[2,2])

    def test_map_and_boxes(self):
        _,frames,_=example();frame=frames[0];before=deepcopy(frame)
        palette=track_palette(frames)
        boxes,ticks,_,_=actor_layers(frame,palette)
        self.assertEqual(len(boxes['sizes']),len(frame['actors']))
        self.assertEqual(len(ticks),len(frame['actors']))
        self.assertTrue(map_layers(frame)['boundaries'])
        self.assertEqual(frame,before)

if __name__=='__main__':unittest.main()