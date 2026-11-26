"""Causal input isolation and ROS transform semantics for the offline reader."""
from copy import deepcopy
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from training.data.bag_reader import (BagEvent,CausalProcessor,input_digest,load_config,
                                     selected_bags,validate_config)

ROS_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("rclpy","lanelet2"))


class ReaderConfigurationTests(unittest.TestCase):
    def test_default_selection_excludes_large_bags(self):
        config=load_config()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("2026-10-28_manual_driving_0","2026-10-28_manual_driving_15",
                         "2026-10-28_manual_driving_28","2026-10-28_manual_driving_38",
                         "2026-10-28_manual_driving_30",
                         "2026-10-28_manual_driving_47","2026-10-28_manual_driving_55",
                         "2026-10-18_car_overtake"):
                (Path(tmp)/(name+'.mcap')).touch()
            config['bag_root']=tmp
            selected=selected_bags(config)
            self.assertEqual(len(selected),4)
            self.assertTrue(all('manual_driving' in entry['bag_id'] for entry in selected))

    def test_invalid_config_rejected(self):
        for key,value in [('origin_stride_ns',0),('target_track_id',-2),
                          ('max_scene_tokens',1),('odometry_twist_in_child_frame','true')]:
            config=load_config();config[key]=value
            with self.assertRaises(ValueError):validate_config(config)

    def test_audit_sampling_cannot_reduce_or_duplicate_requested_checks(self):
        from scripts.audit_manual_training_inputs import validate_schedule
        self.assertEqual(validate_schedule([.1,.3,.5],3),[.1,.3,.5])
        for fractions in ([.1,.3],[.1,.1,.5],[.3,.1,.5],[0.,.3,1.],[float('nan'),.3,.5]):
            with self.assertRaises(ValueError):validate_schedule(fractions,3)

    def test_map_cache_alias_does_not_change_input_identity(self):
        original={'actors':[{'x':1}],'map_geometry':{'lane_segments':{}},'map_cache_source':{'extra':1}}
        other=deepcopy(original);other['map_cache_source']={'extra':2}
        self.assertEqual(input_digest(original),input_digest(other))
        other['actors'][0]['x']=2
        self.assertNotEqual(input_digest(original),input_digest(other))


@unittest.skipUnless(ROS_AVAILABLE,'Source ROS Jazzy and use the original-model environment')
class CausalReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import lanelet2
        from autoronto_msgs.msg import LaneletMapBin,TrackedObject,TrackedObjectArray,TrackedObjectInstance
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from tf2_msgs.msg import TFMessage
        cls.Map,cls.Track,cls.Tracking,cls.State=LaneletMapBin,TrackedObject,TrackedObjectArray,TrackedObjectInstance
        cls.Transform,cls.Odom,cls.TF=TransformStamped,Odometry,TFMessage
        core=lanelet2.core
        left=core.LineString3d(101,[core.Point3d(1,0,2,0),core.Point3d(2,100,2,0)])
        right=core.LineString3d(102,[core.Point3d(3,0,0,0),core.Point3d(4,100,0,0)])
        left.attributes['type']=right.attributes['type']='virtual'
        lane=core.Lanelet(103,left,right);lane.attributes['subtype']='road'
        lane_map=core.LaneletMap();lane_map.add(lane)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'map.bin'
            lanelet2.io.write(str(path),lane_map,lanelet2.io.Origin(0.,0.))
            cls.map_bytes=path.read_bytes()

    def setUp(self):
        config=load_config();config['origin_stride_ns']=1
        self.processor=CausalProcessor('test-bag',config)
        self.index=0

    @staticmethod
    def stamp(message,t):
        ns=round(t*1e9);message.sec=ns//1_000_000_000;message.nanosec=ns%1_000_000_000

    def event(self,role,message):
        event=BagEvent(self.index,1_000_000_000+self.index,role,message)
        self.index+=1
        return self.processor.consume(event)

    def tracking(self,t,x=1.,frame='odom',state_time=None):
        msg=self.Tracking();msg.header.frame_id=frame;self.stamp(msg.header.stamp,t)
        track=self.Track(track_id=7,class_id='car')
        track.size.x,track.size.y,track.size.z=4.,2.,1.
        state=self.State();self.stamp(state.stamp,t if state_time is None else state_time)
        state.center.position.x=x;state.center.orientation.w=1.
        state.velocity.x=1.;track.history.append(state);msg.objects.append(track)
        return msg

    def odometry(self,t,yaw=0.,velocity=0.):
        msg=self.Odom();msg.header.frame_id='odom';msg.child_frame_id='base_link'
        self.stamp(msg.header.stamp,t)
        msg.pose.pose.orientation.z=math.sin(yaw/2);msg.pose.pose.orientation.w=math.cos(yaw/2)
        msg.twist.twist.linear.x=velocity
        return msg

    def map(self,epoch=1):
        msg=self.Map();msg.header.frame_id='odom';msg.epoch=epoch
        msg.frame_from_map.rotation.w=1.
        msg.frame_from_map.translation.x=1000.  # Metadata, not a second coordinate transform.
        msg.data=list(self.map_bytes)
        return msg

    def static_tf(self,x=10.,yaw=math.pi/2):
        transform=self.Transform();transform.header.frame_id='odom';transform.child_frame_id='sensor'
        transform.transform.translation.x=x
        transform.transform.rotation.z=math.sin(yaw/2);transform.transform.rotation.w=math.cos(yaw/2)
        return self.TF(transforms=[transform])

    def ready(self,t=1.):
        self.event('map',self.map());self.event('odometry',self.odometry(t))

    def test_later_map_and_ego_do_not_repair_prior_inputs(self):
        first,_=self.event('tracking',self.tracking(1.))
        before=deepcopy(first.snapshot)
        self.assertEqual(first.status,'not_ready')
        self.event('map',self.map());self.event('odometry',self.odometry(1.))
        second,_=self.event('tracking',self.tracking(1.1))
        self.assertEqual(second.status,'ready')
        self.assertEqual(first.snapshot,before)
        self.assertIsNone(first.active_map)
        self.assertIsNone(first.payload)

    def test_future_ego_samples_are_not_used_at_an_earlier_cutoff(self):
        self.event('map',self.map());self.event('odometry',self.odometry(2.))
        first,_=self.event('tracking',self.tracking(1.))
        self.assertFalse(first.snapshot['ego_ready'])
        self.assertEqual(first.status,'not_ready')
        self.event('odometry',self.odometry(1.))
        second,_=self.event('tracking',self.tracking(1.1))
        self.assertTrue(second.snapshot['ego_ready'])
        self.assertFalse(first.snapshot['ego_ready'])

    def test_later_pose_revisions_do_not_change_first_seen_history_or_labels(self):
        self.ready()
        first,labels=self.event('tracking',self.tracking(1.,x=1.))
        digest=input_digest(first.payload)
        _,repeated=self.event('tracking',self.tracking(1.05,x=99.,state_time=1.))
        self.assertEqual(self.processor.store.tracks['7'].samples[1_000_000_000].x,1.)
        self.assertEqual(input_digest(first.payload),digest)
        self.assertEqual(len(labels),1);self.assertEqual(repeated,[])
        self.assertNotIn('labels',first.payload);self.assertNotIn('future',first.payload)

    def test_sample_time_transform_and_child_frame_velocity(self):
        self.event('tf_static',self.static_tf())
        self.event('map',self.map())
        self.event('odometry',self.odometry(1.,yaw=math.pi/2,velocity=2.))
        frame,labels=self.event('tracking',self.tracking(1.,frame='sensor'))
        actor=frame.snapshot['actors'][0]['states'][-1]
        self.assertAlmostEqual(actor['x'],10.);self.assertAlmostEqual(actor['y'],1.)
        self.assertAlmostEqual(actor['vx_mps'],0.,places=12)
        self.assertAlmostEqual(actor['vy_mps'],1.)
        ego=frame.snapshot['ego']['states'][-1]
        self.assertAlmostEqual(ego['vx_mps'],0.,places=12);self.assertAlmostEqual(ego['vy_mps'],2.)
        lane=next(iter(frame.payload['map_geometry']['lane_segments'].values()))
        self.assertEqual(lane['left_lane_boundary'][0]['x'],0.)
        self.assertEqual(labels[0]['frame_id'],'odom');self.assertAlmostEqual(labels[0]['x'],10.)

    def test_tf_arriving_later_cannot_change_a_previous_frame(self):
        self.ready()
        first,labels=self.event('tracking',self.tracking(1.,frame='sensor'))
        self.assertEqual(first.status,'not_ready');self.assertEqual(labels,[])
        snapshot=deepcopy(first.snapshot)
        self.event('tf_static',self.static_tf())
        second,_=self.event('tracking',self.tracking(1.1,frame='sensor'))
        self.assertEqual(second.status,'ready');self.assertEqual(first.snapshot,snapshot)

    def test_dynamic_tf_is_queried_at_observation_time(self):
        for t,x in ((1.,10.),(2.,20.)):
            transform=self.Transform();transform.header.frame_id='odom';transform.child_frame_id='sensor'
            self.stamp(transform.header.stamp,t)
            transform.transform.translation.x=x;transform.transform.rotation.w=1.
            self.event('tf',self.TF(transforms=[transform]))
        self.ready(1.1)
        frame,_=self.event('tracking',self.tracking(1.1,frame='sensor',state_time=1.))
        self.assertAlmostEqual(frame.snapshot['actors'][0]['states'][-1]['x'],11.)

    def test_rewind_clears_map_and_separates_label_generation(self):
        self.ready(10.)
        _,labels=self.event('tracking',self.tracking(10.))
        frame,new_labels=self.event('tracking',self.tracking(1.))
        self.assertEqual(frame.reset_index,1);self.assertIsNone(frame.active_map)
        self.assertEqual(labels[0]['reset_index'],0);self.assertEqual(new_labels[0]['reset_index'],1)

    def test_noncausal_event_order_is_rejected(self):
        self.event('odometry',self.odometry(1.))
        with self.assertRaises(ValueError):
            self.processor.consume(BagEvent(1,1,'odometry',self.odometry(2.)))
        with self.assertRaises(ValueError):
            self.processor.consume(BagEvent(0,2_000_000_000,'odometry',self.odometry(2.)))


if __name__=='__main__':unittest.main()
