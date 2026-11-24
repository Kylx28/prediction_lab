"""Inventory correctness without ROS, including leakage-relevant segmentation."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from benchmark.project_paths import PROJECT_ROOT, cmake_source_directory, model_settings
from training.data.inventory import (TrackStatistics, collection_group, discover_bags,
                                     fingerprint, schema_check, select_topics, validate_config)


def message(t, x=0., cls="car", frame="odom", track_id=1, state_time=None):
    def stamp(time):
        ns=round(time*1e9)
        return NS(sec=ns//1_000_000_000,nanosec=ns%1_000_000_000)
    state=NS(stamp=stamp(t if state_time is None else state_time),
             center=NS(position=NS(x=x,y=0.)))
    return NS(header=NS(stamp=stamp(t),frame_id=frame),
              objects=[NS(track_id=track_id,class_id=cls,history=[state])])


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((PROJECT_ROOT/"config/training/artemis_inventory.json").read_text())

    def test_discovery_groups_split_files_and_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/"split";folder.mkdir()
            (folder/"a.mcap").touch();(folder/"b.mcap").touch()
            (folder/"metadata.yaml").write_text('rosbag2_bagfile_information:\n  relative_file_paths: [a.mcap, b.mcap]\n  storage_identifier: mcap\n')
            (root/"raw.mcap").touch()
            bags=discover_bags(root)
            self.assertEqual(len(bags),2)
            self.assertEqual(sorted(len(b['files']) for b in bags),[1,2])

    def test_sampled_hash_is_never_marked_full_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'data';path.write_bytes(b'example')
            sampled=fingerprint(path)
            self.assertNotIn('sha256',sampled)
            self.assertIn('sampled_sha256',sampled)
            self.assertIn('sha256',fingerprint(path,'full'))

    def test_group_same_date_conservatively(self):
        self.assertEqual(collection_group('2026-10-28_manual_driving_0',self.config),
                         collection_group('2026-10-28_manual_driving_28',self.config))
        self.config['grouping']['overrides']={'*cut-in*':'session-a'}
        self.assertEqual(collection_group('2026-10-18_car_cut-in',self.config),'session-a')

    def test_zero_message_topic_does_not_count_as_available(self):
        topics=[dict(name='/tracking/objects',type=self.config['expected_types']['tracking'],message_count=0)]
        selected,reasons=select_topics(topics,self.config)
        self.assertIsNone(selected['tracking'])
        self.assertIn('missing_tracking_topic',reasons)

    def test_nested_schema_and_equivalent_ros_spellings(self):
        definition=NS(encoding='ros2msg',encoded_message_definition='''float64[] data
Point position
string<=16 label
uint8 OK=1
================================================================================
MSG: example/Point
float64 x
''')
        types={'example/msg/Scene':{'data':'sequence<double>','position':'example/Point','label':'string<16>'},
               'example/msg/Point':{'x':'double'}}
        def resolve(name):
            return NS(get_fields_and_field_types=lambda:types[name])
        self.assertEqual(schema_check(definition,'example/msg/Scene',resolve)['status'],'field_layout_match')
        types['example/msg/Point']['extra']='uint8'
        self.assertEqual(schema_check(definition,'example/msg/Scene',resolve)['status'],'incompatible')

    def test_full_window_estimate_and_frequency(self):
        stats=TrackStatistics(self.config['estimates'])
        for i in range(221):stats.update(message(i*.1,x=i*.1))
        report=stats.report()
        self.assertEqual(report['preliminary_complete_target_windows'],23)
        self.assertAlmostEqual(report['header_frequency_median_hz'],10)
        self.assertAlmostEqual(report['required_span_s'],10.9)

    def test_sequence_bound_widening_is_compatible_but_field_addition_is_not(self):
        definition=NS(encoding='ros2msg',encoded_message_definition='float64[<=20] history\n')
        types={'history':'sequence<double, 240>'}
        resolve=lambda name:NS(get_fields_and_field_types=lambda:types)
        self.assertEqual(schema_check(definition,'example/msg/Track',resolve)['status'],'compatible_bound_widening')
        types['history']='sequence<double, 10>'
        self.assertEqual(schema_check(definition,'example/msg/Track',resolve)['status'],'incompatible')
        types['history']='sequence<double, 240>'
        types['new_field']='uint8'
        self.assertEqual(schema_check(definition,'example/msg/Track',resolve)['status'],'incompatible')

    def test_discontinuities_prevent_windows_across_segments(self):
        stats=TrackStatistics(self.config['estimates'])
        for i in range(80):stats.update(message(i*.1))
        for i in range(90,160):stats.update(message(i*.1))
        report=stats.report()
        self.assertEqual(report['diagnostics']['long_gaps'],1)
        self.assertEqual(report['preliminary_complete_target_windows'],0)

    def test_class_frame_and_position_changes_split_tracks(self):
        stats=TrackStatistics(self.config['estimates'])
        stats.update(message(0))
        stats.update(message(.1,cls='truck'))
        stats.update(message(.2,cls='truck',frame='map'))
        stats.update(message(.3,x=100,cls='truck',frame='map'))
        self.assertEqual(stats.report()['segments'],4)

    def test_duplicate_future_and_invalid_samples_do_not_inflate_windows(self):
        stats=TrackStatistics(self.config['estimates'])
        stats.update(message(1))
        stats.update(message(1.1,state_time=1))
        stats.update(message(1.2,state_time=2))
        stats.update(message(1.3,x=float('nan')))
        r=stats.report()
        self.assertEqual(r['diagnostics']['duplicate_observations'],1)
        self.assertEqual(r['diagnostics']['future_observations'],1)
        self.assertEqual(r['diagnostics']['invalid_position_or_frame'],1)
        self.assertEqual(r['preliminary_complete_target_windows'],0)

    def test_invalid_config_rejected(self):
        for key,value in [('scan_mode','unexpected'),('max_tracking_messages',0)]:
            config=copy.deepcopy(self.config);config[key]=value
            with self.assertRaises(ValueError):validate_config(config)


class ProjectPathTests(unittest.TestCase):
    def test_model_paths_relative_to_project_not_working_directory(self):
        source={'upstream':'external/SIMPL','checkpoint':'checkpoints/test.tar'}
        resolved=model_settings(source,Path('/new/root'))
        self.assertEqual(resolved['upstream'],'/new/root/external/SIMPL')
        self.assertEqual(source['checkpoint'],'checkpoints/test.tar')

    def test_cmake_cache_must_belong_to_this_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);build=root/'build';build.mkdir()
            (build/'CMakeCache.txt').write_text(f'CMAKE_HOME_DIRECTORY:INTERNAL={root}\n')
            self.assertEqual(cmake_source_directory(build,root),root)
            with self.assertRaises(ValueError):cmake_source_directory(build,root/'other')


if __name__=='__main__':unittest.main()
