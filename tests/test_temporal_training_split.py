"""Same-drive holdouts must not masquerade as independent sessions."""
from copy import deepcopy
import unittest

from training.data.splits import assign_bags,split_readiness,validate_membership


class TemporalSplitTests(unittest.TestCase):
    def setUp(self):
        self.plan=dict(schema_version=1,reviewed=True,review_notes='User-requested temporal holdout',
            validation_scope='same_drive_temporal_holdout',minimum_temporal_gap_s=60,
            groups={'early':dict(bag_patterns=['bag0'],split='train'),
                    'late':dict(bag_patterns=['bag2'],split='val')})
        self.assigned=assign_bags(['bag0','bag2'],self.plan)
        self.rows=[dict(bag_id='bag0',**self.assigned['bag0'],history_start_ns=0,future_end_ns=100_000_000_000),
                   dict(bag_id='bag2',**self.assigned['bag2'],history_start_ns=205_000_000_000,future_end_ns=300_000_000_000)]

    def test_explicit_scope_and_actual_window_buffer(self):
        checks=validate_membership(self.rows,self.assigned,self.plan)
        self.assertTrue(checks['whole_bag_assignment'])
        self.assertFalse(checks['whole_session_assignment'])
        self.assertTrue(checks['whole_temporal_block_assignment'])
        self.assertEqual(checks['observed_window_gaps_s'],{'train_to_val':105.})
        ready=split_readiness(self.plan,{'train':2,'val':1})
        self.assertTrue(ready['training_ready'])
        self.assertFalse(ready['independent_validation'])

    def test_overlap_or_insufficient_embargo_rejected(self):
        for start in (99,120):
            rows=deepcopy(self.rows);rows[1]['history_start_ns']=start*1_000_000_000
            with self.assertRaisesRegex(ValueError,'buffer'):validate_membership(rows,self.assigned,self.plan)

    def test_unknown_scope_and_bad_buffer_rejected(self):
        plan=deepcopy(self.plan);plan['validation_scope']='random_windows'
        with self.assertRaises(ValueError):assign_bags(['bag0'],plan)
        plan=deepcopy(self.plan);plan['minimum_temporal_gap_s']=float('nan')
        with self.assertRaises(ValueError):validate_membership(self.rows,self.assigned,plan)

    def test_unreviewed_temporal_split_still_blocks_training(self):
        self.plan['reviewed']=False
        self.assertFalse(split_readiness(self.plan,{'train':2,'val':1})['training_ready'])

    def test_test_partition_must_also_respect_temporal_buffer(self):
        self.plan['groups']['final']=dict(bag_patterns=['bag4'],split='test')
        assigned=assign_bags(['bag0','bag2','bag4'],self.plan)
        rows=self.rows+[dict(bag_id='bag4',**assigned['bag4'],history_start_ns=350_000_000_000,
                            future_end_ns=450_000_000_000)]
        with self.assertRaisesRegex(ValueError,'buffer'):validate_membership(rows,assigned,self.plan)
        rows[-1]['history_start_ns']=405_000_000_000
        checks=validate_membership(rows,assigned,self.plan)
        self.assertEqual(checks['observed_window_gaps_s']['val_to_test'],105.)

    def test_full_collection_is_default_with_disjoint_holdouts(self):
        import json
        from benchmark.project_paths import project_path
        from training.data.bag_reader import load_config
        from training.data.scene_builder import load_scene_config
        from training.runner import load_training_config
        reader=load_config();scenes=load_scene_config();training=load_training_config()
        plan=json.loads(project_path(scenes['split_plan']).read_text())
        self.assertTrue(reader['bag_root'].endswith('2026-10-28_manual_driving_full'))
        self.assertEqual(training['dataset'],scenes['output'])
        self.assertEqual(reader['output']+'/summary.json',scenes['reader_audit'])
        assignments=assign_bags(reader['bag_patterns'],plan)
        actual={split:{int(bag.rsplit('_',1)[1]) for bag,value in assignments.items() if value['split']==split}
                for split in ('train','val','test')}
        self.assertEqual(actual,{'train':set(range(38))-{30},'val':set(range(39,47)),'test':set(range(48,56))})
        self.assertEqual(len(assignments),53)
        self.assertEqual({int(b['bag_id'].rsplit('_',1)[1]) for b in plan['excluded_bags']},{30,38,47})
        missing_map=next(b for b in plan['excluded_bags'] if b['bag_id'].endswith('_30'))
        self.assertEqual(missing_map['reason'],'no_supported_nondegenerate_local_map')
        self.assertEqual(plan['validation_scope'],'same_drive_temporal_holdout')


if __name__=='__main__':unittest.main()
