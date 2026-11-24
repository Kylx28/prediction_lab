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


if __name__=='__main__':unittest.main()
