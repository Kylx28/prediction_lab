"""Check channel alignment and reconstruction used in the pipeline comparison."""
import unittest

import numpy as np

from benchmark.pipeline_audit import common_actor_features, nearest_midpoints, stats, world_map


class PipelineAuditTests(unittest.TestCase):
    def test_channel_and_history_alignment_keeps_mask_and_drops_extra_classes(self):
        features = np.arange(2 * 14 * 48).reshape(2, 14, 48)
        result = common_actor_features(features)
        self.assertEqual(result.shape, (2, 12, 8))
        np.testing.assert_array_equal(result[:, :11], features[:, :11, 40:])
        np.testing.assert_array_equal(result[:, -1], features[:, 13, 40:])

    def test_reconstructs_world_segments_and_ignores_zero_length_padding(self):
        lanes = np.array([[[1., 0., 2., 0.], [0., 0., 0., 0.]]])
        segments, lengths, ids = world_map(lanes, [[10., 20.]], [[0., 1.]])
        np.testing.assert_allclose(segments, [[[10., 20.], [10., 22.]]], atol=1e-10)
        np.testing.assert_array_equal(lengths, [2.])
        self.assertEqual(ids, [0])

    def test_midpoint_discrepancy_is_directed_and_empty_is_unavailable(self):
        a = np.array([[[0., 0.], [2., 0.]], [[10., 0.], [12., 0.]]])
        b = a[:1]
        self.assertEqual(nearest_midpoints(a, b)["mean"], 5.)
        self.assertEqual(nearest_midpoints(b, a)["mean"], 0.)
        self.assertIsNone(stats([])["mean"])


if __name__ == "__main__":
    unittest.main()
