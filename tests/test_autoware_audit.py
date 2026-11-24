"""Independent numeric fixtures for experiment-1 feature and frame checks."""
import unittest

import numpy as np

from benchmark.autoware_audit import actor_oracle, map_oracle, rpe_oracle, rigid_transform, synthetic_scenario


class AutowareAuditTests(unittest.TestCase):
    def test_actor_units_orientation_and_missing_slot_encoding(self):
        states = [{"x": 10., "y": y, "vx": 0., "vy": 5., "yaw": np.pi / 2, "is_valid": True}
                  for y in (19., 19.5, 20.)]
        data = {"simpl": {"preprocess": {"labels": ["VEHICLE"]}, "agent_histories": [
            {"agent_id": "target", "label": "VEHICLE", "states": states}]}}
        features = actor_oracle(data, ["target"], (2, 8, 3))
        np.testing.assert_allclose(features[0, :2], [[0., .5, .5], [0., 0., 0.]], atol=1e-10)
        np.testing.assert_allclose(features[0, 4:6], [[5., 5., 5.], [0., 0., 0.]], atol=1e-10)
        np.testing.assert_allclose(features[0, 2:4], [[1., 1., 1.], [0., 0., 0.]])
        np.testing.assert_array_equal(features[1], 0.)
        states[1] = dict(states[1], x=0., y=0., vx=0., vy=0., yaw=0., is_valid=False)
        masked = actor_oracle(data, ["target"], (2, 8, 3))
        self.assertEqual(masked[0, -1, 1], 0.)
        self.assertEqual(masked[0, 2, 1], 1.)
        self.assertEqual(masked[0, 6, 1], 1.)
        self.assertEqual(masked[0, 4, 1], 0.)

    def test_map_segment_midpoint_direction_and_padding(self):
        data = {"simpl": {"preprocess": {"max_num_point": 10, "polyline_range_distance": 150.,
                                            "polyline_break_distance": 5.},
                          "current_ego": {"x": 10., "y": 20., "yaw": np.pi / 2},
                          "polylines": [{"points": [[10., 20., 0.], [10., 22., 0.], [10., 24., 0.]]}]}}
        features, centers, vectors = map_oracle(data, (3, 10, 4))
        np.testing.assert_allclose(features[0, :2], [[-1., 0., 2., 0.], [1., 0., 2., 0.]], atol=1e-10)
        np.testing.assert_allclose(centers, [[2., 0.]], atol=1e-10)
        np.testing.assert_allclose(vectors, [[1., 0.]], atol=1e-10)
        np.testing.assert_array_equal(features[1:], 0.)

    def test_rigid_transform_preserves_time_availability_and_velocity_units(self):
        original = synthetic_scenario("missing_history")
        moved = rigid_transform(original, np.pi / 2, np.array([30., -10.]))
        self.assertIsNone(moved.actors[0].states[44])
        self.assertEqual(moved.observed_times_s, original.observed_times_s)
        s = moved.actors[0].states[-1]
        np.testing.assert_allclose([s.x, s.y, s.vx_mps, s.vy_mps], [26., 0., -2., 4.], atol=1e-10)
        np.testing.assert_allclose(moved.actors[0].states[-1].heading_rad, .4 + np.pi / 2)
        self.assertEqual(original.actors[0].states[-1].x, 10.)
        self.assertEqual(original.map_geometry["lane_segments"]["1"]["centerline"][0]["x"], -20.)

    def test_rpe_channel_order_axes_distance_and_padding(self):
        data = {"simpl": {"preprocess": {"max_num_agent": 2},
                          "current_ego": {"x": 0., "y": 0., "yaw": 0.},
                          "agent_histories": [{"agent_id": "target", "states": [
                              {"x": 0., "y": 0., "yaw": 0.}]}]}}
        rpe = rpe_oracle(data, ["target"], [[0., 10.]], [[0., 1.]], 4)
        np.testing.assert_allclose(rpe[0, 2], [0., -1., 1., 0., .2], atol=1e-10)
        np.testing.assert_allclose(rpe[2, 0], [0., 1., 0., -1., .2], atol=1e-10)
        np.testing.assert_array_equal(rpe[1], 0.)
        np.testing.assert_array_equal(rpe[:, 3], 0.)


if __name__ == "__main__":
    unittest.main()
