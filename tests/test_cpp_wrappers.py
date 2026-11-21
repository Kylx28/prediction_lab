"""Integration checks for C++ waypoint timing and fallback behavior."""
import copy
import json
from pathlib import Path
import unittest

from benchmark.av2_reader import load_scenario
from benchmark.adapters import adapt_scenario
from benchmark.runner import execute_predictor, validate_prediction

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless((ROOT / "build/centerline_adapter").exists(), "Build wrappers first")
class CppWrapperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config/experiment.json").read_text())
        source = json.loads((ROOT / "reports/preflight.json").read_text())[
            "source"]["simpl_ros_parameters"]
        sid = json.loads((ROOT / "reports/scenario_selection.json").read_text())[
            "pilot_scenario_ids"][0]
        cls.inputs, _ = load_scenario(cls.config["paths"]["dataset"], sid, cls.config)
        cls.adapted = adapt_scenario(cls.inputs, cls.config, source)

    def straight_scenario(self, speed):
        data = copy.deepcopy(self.adapted)
        baseline = data["centerline"]
        target_id = baseline["target_numeric_id"]
        template = next(track for track in baseline["frames"][-1]["tracks"]
                        if track["id"] == target_id)
        baseline["lane_map"] = {"lanes": [
            {"id": 1, "points": [[0, 0], [100, 0]], "successors": []}]}
        for i, frame in enumerate(baseline["frames"]):
            track = copy.deepcopy(template)
            track.update(classification="car", stamp_sec=1 + i * 0.1,
                         prediction_stamp_sec=1 + i * 0.1,
                         position=[i * 0.1 * speed, 0], yaw=0,
                         velocity=[speed, 0], speed=speed, velocity_3d=[speed, 0, 0])
            track["center"] = {"position": [i * 0.1 * speed, 0, 0],
                               "orientation_xyzw": [0, 0, 0, 1]}
            frame["tracks"] = [track]
        return data

    def test_straight_path_starts_after_cutoff_and_reaches_six_seconds(self):
        artifact = execute_predictor(ROOT / "build/centerline_adapter", self.inputs,
                                     self.config, 10, self.straight_scenario(5))
        result = artifact["prediction"]
        points = result["modes"][0]["xy_m"]
        self.assertEqual(len(points), 60)
        self.assertAlmostEqual(points[0][0], 25.0, places=6)
        self.assertAlmostEqual(points[-1][0], 54.5, places=6)
        self.assertTrue(all(abs(point[1]) < 1e-6 for point in points))
        self.assertEqual(result["diagnostics"]["method"], "centerline")

    def test_stationary_path_remains_stationary(self):
        artifact = execute_predictor(ROOT / "build/centerline_adapter", self.inputs,
                                     self.config, 10, self.straight_scenario(0))
        result = artifact["prediction"]
        self.assertTrue(all(point == [0, 0] for point in result["modes"][0]["xy_m"]))
        self.assertEqual(result["diagnostics"]["fallback_reason"], "stationary")

    def test_simpl_target_exclusion_is_recorded_without_inference(self):
        data = copy.deepcopy(self.adapted)
        data["simpl"]["target_status"] = "outside_agent_capacity"
        artifact = execute_predictor(ROOT / "build/simpl_adapter", self.inputs,
                                     self.config, 10, data)
        result = artifact["prediction"]
        self.assertEqual(result["status"], "excluded")
        self.assertEqual(result["reason"], "outside_agent_capacity")
        self.assertEqual(result["modes"], [])
        result["modes"] = [{"probability": 1, "xy_m": [[0, 0]] * 60}]
        with self.assertRaisesRegex(ValueError, "Excluded predictions"):
            validate_prediction(result, self.inputs, self.config)


if __name__ == "__main__":
    unittest.main()
