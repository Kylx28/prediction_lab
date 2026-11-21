"""Adapter regression checks for geometry, history masks, and target coverage."""
from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from benchmark.adapters import adapt_actors, adapt_map, adapt_scenario, resample
from benchmark.av2_reader import load_scenario
from benchmark.scenario import ActorHistory, ActorState, ScenarioInput

ROOT = Path(__file__).resolve().parents[1]


def geometry():
    def points(coords):
        return [{"x": x, "y": y, "z": 0} for x, y in coords]
    def lane(lane_id, lane_type, start, end, successors):
        return {
            "id": lane_id, "lane_type": lane_type,
            "centerline": points([(start, 0), (end, 0)]),
            "left_lane_boundary": points([(start, 1), (end, 1)]),
            "right_lane_boundary": points([(start, -1), (end, -1)]),
            "left_lane_mark_type": "DASH_SOLID_YELLOW",
            "right_lane_mark_type": "DOUBLE_SOLID_WHITE", "successors": successors,
        }
    return {
        "lane_segments": {"1": lane(1, "VEHICLE", 0, 10, [2, 3, 999]),
                          "2": lane(2, "BUS", 10, 20, []),
                          "3": lane(3, "BIKE", 0, 10, [])},
        "pedestrian_crossings": {"4": {"id": 4, "edge1": points([(2, 0), (4, 0)]),
                                        "edge2": points([(4, 2), (2, 2)])}},
        "drivable_areas": {},
    }


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config/experiment.json").read_text())
        cls.source = json.loads((ROOT / "reports/preflight.json").read_text())[
            "source"]["simpl_ros_parameters"]
        sid = json.loads((ROOT / "reports/scenario_selection.json").read_text())[
            "pilot_scenario_ids"][0]
        cls.inputs, _ = load_scenario(cls.config["paths"]["dataset"], sid, cls.config)

    def test_map_connectivity_semantics_and_crosswalk(self):
        lanes, polylines, diagnostics = adapt_map(geometry(), self.config["adapters"])
        self.assertEqual([lane["id"] for lane in lanes["lanes"]], [1, 2])
        self.assertEqual(lanes["lanes"][0]["successors"], [2])
        self.assertEqual(diagnostics["unavailable_successor_links"], 2)
        self.assertTrue(all(len(polyline["points"]) == 20 for polyline in polylines))
        labels = {polyline["label"] for polyline in polylines}
        self.assertTrue({"ROADWAY", "BUS_LANE", "BIKE_LANE", "DASH_SOLID",
                         "DOUBLE_SOLID", "CROSSWALK"} <= labels)
        crossing = next(p for p in polylines if p["label"] == "CROSSWALK")
        self.assertEqual(crossing["points"][0], [2.0, 0.0, 0.0])
        self.assertEqual(crossing["points"][-1], [2.0, 2.0, 0.0])
        self.assertEqual(diagnostics["duplicate_boundaries"], 2)

    def test_resampling_uses_distance_and_handles_duplicate_vertices(self):
        lanes = geometry()
        lanes["lane_segments"]["1"]["centerline"].insert(1, {"x": 0, "y": 0, "z": 0})
        adapted, _, _ = adapt_map(lanes, self.config["adapters"])
        self.assertEqual(len(adapted["lanes"][0]["points"]), 2)
        sampled = resample([(0, 0, 0), (1, 0, 1), (10, 0, 10)], 3)
        self.assertEqual(sampled, [(0, 0, 0), (5, 0, 5), (10, 0, 10)])

    def test_derived_centerline(self):
        data = geometry()
        del data["lane_segments"]["1"]["centerline"]
        lanes, _, diagnostics = adapt_map(data, self.config["adapters"])
        self.assertEqual(diagnostics["derived_centerlines"], 1)
        self.assertEqual(lanes["lanes"][0]["points"][0], [0.0, 0.0])
        self.assertEqual(lanes["lanes"][0]["points"][-1], [10.0, 0.0])

    def test_actor_coordinates_heading_and_mask(self):
        target = next(actor for actor in self.inputs.actors if actor.is_target)
        history = list(target.states)
        history[-3] = None
        target = replace(target, states=tuple(history),
                         availability=tuple(state is not None for state in history))
        inputs = replace(self.inputs, actors=tuple(
            target if actor.is_target else actor for actor in self.inputs.actors))
        adapted = adapt_scenario(inputs, self.config, self.source)
        converted = next(h for h in adapted["simpl"]["agent_histories"]
                         if h["agent_id"] == target.track_id)
        self.assertEqual(len(converted["states"]), 8)
        self.assertFalse(converted["states"][-3]["is_valid"])
        state = target.states[-1]
        self.assertEqual(converted["states"][-1]["vx"], state.vx_mps)
        self.assertEqual(converted["states"][-1]["yaw"], state.heading_rad)
        frames = adapted["centerline"]["frames"]
        self.assertEqual(len(frames), 50)
        current = next(track for track in frames[-1]["tracks"]
                       if track["track_id"] == target.track_id)
        self.assertEqual(current["position"], [state.x, state.y])
        self.assertEqual(current["velocity"], [state.vx_mps, state.vy_mps])
        self.assertGreater(current["stamp_sec"], 0)
        self.assertAlmostEqual(current["speed"], math.hypot(state.vx_mps, state.vy_mps))
        quaternion = current["center"]["orientation_xyzw"]
        self.assertAlmostEqual(sum(value * value for value in quaternion), 1)
        self.assertEqual(current["size"], [0, 0, 0])

    def test_target_outside_capacity_is_reported(self):
        states = tuple(ActorState(i, (i - 49) * 0.1, 0, 0, 0, 0, 0) for i in range(50))
        ego = ActorHistory("AV", 1, "vehicle", "VEHICLE", 1, True, False,
                           True, (True,) * 50, states)
        far = tuple(replace(state, x=1000) for state in states)
        target = ActorHistory("target", 2, "vehicle", "VEHICLE", 3, False, True,
                              True, (True,) * 50, far)
        inputs = ScenarioInput(1, "synthetic", "city", "scenario_map", 0.1, 49,
                               tuple(state.time_s for state in states), "target",
                               "AV", (ego, target), geometry())
        preprocess = dict(self.source["preprocess"], max_num_agent=1)
        simpl, _ = adapt_actors(inputs, self.config, preprocess)
        self.assertEqual(simpl["target_status"], "outside_agent_capacity")
        self.assertEqual([h["agent_id"] for h in simpl["agent_histories"]], ["AV"])
        unsupported = replace(target, model_class=None, object_type="static")
        inputs = replace(inputs, actors=(ego, unsupported))
        simpl, _ = adapt_actors(inputs, self.config, preprocess)
        self.assertEqual(simpl["target_status"], "unsupported_class")


if __name__ == "__main__":
    unittest.main()
