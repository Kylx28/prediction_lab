"""History-spacing checks for grid alignment, masks, and forecast anchoring."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import unittest

from benchmark.adapters import adapt_scenario, history_sample_indices
from benchmark.av2_reader import load_scenario

ROOT = Path(__file__).resolve().parents[1]


class HistorySpacingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config/experiment.json").read_text())
        source = json.loads((ROOT / "reports/preflight.json").read_text())
        cls.parameters = source["source"]["simpl_ros_parameters"]
        sid = json.loads((ROOT / "reports/scenario_selection.json").read_text())[
            "pilot_scenario_ids"][0]
        cls.inputs, cls.reference = load_scenario(cls.config["paths"]["dataset"], sid, cls.config)

    def test_indices_and_maximum_supported_span(self):
        for spacing, expected in [
            (0.1, list(range(42, 50))),
            (0.2, [35, 37, 39, 41, 43, 45, 47, 49]),
            (0.5, [14, 19, 24, 29, 34, 39, 44, 49]),
            (0.7, [0, 7, 14, 21, 28, 35, 42, 49]),
        ]:
            with self.subTest(spacing=spacing):
                self.assertEqual(history_sample_indices(8, 49, 0.1, spacing), expected)

    def test_invalid_spacing_rejected(self):
        for spacing in [0, -0.1, 0.05, 0.15, 0.8, float("nan"), float("inf")]:
            with self.subTest(spacing=spacing):
                with self.assertRaises(ValueError):
                    history_sample_indices(8, 49, 0.1, spacing)

    def test_default_matches_previous_last_eight_states(self):
        adapted = adapt_scenario(self.inputs, self.config, self.parameters)
        actors = {actor.track_id: actor for actor in self.inputs.actors}
        for history in adapted["simpl"]["agent_histories"]:
            for actual, state in zip(history["states"], actors[history["agent_id"]].states[-8:]):
                self.assertEqual(actual["is_valid"], state is not None)
                if state:
                    self.assertEqual((actual["x"], actual["vx"]), (state.x, state.vx_mps))

    def test_spacing_preserves_cutoff_centerline_and_reference(self):
        baseline = adapt_scenario(self.inputs, self.config, self.parameters)
        for spacing in [0.2, 0.5, 0.7]:
            config = copy.deepcopy(self.config)
            config["simpl"]["history_dt_s"] = spacing
            adapted = adapt_scenario(self.inputs, config, self.parameters)
            self.assertEqual(adapted["centerline"], baseline["centerline"])
            self.assertEqual(adapted["simpl"]["current_ego"], baseline["simpl"]["current_ego"])
            self.assertEqual(adapted["simpl"]["polylines"], baseline["simpl"]["polylines"])
            self.assertEqual(
                [h["agent_id"] for h in adapted["simpl"]["agent_histories"]],
                [h["agent_id"] for h in baseline["simpl"]["agent_histories"]])
            for new, old in zip(adapted["simpl"]["agent_histories"],
                                baseline["simpl"]["agent_histories"]):
                self.assertEqual(new["states"][-1], old["states"][-1])
                self.assertEqual(len(new["states"]), 8)
            _, reference = load_scenario(config["paths"]["dataset"], self.inputs.scenario_id, config)
            self.assertEqual(reference, self.reference)

    def test_missing_sample_remains_masked(self):
        config = copy.deepcopy(self.config)
        config["simpl"]["history_dt_s"] = 0.5
        target = next(actor for actor in self.inputs.actors if actor.is_target)
        states = list(target.states)
        states[19] = None
        modified = replace(target, states=tuple(states),
                           availability=tuple(state is not None for state in states))
        inputs = replace(self.inputs, actors=tuple(
            modified if actor.is_target else actor for actor in self.inputs.actors))
        adapted = adapt_scenario(inputs, config, self.parameters)
        history = next(history for history in adapted["simpl"]["agent_histories"]
                       if history["agent_id"] == target.track_id)
        self.assertFalse(history["states"][1]["is_valid"])
        self.assertEqual(adapted["simpl"]["history_sampling"]["timesteps"][1], 19)
        self.assertEqual(adapted["simpl"]["history_sampling"]["times_s"][-1], 0)
        self.assertAlmostEqual(adapted["simpl"]["history_sampling"]["span_s"], 3.5)


if __name__ == "__main__":
    unittest.main()
