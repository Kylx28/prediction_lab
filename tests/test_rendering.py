"""Visual-selection and renderer regression checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt

from benchmark.evaluation.rendering import choose_cases, gallery, load_case, render_case

ROOT = Path(__file__).resolve().parents[1]


class SelectionTests(unittest.TestCase):
    def test_deterministic_selection_and_absent_categories(self):
        def pedestrian(sid):
            return {
                "scenario_id": sid, "reference": {"object_type": "pedestrian", "moving_vehicle": False},
                "scores": {}, "predictions": {}, "travel_m": 5, "turn_deg": 0,
                "initial_speed_mps": 1, "final_speed_mps": 1, "recovery_rank": None,
            }
        a, b = pedestrian("a"), pedestrian("b")
        first, selection = choose_cases([b, a])
        second, _ = choose_cases([a, b])
        self.assertEqual([case["scenario_id"] for case in first], ["a"])
        self.assertEqual(first, second)
        absent = [item["category"] for item in selection if item["status"] != "selected"]
        self.assertIn("turn", absent)
        self.assertIn("stopping", absent)

    def test_gallery_escapes_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            gallery(directory, [{"scenario_id": "<script>", "categories": ["straight"],
                                 "image": "figure.png"}], [], 6)
            page = (directory / "index.html").read_text()
            self.assertIn("&lt;script&gt;", page)
            self.assertNotIn("<script>", page)


@unittest.skipUnless((ROOT / "runs/pilot_predictions/run_manifest.json").exists(),
                     "Generate pilot predictions first")
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prediction_run = ROOT / "runs/pilot_predictions"
        cls.definition = json.loads((cls.prediction_run / "run_manifest.json").read_text())["definition"]
        cls.sid = cls.definition["scenario_ids"][0]

    def test_render_shows_all_six_modes_and_keeps_legend_outside_plot(self):
        case = load_case(self.prediction_run, self.sid, self.definition, 6)
        self.assertEqual(len(case["predictions"]["simpl"]["modes"]), 6)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "plot.png"
            with patch("benchmark.evaluation.rendering.plt.close"):
                render_case(case, output, 6, ["straight"], 80)
                figure = plt.gcf()
                self.assertEqual(len(figure.axes), 3)
                # Error traces: miss threshold, six SIMPL paths, one centerline path.
                self.assertEqual(len(figure.axes[1].lines), 8)
                # Table rows: header, centerline, six SIMPL modes, four columns.
                self.assertEqual(len(figure.axes[2].tables[0].get_celld()), 32)
                self.assertEqual(len(figure.legends), 1)
                figure.canvas.draw()
                legend = figure.legends[0].get_window_extent(figure.canvas.get_renderer())
                plot = figure.axes[0].get_window_extent()
                self.assertLess(legend.y1, plot.y0)
            plt.close(figure)
            self.assertGreater(output.stat().st_size, 10000)

    def test_render_metrics_use_requested_horizon(self):
        case = load_case(self.prediction_run, self.sid, self.definition, 3)
        self.assertEqual(case["steps"], 30)
        self.assertEqual(len(case["truth"]), 30)
        self.assertEqual(len(case["scores"]["simpl"]["fde"]), 6)


if __name__ == "__main__":
    unittest.main()
