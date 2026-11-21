"""Map semantic ablations: preserve geometry, context and native full-mode parity."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmark.map_ablation import MapFeatures, apply_map_features
from benchmark.runner import ROOT


class MapModeTests(unittest.TestCase):
    def test_invalid_mode_is_rejected(self):
        for mode in ("geometry_only", "none", "", None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                MapFeatures(mode)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Use .venv-original")
class MapAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.original_simpl import OriginalSimplPredictor
        cls.full = OriginalSimplPredictor(device="cpu")
        cls.geometry = OriginalSimplPredictor(device="cpu", map_features="geometry-only")
        cls.base = ROOT / "runs/pilot_predictions"
        cls.sid = json.loads((cls.base / "run_manifest.json").read_text())["definition"]["scenario_ids"][0]
        cls.payload = json.loads((cls.base / "scenarios" / cls.sid / "input.json").read_text())

    def test_only_semantic_channels_are_zeroed_without_mutating_input(self):
        import torch
        lanes = torch.arange(2 * 10 * 16, dtype=torch.float32).reshape(2, 10, 16)
        batch = {"LANES": lanes, "ACTORS": object(), "RPE": object(), "LANE_GRAPH": object()}
        full, _ = apply_map_features(batch, "full")
        self.assertIs(full, batch)
        geometry, metadata = apply_map_features(batch, "geometry-only")
        np.testing.assert_array_equal(geometry["LANES"][..., :4].numpy(), lanes[..., :4].numpy())
        np.testing.assert_array_equal(geometry["LANES"][..., 4:].numpy(), 0)
        self.assertEqual(geometry["LANES"].shape, lanes.shape)
        self.assertEqual(geometry["LANES"].dtype, lanes.dtype)
        self.assertTrue(torch.any(lanes[..., 4:] != 0))
        for key in ("ACTORS", "RPE", "LANE_GRAPH"):
            self.assertIs(geometry[key], batch[key])
        self.assertEqual(metadata["zeroed_channels"], list(range(4, 16)))

    def test_real_model_receives_geometry_only_with_identical_context(self):
        native = self.full.prepare(self.payload)
        geometry = self.geometry.prepare(self.payload)
        np.testing.assert_array_equal(native["LANES"][..., :4].numpy(), geometry["LANES"][..., :4].numpy())
        np.testing.assert_array_equal(geometry["LANES"][..., 4:].numpy(), 0)
        np.testing.assert_array_equal(native["ACTORS"].numpy(), geometry["ACTORS"].numpy())
        np.testing.assert_array_equal(native["RPE"][0]["scene"].numpy(), geometry["RPE"][0]["scene"].numpy())
        self.assertEqual(native["TRAJS"][0]["TRAJS_TID"], geometry["TRAJS"][0]["TRAJS_TID"])
        model_input = self.geometry.model.pre_process(geometry)
        np.testing.assert_array_equal(model_input[2][..., 4:].numpy(), 0)
        self.assertEqual(geometry["MAP_FEATURE_ABLATION"]["mode"], "geometry-only")

    def test_semantic_map_changes_cannot_leak_into_geometry_only_predictions(self):
        payload = copy.deepcopy(self.payload)
        for lane in payload["map_geometry"]["lane_segments"].values():
            lane["is_intersection"] = not lane["is_intersection"]
            lane["lane_type"] = "BUS" if lane["lane_type"] != "BUS" else "VEHICLE"
            lane["left_lane_mark_type"] = "NONE"
            lane["right_lane_mark_type"] = "NONE"
            lane["left_neighbor_id"] = None
            lane["right_neighbor_id"] = None
        a = self.geometry.prepare(self.payload)
        b = self.geometry.prepare(payload)
        np.testing.assert_array_equal(a["LANES"].numpy(), b["LANES"].numpy())
        np.testing.assert_array_equal(a["RPE"][0]["scene"].numpy(), b["RPE"][0]["scene"].numpy())
        native_a = self.full.prepare(self.payload)
        native_b = self.full.prepare(payload)
        self.assertFalse(np.array_equal(native_a["LANES"].numpy(), native_b["LANES"].numpy()))
        self.assertEqual(self.geometry.predict(self.payload)["modes"], self.geometry.predict(payload)["modes"])

    def test_map_option_combines_with_short_history_and_cli(self):
        from benchmark.predictors import create_predictor
        predictor = create_predictor("simpl_original", device="cpu", history_steps=8, map_features="geometry-only")
        batch = predictor.engine.prepare(self.payload)
        np.testing.assert_array_equal(batch["ACTORS"][:, :, :-8].numpy(), 0)
        np.testing.assert_array_equal(batch["LANES"][..., 4:].numpy(), 0)
        self.assertEqual(predictor.provenance["map_feature_ablation"]["mode"], "geometry-only")
        process = subprocess.run([sys.executable, str(ROOT / "scripts/predict_scenario.py"),
                                  "--predictor", "simpl_original", "--device", "cpu", "--history-steps", "8",
                                  "--map-features", "geometry-only"],
                                 input=json.dumps(self.payload), capture_output=True, text=True, timeout=120)
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["diagnostics"]["map_features"], "geometry-only")
        self.assertEqual(result["diagnostics"]["history_ablation"]["history_steps"], 8)
        self.assertEqual(len(result["modes"]), 6)
        with self.assertRaisesRegex(ValueError, "simpl_original only"):
            create_predictor("centerline", map_features="geometry-only")

    def test_changed_map_mode_cannot_resume_same_run(self):
        from benchmark.original_runner import run
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "geometry"
            result = run(self.base, destination, limit=1, device="cpu", map_features="geometry-only")
            self.assertEqual(result["completed"], 1)
            manifest = json.loads((destination / "run_manifest.json").read_text())
            self.assertEqual(manifest["definition"]["config"]["simpl"]["map_features"], "geometry-only")
            self.assertEqual(run(self.base, destination, limit=1, device="cpu", map_features="geometry-only")["resumed"], 1)
            with self.assertRaisesRegex(ValueError, "Run definition changed"):
                run(self.base, destination, limit=1, device="cpu", map_features="full")


if __name__ == "__main__":
    unittest.main()
