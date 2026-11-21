"""Controlled masking: fixed shape/context, no hidden-history or boundary leakage."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark.history_ablation import HistoryWindow, apply_history_window
from benchmark.runner import ROOT


def sample():
    positions = np.stack([np.arange(50), np.arange(50) * 2], axis=1).astype(np.float32)
    return {
        "TRAJS": {"TRAJS_POS_OBS": np.stack([positions, positions * 2]),
                  "TRAJS_ANG_OBS": np.ones((2, 50, 2), np.float32),
                  "TRAJS_VEL_OBS": np.ones((2, 50, 2), np.float32),
                  "TRAJS_TYPE": np.ones((2, 50, 7), np.int16),
                  "PAD_OBS": np.ones((2, 50), np.int16), "TRAJS_TID": ["focal", "neighbor"],
                  "TRAJS_CTRS": np.zeros((2, 2)), "TRAJS_VECS": np.ones((2, 2))},
        "LANE_GRAPH": {"sentinel": np.array([1, 2])}, "RPE": {"sentinel": np.array([3, 4])},
    }


class MaskingTests(unittest.TestCase):
    def test_native_is_exact_passthrough(self):
        native = sample()
        actual, metadata = apply_history_window(native, HistoryWindow(48))
        self.assertIs(actual, native)
        self.assertEqual(metadata["policy"], "native_50_observations")
        self.assertEqual(metadata["boundary_displacement"], "upstream_native")

    def test_hidden_features_and_first_boundary_displacement_are_zero(self):
        original = sample()
        actual, metadata = apply_history_window(original, 8)
        trajs = actual["TRAJS"]
        displacements = np.diff(trajs["TRAJS_POS_OBS"], axis=1, prepend=trajs["TRAJS_POS_OBS"][:, :1])
        np.testing.assert_array_equal(displacements[:, :43], 0)
        for key in ("TRAJS_ANG_OBS", "TRAJS_VEL_OBS", "TRAJS_TYPE", "PAD_OBS"):
            np.testing.assert_array_equal(trajs[key][:, :42], 0)
            np.testing.assert_array_equal(trajs[key][:, 42:], original["TRAJS"][key][:, 42:])
        self.assertEqual(trajs["TRAJS_POS_OBS"].shape, (2, 50, 2))
        self.assertEqual(metadata["valid_observations_per_actor"], [8, 8])
        self.assertIs(actual["LANE_GRAPH"], original["LANE_GRAPH"])
        self.assertIs(actual["RPE"], original["RPE"])
        np.testing.assert_array_equal(original["TRAJS"]["PAD_OBS"], 1)

    def test_poisoned_hidden_history_cannot_change_temporal_features(self):
        original = sample()
        poisoned = copy.deepcopy(original)
        for key in ("TRAJS_POS_OBS", "TRAJS_ANG_OBS", "TRAJS_VEL_OBS", "TRAJS_TYPE"):
            poisoned["TRAJS"][key][:, :42] = 12345
        a, _ = apply_history_window(original, 8)
        b, _ = apply_history_window(poisoned, 8)
        for key in original["TRAJS"]:
            np.testing.assert_array_equal(a["TRAJS"][key], b["TRAJS"][key])

    def test_missing_retained_prefix_does_not_reuse_hidden_observations(self):
        original = sample()
        original["TRAJS"]["PAD_OBS"][:, 42:45] = 0
        original["TRAJS"]["TRAJS_POS_OBS"][:, 42:45] = 9999
        original["TRAJS"]["TRAJS_ANG_OBS"][:, 42:45] = -9999
        actual, metadata = apply_history_window(original, 8)
        for key in ("TRAJS_POS_OBS", "TRAJS_ANG_OBS"):
            expected = original["TRAJS"][key][:, 45:46].repeat(4, axis=1)
            np.testing.assert_array_equal(actual["TRAJS"][key][:, 42:46], expected)
        np.testing.assert_array_equal(actual["TRAJS"]["PAD_OBS"][:, 42:45], 0)
        np.testing.assert_array_equal(actual["TRAJS"]["TRAJS_VEL_OBS"][:, 42:45], 0)
        self.assertEqual(metadata["valid_observations_per_actor"], [5, 5])

    def test_invalid_windows_rejected(self):
        for steps in (0, 49, -1, True, 8.0, "8"):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                HistoryWindow(steps)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Use .venv-original")
class RealHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = ROOT / "runs/pilot_predictions"
        cls.sid = json.loads((cls.base / "run_manifest.json").read_text())["definition"]["scenario_ids"][0]
        cls.payload = json.loads((cls.base / "scenarios" / cls.sid / "input.json").read_text())

    def test_real_shapes_context_and_latest_features_are_fixed(self):
        from benchmark.original_simpl import OriginalSimplPredictor
        full = OriginalSimplPredictor(device="cpu")
        native = full.prepare(self.payload)
        for steps in (8, 16, 32):
            with self.subTest(steps=steps):
                predictor = OriginalSimplPredictor(device="cpu", history_steps=steps)
                batch = predictor.prepare(self.payload)
                self.assertEqual(batch["ACTORS"].shape, native["ACTORS"].shape)
                np.testing.assert_array_equal(batch["ACTORS"][:, :, :-steps].numpy(), 0)
                np.testing.assert_array_equal(batch["ACTORS"][:, :2, -steps].numpy(), 0)
                np.testing.assert_array_equal(batch["ACTORS"][:, :, -1].numpy(), native["ACTORS"][:, :, -1].numpy())
                np.testing.assert_array_equal(batch["LANES"].numpy(), native["LANES"].numpy())
                np.testing.assert_array_equal(batch["RPE"][0]["scene"].numpy(), native["RPE"][0]["scene"].numpy())
                self.assertEqual(batch["TRAJS"][0]["TRAJS_TID"], native["TRAJS"][0]["TRAJS_TID"])
                self.assertEqual(batch["HISTORY_ABLATION"]["history_steps"], steps)

    def test_poisoned_focal_hidden_observations_do_not_change_predictions(self):
        from benchmark.original_simpl import OriginalSimplPredictor
        predictor = OriginalSimplPredictor(device="cpu", history_steps=8)
        poisoned = copy.deepcopy(self.payload)
        focal = next(actor for actor in poisoned["actors"] if actor["is_target"])
        for state in focal["states"][:42]:
            if state is not None:
                state.update(x=state["x"] + 1000, y=state["y"] - 1000,
                             heading_rad=state["heading_rad"] + 2, vx_mps=100, vy_mps=-100)
        a = predictor.predict(self.payload)
        b = predictor.predict(poisoned)
        self.assertEqual(a["modes"], b["modes"])

    def test_window_change_cannot_resume_same_run_and_labels_stay_fixed(self):
        from benchmark.original_runner import run
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "ablation"
            result = run(self.base, destination, limit=1, device="cpu", history_steps=8)
            self.assertEqual(result["completed"], 1)
            source = self.base / "scenarios" / self.sid
            target = destination / "scenarios" / self.sid
            self.assertEqual((source / "reference.json").read_bytes(), (target / "reference.json").read_bytes())
            self.assertEqual((source / "input.json").read_bytes(), (target / "input.json").read_bytes())
            self.assertEqual(run(self.base, destination, limit=1, device="cpu", history_steps=8)["resumed"], 1)
            with self.assertRaisesRegex(ValueError, "Run definition changed"):
                run(self.base, destination, limit=1, device="cpu", history_steps=16)


if __name__ == "__main__":
    unittest.main()
