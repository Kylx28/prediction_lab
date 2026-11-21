"""Check consistent token selection, focal retention, RPE and real inference."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmark.context_ablation import ContextLimits, apply_context_limits
from benchmark.context_runner import context_cases
from benchmark.runner import ROOT


class ContextTests(unittest.TestCase):
    def sample(self):
        return {"TRAJS": {"TRAJS_CTRS": np.array([[10., 0], [14, 0], [11, 0], [9, 0]]),
                          "TRAJS_TID": ["focal", "far", "near", "tie"],
                          "FEATURE": np.arange(8).reshape(4, 2)},
                "LANE_GRAPH": {"lane_ctrs": np.array([[20., 0], [12, 0], [11, 0]]),
                               "node_ctrs": np.zeros((3, 10, 2)), "num_lanes": 3, "num_nodes": 30},
                "RPE": {"scene": np.arange(5 * 7 * 7).reshape(5, 7, 7),
                        "scene_mask": np.eye(7, dtype=bool)}}

    def test_selection_and_both_rpe_axes(self):
        sample = self.sample()
        original = copy.deepcopy(sample)
        result, meta = apply_context_limits(sample, ContextLimits(max_agents=2, max_map_tokens=1))
        self.assertEqual(meta["actor_track_ids"], ["focal", "near"])
        self.assertEqual(meta["map_indices"], [2])
        indices = [0, 2, 6]
        for key in ("scene", "scene_mask"):
            np.testing.assert_array_equal(result["RPE"][key], sample["RPE"][key][..., indices, :][..., indices])
        self.assertEqual(result["LANE_GRAPH"]["num_nodes"], 10)
        np.testing.assert_array_equal(sample["TRAJS"]["FEATURE"], original["TRAJS"]["FEATURE"])

    def test_radius_focal_retention_and_no_padding(self):
        sample = self.sample()
        result, meta = apply_context_limits(sample, ContextLimits(max_agents=1, max_map_tokens=100,
                                                                 agent_radius_m=0.1, map_radius_m=2))
        self.assertEqual(meta["actor_track_ids"], ["focal"])
        self.assertEqual(meta["selected_map_tokens"], 2)
        np.testing.assert_array_equal(result["LANE_GRAPH"]["lane_ctrs"], sample["LANE_GRAPH"]["lane_ctrs"][[1, 2]])
        with self.assertRaisesRegex(ValueError, "removed all map"):
            apply_context_limits(sample, ContextLimits(map_radius_m=0.1))

    def test_native_passthrough_and_validation(self):
        sample = self.sample()
        self.assertIs(apply_context_limits(sample, ContextLimits())[0], sample)
        for key in ("max_agents", "max_map_tokens"):
            for value in (0, -1, True, 1.5):
                with self.assertRaises(ValueError):
                    ContextLimits(**{key: value})
        for value in (0, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                ContextLimits(map_radius_m=value)
        cases = context_cases(ContextLimits(max_agents=50, max_map_tokens=300))
        self.assertIsNone(cases["agents_only"]["max_map_tokens"])
        self.assertIsNone(cases["map_only"]["max_agents"])
        self.assertTrue(ContextLimits(**cases["baseline"]).native)


class ContextIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.original_simpl import OriginalSimplPredictor
        cls.predictor = OriginalSimplPredictor(device="cpu")
        cls.base = ROOT / "runs/pilot_predictions"
        sid = json.loads((cls.base / "run_manifest.json").read_text())["definition"]["scenario_ids"][0]
        cls.payload = json.loads((cls.base / "scenarios" / sid / "input.json").read_text())

    def test_restricted_batch_matches_native_submatrix_and_runs(self):
        from benchmark.predictors import create_predictor
        original = self.predictor.prepare(self.payload)
        adapter = create_predictor("simpl_original", device="cpu", history_steps=8,
                                   map_features="geometry-only", context_limits={"max_agents": 2, "max_map_tokens": 3})
        batch = adapter.engine.prepare(self.payload)
        meta = batch["CONTEXT_ABLATION"]
        self.assertEqual(meta["selected_agents"], 2)
        self.assertEqual(meta["selected_map_tokens"], 3)
        na = len(original["ACTORS"])
        indices = meta["agent_indices"] + [na + i for i in meta["map_indices"]]
        np.testing.assert_array_equal(batch["RPE"][0]["scene"].numpy(),
                                     original["RPE"][0]["scene"][..., indices, :][..., indices].numpy())
        np.testing.assert_array_equal(batch["LANES"][..., :4].numpy(), original["LANES"][meta["map_indices"], ..., :4].numpy())
        np.testing.assert_array_equal(batch["ACTORS"][..., :-8].numpy(), 0)
        result = adapter.engine.predict(self.payload)
        self.assertEqual(len(result["modes"]), 6)
        self.assertEqual(result["diagnostics"]["context_ablation"]["selected_scene_tokens"], 5)

    def test_cli_and_non_original_rejection(self):
        from benchmark.predictors import create_predictor
        process = subprocess.run([sys.executable, str(ROOT / "scripts/predict_scenario.py"),
                                  "--predictor", "simpl_original", "--device", "cpu",
                                  "--max-agents", "1", "--max-map-tokens", "2"],
                                 input=json.dumps(self.payload), text=True, capture_output=True, timeout=120)
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["diagnostics"]["context_ablation"]["selected_scene_tokens"], 3)
        with self.assertRaisesRegex(ValueError, "simpl_original only"):
            create_predictor("centerline", context_limits={"max_agents": 1})

    def test_runner_resume_protects_context(self):
        from benchmark.original_runner import run
        with tempfile.TemporaryDirectory() as directory:
            path = ROOT / directory / "context"
            kwargs = dict(limit=1, device="cpu", context_limits={"max_agents": 2, "max_map_tokens": 3})
            self.assertEqual(run(self.base, path, **kwargs)["completed"], 1)
            self.assertEqual(run(self.base, path, **kwargs)["resumed"], 1)
            kwargs["context_limits"]["max_agents"] = 3
            with self.assertRaisesRegex(ValueError, "Run definition changed"):
                run(self.base, path, **kwargs)


if __name__ == "__main__":
    unittest.main()
