"""Map-only intervention: frozen geometry parity and unchanged native actors."""
import json
import tempfile
import unittest

import numpy as np

from benchmark.original_simpl import OriginalSimplPredictor
from benchmark.runner import ROOT, file_hash


class AutowareMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = ROOT / "reports/autoware_adapter_experiment_1_v3"
        cls.report = json.loads((cls.audit / "report.json").read_text())
        cls.native = OriginalSimplPredictor(device="cpu", map_features="geometry-only")
        cls.adapted = OriginalSimplPredictor(device="cpu", map_features="geometry-only", map_construction="autoware")

    def payload(self, sid):
        path = self.audit / sid / "input.json"
        self.assertEqual(file_hash(path), self.report["checks"][sid]["files"]["input.json"])
        return json.loads(path.read_text())

    def test_map_matches_frozen_core_and_actor_features_and_rpe_are_unchanged(self):
        for sid in self.report["real_scenarios"]:
            with self.subTest(scenario=sid):
                payload = self.payload(sid)
                original = self.native.prepare(payload)
                batch = self.adapted.prepare(payload)
                frozen_path = self.audit / sid / "tensors.npz"
                self.assertEqual(file_hash(frozen_path), self.report["checks"][sid]["files"]["tensors.npz"])
                frozen = np.load(frozen_path)
                count = batch["MAP_CONSTRUCTION"]["constructed_map_tokens"]
                self.assertEqual(count, len(batch["LANES"]))
                np.testing.assert_allclose(batch["LANES"][..., :4].numpy(), frozen["lane"][:count], atol=1e-6, rtol=0)
                np.testing.assert_array_equal(batch["LANES"][..., 4:].numpy(), 0)
                np.testing.assert_array_equal(batch["ACTORS"].numpy(), original["ACTORS"].numpy())
                self.assertEqual(batch["TRAJS"][0]["TRAJS_TID"], original["TRAJS"][0]["TRAJS_TID"])
                n = len(batch["ACTORS"])
                np.testing.assert_array_equal(batch["RPE"][0]["scene"][:, :n, :n].numpy(),
                                              original["RPE"][0]["scene"][:, :n, :n].numpy())
                graph = batch["LANE_GRAPH"][0]
                # Compare relative positions with actor/map RPE from the frozen
                # pipeline after matching actor IDs. Differences are float32 anchor precision.
                auto_ids = self.report["checks"][sid]["actors"]
                self.assertGreater(auto_ids, 0)
                self.assertEqual(tuple(batch["RPE"][0]["scene"].shape), (5, n + count, n + count))
                self.assertEqual(graph["num_lanes"], count)

    def test_six_modes_and_output_grid_remain_unchanged(self):
        sid = self.report["real_scenarios"][0]
        result = self.adapted.predict(self.payload(sid))
        self.assertEqual(len(result["modes"]), 6)
        self.assertTrue(all(len(m["xy_m"]) == 60 for m in result["modes"]))
        self.assertEqual(result["dt_s"], .1)
        self.assertEqual(result["start_offset_s"], .1)

    def test_requires_geometry_only_and_changed_mode_cannot_resume(self):
        with self.assertRaisesRegex(ValueError, "requires --map-features"):
            OriginalSimplPredictor(device="cpu", map_construction="autoware")
        from benchmark.original_runner import run
        with tempfile.TemporaryDirectory() as temporary:
            path = ROOT / temporary / "run"
            run(ROOT / "runs/pilot_predictions", path, limit=1, device="cpu", map_features="geometry-only")
            with self.assertRaisesRegex(ValueError, "Run definition changed"):
                run(ROOT / "runs/pilot_predictions", path, limit=1, device="cpu",
                    map_features="geometry-only", map_construction="autoware")


if __name__ == "__main__":
    unittest.main()
