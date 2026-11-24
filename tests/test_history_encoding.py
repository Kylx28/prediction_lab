"""Autoware-style history features: parity, missing states, controls and isolation."""
import copy
import json
import unittest

import numpy as np
import torch

from benchmark.history_ablation import HistoryWindow
from benchmark.history_encoding import apply_history_encoding
from benchmark.predictors import scenario_from_dict
from benchmark.runner import ROOT


class HistoryEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.original_simpl import OriginalSimplPredictor
        cls.engine = OriginalSimplPredictor(device="cpu", map_features="geometry-only", map_construction="autoware")
        cls.audit = ROOT / "reports/autoware_adapter_experiment_1_v3"
        cls.sids = json.loads((cls.audit / "report.json").read_text())["real_scenarios"]

    def payload(self, sid):
        return json.loads((self.audit / sid / "input.json").read_text())

    def test_last_eight_common_channels_match_frozen_autoware_features(self):
        from benchmark.adapters import adapt_scenario
        config = json.loads((ROOT / "config/experiment.json").read_text())
        params = json.loads((ROOT / "reports/preflight.json").read_text())["source"]["simpl_ros_parameters"]
        for sid in self.sids:
            payload = self.payload(sid)
            native = self.engine.prepare(payload)
            encoded, metadata = apply_history_encoding(native, payload, HistoryWindow(8), "autoware")
            aut_ids = [h["agent_id"] for h in adapt_scenario(
                scenario_from_dict(payload), config, params)["simpl"]["agent_histories"]]
            frozen = np.load(self.audit / sid / "tensors.npz")["actor"]
            for ui, aid in enumerate(native["TRAJS"][0]["TRAJS_TID"]):
                if aid in aut_ids:
                    row = encoded["ACTORS"][ui].numpy()
                    aligned = np.r_[row[:11, -8:], row[-1:, -8:]]
                    np.testing.assert_allclose(aligned, frozen[aut_ids.index(aid)], atol=1e-5, rtol=0)
            np.testing.assert_array_equal(encoded["ACTORS"][..., :-8].numpy(), 0.)
            np.testing.assert_array_equal(encoded["ACTORS"][:, :2, -8].numpy(), 0.)
            self.assertIs(encoded["LANES"], native["LANES"])
            self.assertIs(encoded["RPE"], native["RPE"])
            self.assertEqual(metadata["raw_slots"], [42, 49])

    def test_hidden_observations_do_not_enter_encoded_temporal_features(self):
        payload = self.payload(self.sids[0])
        native = self.engine.prepare(payload)
        poisoned = copy.deepcopy(payload)
        for actor in poisoned["actors"]:
            for s in actor["states"][:42]:
                if s is not None:
                    s.update(x=1e6, y=-1e6, heading_rad=2., vx_mps=99., vy_mps=-99.)
        a, _ = apply_history_encoding(native, payload, HistoryWindow(8), "autoware")
        b, _ = apply_history_encoding(native, poisoned, HistoryWindow(8), "autoware")
        torch.testing.assert_close(a["ACTORS"], b["ACTORS"], rtol=0, atol=0)
        self.assertIs(apply_history_encoding(native, payload, HistoryWindow(48), "native")[0], native)

    def test_windows_hold_context_padding_and_current_features_fixed(self):
        from benchmark.original_simpl import OriginalSimplPredictor
        payload = self.payload(self.sids[0])
        full = OriginalSimplPredictor(device="cpu", map_features="geometry-only", map_construction="autoware",
                                     token_padding="unmasked", history_encoding="autoware")
        baseline = full.prepare(payload)
        for steps in (8, 16, 32):
            full.history_window = HistoryWindow(steps)
            batch = full.prepare(payload)
            np.testing.assert_array_equal(batch["ACTORS"][..., :-steps].numpy(), 0.)
            np.testing.assert_array_equal(batch["ACTORS"][..., -1].numpy(), baseline["ACTORS"][..., -1].numpy())
            torch.testing.assert_close(batch["LANES"], baseline["LANES"], rtol=0, atol=0)
            torch.testing.assert_close(batch["RPE"][0]["scene"], baseline["RPE"][0]["scene"], rtol=0, atol=0)
            self.assertEqual(batch["TOKEN_PADDING"], baseline["TOKEN_PADDING"])
            self.assertEqual(batch["CONTEXT_ABLATION"]["actor_track_ids"], baseline["CONTEXT_ABLATION"]["actor_track_ids"])


if __name__ == "__main__":
    unittest.main()
