"""Validate padding without removing real tokens and the attention-mask control."""
import json
import unittest

import numpy as np
import torch

from benchmark.runner import ROOT
from benchmark.token_padding import TokenPadding, apply_token_padding


class TokenPaddingTests(unittest.TestCase):
    def batch(self):
        return {"BATCH_SIZE": 1, "ACTORS": torch.arange(2 * 14 * 48).reshape(2, 14, 48).float(),
                "LANES": torch.arange(3 * 10 * 16).reshape(3, 10, 16).float(),
                "ACTOR_IDCS": [torch.arange(2)], "LANE_IDCS": [torch.arange(3)],
                "RPE": [{"scene": torch.arange(5 * 5 * 5).reshape(5, 5, 5).float(), "scene_mask": None}]}

    def test_zero_features_remapping_mask_axes_and_no_input_mutation(self):
        original = self.batch()
        padded, meta = apply_token_padding(original, TokenPadding("masked", 4, 6))
        self.assertEqual(meta["dummy_actors"], 2)
        self.assertEqual(meta["dummy_map_tokens"], 3)
        torch.testing.assert_close(padded["ACTORS"][:2], original["ACTORS"])
        torch.testing.assert_close(padded["LANES"][:3], original["LANES"])
        self.assertEqual(torch.count_nonzero(padded["ACTORS"][2:]).item(), 0)
        self.assertEqual(torch.count_nonzero(padded["LANES"][3:]).item(), 0)
        real = torch.tensor([0, 1, 4, 5, 6])
        torch.testing.assert_close(padded["RPE"][0]["scene"][:, real[:, None], real[None, :]], original["RPE"][0]["scene"])
        dummy = torch.tensor([2, 3, 7, 8, 9])
        self.assertTrue(padded["RPE"][0]["scene_mask"][:, dummy].all())
        self.assertFalse(padded["RPE"][0]["scene_mask"][:, real].any())
        self.assertEqual(torch.count_nonzero(padded["RPE"][0]["scene"][:, dummy]).item(), 0)
        self.assertEqual(original["ACTORS"].shape[0], 2)
        unmasked, _ = apply_token_padding(original, TokenPadding("unmasked", 4, 6))
        self.assertIsNone(unmasked["RPE"][0]["scene_mask"])
        torch.testing.assert_close(unmasked["ACTORS"], padded["ACTORS"])
        torch.testing.assert_close(unmasked["LANES"], padded["LANES"])
        torch.testing.assert_close(unmasked["RPE"][0]["scene"], padded["RPE"][0]["scene"])

    def test_none_is_passthrough_and_real_tokens_are_never_trimmed(self):
        original = self.batch()
        self.assertIs(apply_token_padding(original, TokenPadding())[0], original)
        padded, meta = apply_token_padding(original, TokenPadding("unmasked", 1, 1))
        torch.testing.assert_close(padded["ACTORS"], original["ACTORS"])
        self.assertTrue(meta["actor_capacity_exceeded"])
        self.assertTrue(meta["map_capacity_exceeded"])
        for kwargs in ({"mode": "bad"}, {"actor_capacity": 0}, {"map_capacity": True}):
            with self.assertRaises(ValueError):
                TokenPadding(**kwargs)


class PaddingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.original_simpl import OriginalSimplPredictor
        cls.engine = OriginalSimplPredictor(device="cpu", map_features="geometry-only", map_construction="autoware")
        cls.audit = json.loads((ROOT / "reports/autoware_adapter_experiment_1_v3/report.json").read_text())

    def forward(self, batch):
        with torch.inference_mode():
            out = self.engine.model.post_process(self.engine.model(self.engine.model.pre_process(batch)))
        return out["traj_pred"].numpy(), out["prob_pred"].numpy()

    def test_masked_padding_preserves_focal_forecasts_and_unmasked_is_finite(self):
        changes = []
        for sid in self.audit["real_scenarios"]:
            payload = json.loads((ROOT / "reports/autoware_adapter_experiment_1_v3" / sid / "input.json").read_text())
            batch = self.engine.prepare(payload)
            native_xy, native_prob = self.forward(batch)
            padded, _ = apply_token_padding(batch, TokenPadding("masked"))
            masked_xy, masked_prob = self.forward(padded)
            np.testing.assert_allclose(masked_xy, native_xy, atol=2e-4, rtol=1e-5)
            np.testing.assert_allclose(masked_prob, native_prob, atol=1e-5, rtol=1e-5)
            unmasked, _ = apply_token_padding(batch, TokenPadding("unmasked"))
            xy, prob = self.forward(unmasked)
            self.assertTrue(np.isfinite(xy).all() and np.isfinite(prob).all())
            changes.append(np.max(np.abs(xy - native_xy)))
        self.assertGreater(max(changes), .01)


if __name__ == "__main__":
    unittest.main()
