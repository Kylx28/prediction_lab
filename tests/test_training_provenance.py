"""Fingerprint and naming checks used by the provenance audit."""
import unittest

import numpy as np
import torch

from benchmark.training_provenance import array_hash, canonical_parameter, compare_state, node_module


class TrainingProvenanceTests(unittest.TestCase):
    def test_export_and_checkpoint_names_are_normalized(self):
        self.assertEqual(canonical_parameter("encoder.actor_net.conv.weight"), "actor_net.conv.weight")
        self.assertEqual(canonical_parameter("decoder.reg.6.weight"), "pred_net.reg.6.weight")
        self.assertEqual(node_module("/encoder/actor_net/groups.0/groups.0.0/conv1/Conv"),
                         "actor_net.groups.0.0.conv1")
        self.assertEqual(node_module("/decoder/reg/reg.6/MatMul"), "pred_net.reg.6")

    def test_linear_transpose_identity_and_different_weights(self):
        weight = np.arange(6, dtype=np.float32).reshape(3, 2)
        item = {"name": "unnamed", "shape": [2, 3], "nonconstant": True,
                "sha256": array_hash(weight.T), "transpose_sha256": array_hash(weight),
                "candidates": [{"name": "layer.weight", "transpose": True}]}
        result = compare_state({"initializers": [item]}, {"layer.weight": torch.from_numpy(weight)})
        self.assertEqual(result["compatible_named_nonconstant_tensors"], 1)
        self.assertEqual(result["exact_named_nonconstant_matches"], 1)
        self.assertEqual(len(result["exact_matches_any_name_or_linear_transpose"]), 1)
        changed = compare_state({"initializers": [item]}, {"layer.weight": torch.from_numpy(weight + 1)})
        self.assertEqual(changed["compatible_named_nonconstant_tensors"], 1)
        self.assertEqual(changed["exact_named_nonconstant_matches"], 0)

    def test_shape_changes_are_distinct_from_weight_changes(self):
        weight = np.arange(6, dtype=np.float32).reshape(3, 2)
        item = {"name": "weight", "shape": [3, 2], "nonconstant": True,
                "sha256": array_hash(weight), "transpose_sha256": array_hash(weight.T),
                "candidates": [{"name": "layer.weight", "transpose": False}]}
        result = compare_state({"initializers": [item]}, {"layer.weight": torch.zeros(4, 2)})
        self.assertEqual(result["compatible_named_nonconstant_tensors"], 0)
        self.assertEqual(result["shape_incompatibilities"][0]["checkpoint_shape"], [4, 2])


if __name__ == "__main__":
    unittest.main()
