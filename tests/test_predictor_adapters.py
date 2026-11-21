"""Shared named adapter contract and streaming process integration checks."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmark.predictors import create_predictor, request_scenario, scenario_from_dict
from benchmark.runner import execute_predictor, ROOT


class ObservationContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((ROOT / "runs/pilot_predictions/run_manifest.json").read_text())
        cls.sid = manifest["definition"]["scenario_ids"][0]
        cls.payload = json.loads((ROOT / "runs/pilot_predictions/scenarios" / cls.sid / "input.json").read_text())

    def test_canonical_and_envelope_inputs_have_identical_observed_records(self):
        scenario = request_scenario(self.payload)
        enveloped = request_scenario({"schema_version": 1, "scenario": self.payload,
                                      "adapted": {"future": "must be ignored"}})
        self.assertEqual(scenario.to_dict(), enveloped.to_dict())
        self.assertEqual(scenario_from_dict(scenario), scenario)

    def test_future_and_invalid_availability_are_rejected(self):
        payload = copy.deepcopy(self.payload)
        actor = next(a for a in payload["actors"] if a["is_target"])
        actor["states"][-1]["time_s"] = 0.1
        with self.assertRaisesRegex(ValueError, "Future or misaligned"):
            request_scenario(payload)
        actor["states"][-1]["time_s"] = 0
        actor["availability"][-1] = False
        with self.assertRaisesRegex(ValueError, "availability"):
            request_scenario(payload)
        with self.assertRaisesRegex(ValueError, "schema_version"):
            request_scenario({"schema_version": 2, "scenario": self.payload})

    def test_unknown_predictor_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown predictor"):
            create_predictor("typo")


@unittest.skipUnless(importlib.util.find_spec("torch"), "Use .venv-original")
class NamedAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((ROOT / "runs/pilot_predictions/run_manifest.json").read_text())
        cls.sid = manifest["definition"]["scenario_ids"][0]
        cls.payload = json.loads((ROOT / "runs/pilot_predictions/scenarios" / cls.sid / "input.json").read_text())
    def invoke(self, *args, input=None):
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:/opt/onnxruntime-gpu/lib:" + env.get("LD_LIBRARY_PATH", "")
        return subprocess.run([sys.executable, str(ROOT / "scripts/predict_scenario.py"), *args],
                              input=input, capture_output=True, text=True, env=env, timeout=120)

    def test_original_stream_loads_once_and_matches_frozen_forecast(self):
        process = self.invoke("--predictor", "simpl_original", "--device", "cpu", "--stream",
                              input=(json.dumps(self.payload) + "\n") * 2)
        self.assertEqual(process.returncode, 0, process.stderr)
        results = [json.loads(line) for line in process.stdout.splitlines()]
        self.assertEqual(len(results), 2)
        self.assertEqual([p["diagnostics"]["first_inference"] for p in results], [True, False])
        self.assertEqual(results[0]["diagnostics"]["predictor_name"], "simpl_original")
        self.assertEqual(results[0]["modes"], results[1]["modes"])
        native = ROOT / "runs/original_av2_native_pilot/scenarios" / self.sid / "prediction_simpl.json"
        expected = json.loads(native.read_text())["prediction"]
        np.testing.assert_allclose([m["xy_m"] for m in results[0]["modes"]],
                                   [m["xy_m"] for m in expected["modes"]], atol=1e-3, rtol=0)

    def test_cpp_named_adapters_match_frozen_forecasts(self):
        for name, basename in (("centerline", "centerline"), ("simpl_autoware", "simpl")):
            with self.subTest(name=name):
                adapter = create_predictor(name)
                result = adapter.predict(self.payload)
                baseline = ROOT / "runs/pilot_predictions/scenarios" / self.sid / f"prediction_{basename}.json"
                expected = json.loads(baseline.read_text())["prediction"]
                expected["modes"].sort(key=lambda mode: mode["probability"], reverse=True)
                self.assertEqual(result["status"], expected["status"])
                np.testing.assert_allclose([m["xy_m"] for m in result["modes"]],
                                           [m["xy_m"] for m in expected["modes"]], atol=1e-3, rtol=0)
                self.assertEqual(result["diagnostics"]["predictor_name"], name)
                self.assertFalse(adapter.provenance["persistent_model"])

    def test_original_output_rotation_conversion(self):
        from unittest.mock import patch
        import torch
        adapter = create_predictor("simpl_original", device="cpu")
        angle = 0.6
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        native = adapter.engine.prepare(self.payload)
        rotated = copy.deepcopy(native)
        # Isolate the adapter's frame conversion from upstream feature extraction,
        # whose float32 global-coordinate quantization is not exactly equivariant.
        rotated["ROT"][0] = torch.from_numpy(rotation @ native["ROT"][0].numpy())
        rotated["ORIG"][0] = torch.from_numpy(rotation @ native["ORIG"][0].numpy())
        with patch.object(adapter.engine, "prepare", side_effect=[native, rotated]):
            first = adapter.predict(self.payload)
            second = adapter.predict(self.payload)
        np.testing.assert_array_equal([m["probability"] for m in second["modes"]],
                                      [m["probability"] for m in first["modes"]])
        np.testing.assert_allclose([m["xy_m"] for m in second["modes"]],
                                   np.asarray([m["xy_m"] for m in first["modes"]]) @ rotation.T,
                                   atol=1e-3, rtol=0)  # Float32 world coordinates have sub-mm rounding here.

    def test_invalid_stream_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "output.jsonl"
            path.write_text("existing-output\n")
            invalid = copy.deepcopy(self.payload)
            invalid["schema_version"] = 2
            process = self.invoke("--predictor", "simpl_original", "--device", "cpu", "--stream",
                                  "--output", str(path), "--overwrite",
                                  input=json.dumps(self.payload) + "\n" + json.dumps(invalid) + "\n")
            self.assertNotEqual(process.returncode, 0)
            self.assertEqual(path.read_text(), "existing-output\n")
            self.assertEqual(list(Path(temporary).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
