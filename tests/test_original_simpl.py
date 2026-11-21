"""Native-loader parity, observation isolation, coordinate transforms, and provenance."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AVAILABLE = importlib.util.find_spec("torch") is not None and (ROOT / "config/original_model.json").exists()


@unittest.skipUnless(AVAILABLE, "Run with .venv-original after installing upstream dependencies")
class OriginalSimplTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmark.original_simpl import OriginalSimplPredictor
        cls.predictor = OriginalSimplPredictor(device="cpu")
        cls.base = ROOT / "runs/pilot_predictions"
        cls.definition = json.loads((cls.base / "run_manifest.json").read_text())["definition"]
        cls.sid = cls.definition["scenario_ids"][0]
        cls.payload = json.loads((cls.base / "scenarios" / cls.sid / "input.json").read_text())

    def test_features_and_predictions_match_official_parquet_loader(self):
        import pandas as pd
        import torch
        from av2.datasets.motion_forecasting.scenario_serialization import load_argoverse_scenario_parquet
        from av2.map.map_api import ArgoverseStaticMap
        directory = Path(self.definition["config"]["paths"]["dataset"]) / self.sid
        scenario = load_argoverse_scenario_parquet(directory / f"scenario_{self.sid}.parquet")
        # Reference pipeline receives genuine AV2 records, but observations only.
        scenario.tracks = [t for t in scenario.tracks if any(s.timestep <= 49 for s in t.object_states)]
        for track in scenario.tracks:
            track.object_states = [s for s in track.object_states if s.timestep <= 49]
        scenario.timestamps_ns = scenario.timestamps_ns[:50]
        # Canonical records have a documented lexical track order.
        scenario.tracks.sort(key=lambda t: t.track_id)
        static_map = ArgoverseStaticMap.from_json(directory / f"log_map_archive_{self.sid}.json")
        rows, headers = self.predictor.preproc_class(SimpleNamespace(
            debug=False, viz=False, mode="test", obs_len=50, pred_len=60)).process(self.sid, scenario, static_map)
        with tempfile.TemporaryDirectory() as temporary:
            pd.DataFrame(rows, columns=headers).to_pickle(Path(temporary) / "native.pkl")
            ds = self.predictor.dataset_class(temporary, mode="test", obs_len=50, pred_len=60, aug=False)
            native = ds.collate_fn([ds[0]])
        adapted = self.predictor.prepare(self.payload)
        for key in ("ACTORS", "LANES"):
            np.testing.assert_allclose(adapted[key].numpy(), native[key].numpy(), atol=1e-6, rtol=0)
        np.testing.assert_allclose(adapted["RPE"][0]["scene"].numpy(), native["RPE"][0]["scene"].numpy(), atol=1e-6)
        with torch.inference_mode():
            raw = self.predictor.model.post_process(self.predictor.model(self.predictor.model.pre_process(native)))
        probs = raw["prob_pred"][0].numpy()
        expected = raw["traj_pred"][0].numpy() @ native["ROT"][0].numpy().T + native["ORIG"][0].numpy()
        result = self.predictor.predict(self.payload)
        order = np.argsort(-probs, kind="stable")
        np.testing.assert_allclose([m["xy_m"] for m in result["modes"]], expected[order], atol=1e-5, rtol=0)
        np.testing.assert_allclose([m["probability"] for m in result["modes"]], probs[order], atol=1e-6)
        self.assertEqual(result["diagnostics"]["encoder_steps"], 48)

    def test_future_or_misaligned_states_are_rejected(self):
        from benchmark.original_simpl import observed_scenario
        payload = copy.deepcopy(self.payload)
        target = next(a for a in payload["actors"] if a["is_target"])
        target["states"][-1]["timestep"] = 50
        with self.assertRaisesRegex(ValueError, "Future or misaligned"):
            observed_scenario(payload)
        target["states"][-1]["timestep"] = 49
        target["states"][-1]["time_s"] = 0.1
        with self.assertRaisesRegex(ValueError, "Future or misaligned"):
            observed_scenario(payload)

    def test_future_annotation_changes_do_not_change_features(self):
        # Load the same observed inputs through the reader after poisoning every future row.
        import pyarrow as pa
        import pyarrow.parquet as pq
        from unittest.mock import patch
        from benchmark.av2_reader import load_scenario, source_paths
        config = self.definition["config"]
        rows = pq.read_table(source_paths(config["paths"]["dataset"], self.sid)[0]).to_pylist()
        for row in rows:
            if not row["observed"]:
                row["position_x"] += 1000
                row["heading"] += 1
                row["velocity_y"] -= 100
        with patch("benchmark.av2_reader.pq.read_table", return_value=pa.Table.from_pylist(rows)):
            inputs, _ = load_scenario(config["paths"]["dataset"], self.sid, config)
        original = self.predictor.prepare(self.payload)
        poisoned = self.predictor.prepare(inputs.to_dict())
        np.testing.assert_array_equal(original["ACTORS"].numpy(), poisoned["ACTORS"].numpy())
        np.testing.assert_array_equal(original["LANES"].numpy(), poisoned["LANES"].numpy())

    def test_translation_equivariance(self):
        translated = copy.deepcopy(self.payload)
        shift = np.array([123.0, -57.0])
        for actor in translated["actors"]:
            for state in actor["states"]:
                if state is not None:
                    state["x"] += shift[0]
                    state["y"] += shift[1]
        def move(value):
            if isinstance(value, dict):
                if "x" in value and "y" in value:
                    value["x"] += shift[0]
                    value["y"] += shift[1]
                for child in value.values():
                    move(child)
            elif isinstance(value, list):
                for child in value:
                    move(child)
        move(translated["map_geometry"])
        original = self.predictor.predict(self.payload)
        moved = self.predictor.predict(translated)
        np.testing.assert_allclose([m["xy_m"] for m in moved["modes"]],
                                   np.asarray([m["xy_m"] for m in original["modes"]]) + shift,
                                   atol=1e-3, rtol=0)

    def test_changed_checkpoint_rejected(self):
        from benchmark.original_simpl import OriginalSimplPredictor
        settings = dict(self.predictor.settings, checkpoint_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "checkpoint hash mismatch"):
            OriginalSimplPredictor(settings, device="cpu")


    def test_runner_resumes_and_rejects_modified_artifacts(self):
        from benchmark.original_runner import run
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "run"
            first = run(self.base, destination, limit=1, device="cpu")
            self.assertEqual(first["completed"], 1)
            second = run(self.base, destination, limit=1, device="cpu")
            self.assertEqual(second["resumed"], 1)
            self.assertEqual(second["completed"], 0)
            artifact = destination / "scenarios" / self.sid / "prediction_simpl.json"
            artifact.write_text(artifact.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "Modified or missing committed artifact"):
                run(self.base, destination, limit=1, device="cpu")

if __name__ == "__main__":
    unittest.main()
