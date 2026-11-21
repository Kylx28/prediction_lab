"""Regression checks for future-label isolation and resumable scenario commits."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from benchmark.av2_reader import load_scenario, observed_rows_to_input, source_paths
from benchmark.runner import file_hash, process_scenario, validate_prediction

ROOT = Path(__file__).resolve().parents[1]


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "config/experiment.json").read_text())
        cls.scenario_id = json.loads(
            (ROOT / "reports/scenario_selection.json").read_text())["pilot_scenario_ids"][0]
        cls.dataset = cls.config["paths"]["dataset"]
        cls.parquet, cls.map_path = source_paths(cls.dataset, cls.scenario_id)
        cls.table = pq.read_table(cls.parquet)
        cls.rows = cls.table.to_pylist()
        cls.inputs, cls.reference = load_scenario(cls.dataset, cls.scenario_id, cls.config)

    def test_future_labels_cannot_change_input(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if not row["observed"]:
                row["position_x"] += 1000
                row["heading"] += 1
                row["velocity_y"] += 50
        with patch("benchmark.av2_reader.pq.read_table", return_value=pa.Table.from_pylist(rows)):
            inputs, reference = load_scenario(self.dataset, self.scenario_id, self.config)
        self.assertEqual(inputs.to_dict(), self.inputs.to_dict())
        self.assertNotEqual(reference.xy_m, self.reference.xy_m)

    def test_future_rows_are_rejected_by_input_constructor(self):
        with self.assertRaisesRegex(ValueError, "future rows"):
            observed_rows_to_input(self.rows, {}, self.scenario_id, self.config)

    def test_availability_and_identity(self):
        actors = self.inputs.actors
        self.assertEqual(len({actor.numeric_id for actor in actors}), len(actors))
        self.assertEqual(sum(actor.is_ego for actor in actors), 1)
        self.assertEqual(sum(actor.is_target for actor in actors), 1)
        self.assertEqual(len(self.reference.xy_m), 60)
        self.assertEqual(self.reference.offsets_s[0], 0.1)
        self.assertEqual(self.reference.offsets_s[-1], 6.0)
        for actor in actors:
            self.assertEqual(len(actor.states), 50)
            self.assertEqual(actor.availability, tuple(state is not None for state in actor.states))
            self.assertTrue(all(state is None or state.time_s <= 0 for state in actor.states))

    def test_resume_and_modified_artifact_detection(self):
        hashes = [file_hash(self.parquet), file_hash(self.map_path)]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "scenarios").mkdir()
            args = (run, self.scenario_id, self.config, {}, 5, "test-signature", hashes)
            self.assertEqual(process_scenario(*args), "completed")
            with patch("benchmark.runner.load_scenario", side_effect=AssertionError("reloaded")):
                self.assertEqual(process_scenario(*args), "resumed")
            (run / "scenarios" / self.scenario_id / "input.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "artifact was modified"):
                process_scenario(*args)

    def test_failed_predictor_leaves_scenario_retryable(self):
        hashes = [file_hash(self.parquet), file_hash(self.map_path)]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "scenarios").mkdir()
            with patch("benchmark.runner.execute_predictor", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    process_scenario(run, self.scenario_id, self.config,
                                     {"test": Path("/unused")}, 5, "signature", hashes)
            self.assertFalse((run / "scenarios" / self.scenario_id).exists())
            self.assertEqual(list((run / "scenarios").iterdir()), [])
            self.assertEqual(process_scenario(run, self.scenario_id, self.config,
                                             {}, 5, "signature", hashes), "completed")

    def test_predictor_receives_observations_and_starts_fresh(self):
        from benchmark.runner import execute_predictor
        import sys
        adapter_source = """import json, os, sys
payload = json.load(sys.stdin)
assert set(payload) == {"schema_version", "scenario", "parameters", "adapted"}
assert "dataset" not in payload["parameters"]
scenario = payload["scenario"]
assert "reference" not in scenario
assert all(state is None or state["time_s"] <= 0
           for actor in scenario["actors"] for state in actor["states"])
result = {"scenario_id": scenario["scenario_id"],
          "target_track_id": scenario["target_track_id"],
          "frame_id": scenario["frame_id"], "dt_s": 0.1, "start_offset_s": 0.1,
          "modes": [{"probability": 1.0, "xy_m": [[0, 0]] * 60}],
          "process_id": os.getpid()}
print(json.dumps(result))
"""
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory) / "test_adapter"
            adapter.write_text(f"#!{sys.executable}\n" + adapter_source)
            adapter.chmod(0o755)
            first = execute_predictor(adapter, self.inputs, self.config, 5)
            second = execute_predictor(adapter, self.inputs, self.config, 5)
        self.assertNotEqual(first["prediction"]["process_id"], second["prediction"]["process_id"])


    def test_prediction_grid_and_finiteness(self):
        result = {"scenario_id": self.scenario_id, "target_track_id": self.inputs.target_track_id,
                  "frame_id": "scenario_map", "dt_s": 0.1, "start_offset_s": 0.1,
                  "modes": [{"probability": 1.0, "xy_m": [[0, 0] for _ in range(60)]}]}
        validate_prediction(result, self.inputs, self.config)
        result["start_offset_s"] = 0
        with self.assertRaisesRegex(ValueError, "First predicted"):
            validate_prediction(result, self.inputs, self.config)
        result["start_offset_s"] = 0.1
        result["modes"][0]["xy_m"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid predicted"):
            validate_prediction(result, self.inputs, self.config)


if __name__ == "__main__":
    unittest.main()
