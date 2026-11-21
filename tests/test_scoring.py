"""Scoring regressions for minima, coverage, motion subsets, and mode recovery."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark.evaluation.metrics import bootstrap_mean_interval, mode_errors, pair_separation, rank_metrics
from benchmark.runner import file_hash, write_json
from benchmark.evaluation.scoring import score_run

ROOT = Path(__file__).resolve().parents[1]


class MetricTests(unittest.TestCase):
    def test_independent_minima_and_marginal_recovery(self):
        modes = [{"probability": 0.8, "xy_m": [[0, 0], [4, 0]]},
                 {"probability": 0.2, "xy_m": [[10, 0], [1, 0]]}]
        ade, fde = mode_errors(modes, [[0, 0], [0, 0]], 2)
        rows = rank_metrics(ade, fde, 2, 3)
        self.assertEqual(rows[1]["min_ade_m"], 2)
        self.assertEqual(rows[1]["min_fde_m"], 1)
        self.assertEqual(rows[1]["recovered"], 1)
        self.assertEqual(rows[1]["ade_reduction_m"], 0)
        self.assertEqual(rows[1]["fde_reduction_m"], 3)
        self.assertFalse(rows[2]["usable_at_rank"])
        self.assertEqual(rows[2]["recovered"], 0)
        self.assertEqual(rows[2]["min_fde_m"], 1)

    def test_endpoint_threshold_is_strict_and_similarity_uses_whole_path(self):
        rows = rank_metrics(np.array([1.0]), np.array([2.0]), 2, 1)
        self.assertEqual(rows[0]["miss"], 0)
        a = {"xy_m": [[0, 0], [0, 0], [0, 0]]}
        b = {"xy_m": [[0, 0], [3, 0], [0, 0]]}
        endpoint, average, maximum = pair_separation(a, b, 3)
        self.assertEqual((endpoint, average, maximum), (0, 1, 3))

    def test_scenario_bootstrap(self):
        low, high = bootstrap_mean_interval([-2, -2, -2], 100, np.random.default_rng(4))
        self.assertEqual((low, high), (-2, -2))
        self.assertEqual(bootstrap_mean_interval([1], 100, np.random.default_rng(4)), (None, None))


class ScoringTests(unittest.TestCase):
    def make_run(self, root):
        config = json.loads((ROOT / "config/experiment.json").read_text())
        config["protocol"].update(forecast_steps=2, horizons_s=[0.1, 0.2])
        config["simpl"]["num_modes"] = 3
        definition = {
            "config": config, "scenario_ids": ["moving", "stationary", "missing_baseline"],
            "predictors": {"centerline": {}, "simpl": {}},
        }
        write_json(root / "run_manifest.json", {"signature": "synthetic", "definition": definition})
        for sid in definition["scenario_ids"]:
            directory = root / "scenarios" / sid
            directory.mkdir(parents=True)
            observed = {"scenario_id": sid, "target_track_id": "target", "frame_id": "scenario_map"}
            reference = {
                **observed, "object_type": "vehicle", "moving_vehicle": sid != "stationary",
                "xy_m": [[0, 0], [0, 0]], "offsets_s": [0.1, 0.2],
            }
            write_json(directory / "input.json", observed)
            write_json(directory / "reference.json", reference)
            for model in ("centerline", "simpl"):
                if sid == "missing_baseline" and model == "centerline":
                    continue
                prediction = {
                    **observed, "dt_s": 0.1, "start_offset_s": 0.1,
                    "status": "ok", "modes": [{"probability": 1, "xy_m": [[2, 0], [2, 0]]}],
                }
                if model == "simpl":
                    if sid == "stationary":
                        prediction.update(status="excluded", reason="unsupported_class", modes=[])
                    elif sid == "moving":
                        # Deliberately unsorted scores. Rank 2 recovers rank 1's miss.
                        prediction["modes"] = [
                            {"probability": 0.1, "xy_m": [[0, 0], [0, 0]]},
                            {"probability": 0.9, "xy_m": [[5, 0], [5, 0]]}]
                    else:
                        prediction["modes"] = [{"probability": 1, "xy_m": [[3, 0], [3, 0]]}]
                write_json(directory / f"prediction_{model}.json", {"prediction": prediction})
            files = {path.name: file_hash(path) for path in directory.iterdir()}
            write_json(directory / "completion.json", {"run_signature": "synthetic", "files": files})
        return config

    def test_coverage_pairing_rank_and_motion_subsets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, output = root / "run", root / "scores"
            run.mkdir()
            output.mkdir()
            self.make_run(run)
            diagnostics = score_run(run, output, [0.5, 1, 2], 100, 42, True)
            with (output / "summary.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            group = next(row for row in rows if row["subset"] == "all_focal_targets"
                         and row["object_type"] == "all" and row["horizon_s"] == "0.2"
                         and row["model"] == "simpl")
            self.assertEqual((group["eligible"], group["usable"], group["paired"]), ("3", "2", "1"))
            self.assertEqual(float(group["mean_fde_m"]), 5)
            self.assertEqual(float(group["available_mean_fde_m"]), 4)
            self.assertEqual(float(group["mean_min_fde_m"]), 0)
            moving = next(row for row in rows if row["subset"] == "moving_vehicle_focal_targets"
                          and row["object_type"] == "all" and row["horizon_s"] == "0.2"
                          and row["model"] == "simpl")
            self.assertEqual(moving["eligible"], "2")
            with (output / "mode_rank_summary.csv").open() as stream:
                ranks = list(csv.DictReader(stream))
            recovery = next(row for row in ranks if row["subset"] == "all_focal_targets"
                            and row["object_type"] == "all" and row["horizon_s"] == "0.2"
                            and row["cohort"] == "paired" and row["rank"] == "2")
            self.assertEqual(recovery["recovered"], "1")
            self.assertEqual(recovery["recoveries_below_15_percent"], "1")
            self.assertEqual(diagnostics["models"]["centerline"]["status_counts"][
                "missing:scenario_or_prediction_incomplete"], 1)
            self.assertEqual(diagnostics["models"]["simpl"]["status_counts"][
                "excluded:unsupported_class"], 1)

    def test_corrupt_committed_predictions_fail_integrity_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            run, scores = Path(temporary) / "run", Path(temporary) / "scores"
            run.mkdir()
            scores.mkdir()
            self.make_run(run)
            path = run / "scenarios/moving/prediction_simpl.json"
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Modified or missing committed"):
                score_run(run, scores, [2], 0, 42, False)


if __name__ == "__main__":
    unittest.main()
