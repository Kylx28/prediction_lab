"""Score a frozen prediction run against AV2 focal-track future annotations."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import importlib.metadata
import inspect
from itertools import combinations
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
from av2.datasets.motion_forecasting.eval.metrics import (
    compute_ade, compute_fde, compute_is_missed_prediction,
)

from ..av2_reader import load_scenario, source_paths
from .metrics import (
    bootstrap_mean_interval, mean, mode_errors, pair_separation,
    percentile, rank_metrics,
)
from ..runner import ROOT, file_hash, validate_prediction, write_json

MODELS = ("centerline", "simpl")
METRIC_FIELDS = [
    "subset", "scenario_id", "target_track_id", "object_type", "horizon_s",
    "model", "status", "reason", "paired", "mode_count", "ade_m", "fde_m",
    "miss", "min_ade_m", "min_fde_m", "min_miss", "miss_threshold_m",
]
RANK_FIELDS = [
    "subset", "scenario_id", "target_track_id", "object_type", "horizon_s",
    "paired", "rank", "probability", "mode_ade_m", "mode_fde_m",
    "usable_at_rank", "min_ade_m", "min_fde_m", "miss", "previous_miss",
    "recovered", "ade_reduction_m", "fde_reduction_m",
]
SUMMARY_FIELDS = [
    "subset", "object_type", "horizon_s", "model", "eligible", "usable",
    "paired", "coverage", "mean_ade_m", "mean_fde_m", "median_fde_m",
    "p90_fde_m", "miss_rate", "mean_min_ade_m", "mean_min_fde_m",
    "min_miss_rate", "miss_threshold_m", "available_mean_ade_m",
    "available_mean_fde_m", "available_miss_rate",
]
RANK_SUMMARY_FIELDS = [
    "subset", "object_type", "horizon_s", "cohort", "rank", "forecasts",
    "usable_at_rank", "mean_min_ade_m", "mean_min_fde_m", "miss_rate",
    "misses", "previous_misses", "recovered", "fraction_previous_misses_recovered",
    "cumulative_top1_misses_recovered", "mean_ade_reduction_m",
    "mean_fde_reduction_m", "recoveries_below_15_percent", "miss_threshold_m",
]
SIMILARITY_FIELDS = [
    "scenario_id", "target_track_id", "object_type", "horizon_s",
    "moving_vehicle", "paired", "rank_a", "rank_b", "probability_a",
    "probability_b", "endpoint_separation_m", "mean_separation_m", "max_separation_m",
]
SIMILARITY_SUMMARY_FIELDS = [
    "subset", "object_type", "horizon_s", "cohort", "rank_a", "rank_b",
    "comparisons", "threshold_m", "similar_pairs", "fraction_similar",
    "mean_endpoint_separation_m", "mean_separation_m", "mean_max_separation_m",
]
COMPARISON_FIELDS = [
    "subset", "object_type", "horizon_s", "metric", "paired_scenarios",
    "centerline_mean", "simpl_mean", "delta_simpl_minus_centerline",
    "delta_ci95_low", "delta_ci95_high",
]


def csv_writer(stack, directory, name, fields):
    writer = csv.DictWriter(stack.enter_context(
        (directory / name).open("w", newline="", encoding="utf-8")), fieldnames=fields)
    writer.writeheader()
    return writer


def read_scenario(run, scenario_id, definition):
    directory = run / "scenarios" / scenario_id
    completion_path = directory / "completion.json"
    completion = None
    if completion_path.exists():
        completion = json.loads(completion_path.read_text())
        manifest = json.loads((run / "run_manifest.json").read_text())
        if completion["run_signature"] != manifest["signature"]:
            raise ValueError(f"Scenario/run signature mismatch: {scenario_id}")
        for name, expected in completion["files"].items():
            path = directory / name
            if not path.is_file() or file_hash(path) != expected:
                raise ValueError(f"Modified or missing committed artifact: {path}")
        inputs = json.loads((directory / "input.json").read_text())
        reference = json.loads((directory / "reference.json").read_text())
    else:
        # Incomplete/failed scenarios still contribute to coverage denominators.
        config = definition["config"]
        paths = source_paths(config["paths"]["dataset"], scenario_id)
        if [file_hash(path) for path in paths] != definition["source_hashes"][scenario_id]:
            raise ValueError(f"Source data changed for incomplete scenario {scenario_id}")
        observed, future = load_scenario(config["paths"]["dataset"], scenario_id, config)
        inputs, reference = observed.to_dict(), future.to_dict()
    if inputs["scenario_id"] != scenario_id or reference["scenario_id"] != scenario_id:
        raise ValueError("Scenario identity mismatch")
    if (reference["target_track_id"] != inputs["target_track_id"]
            or reference["frame_id"] != inputs["frame_id"]):
        raise ValueError("Reference identity/frame mismatch")
    protocol = definition["config"]["protocol"]
    xy = np.asarray(reference["xy_m"])
    steps, dt = protocol["forecast_steps"], protocol["dt_s"]
    if xy.shape != (steps, 2) or not np.isfinite(xy).all():
        raise ValueError("Invalid future reference")
    if not np.allclose(reference["offsets_s"], np.arange(1, steps + 1) * dt, atol=1e-9):
        raise ValueError("Reference does not follow the configured future grid")
    predictions = {}
    validation_input = SimpleNamespace(
        scenario_id=scenario_id, target_track_id=inputs["target_track_id"],
        frame_id=inputs["frame_id"], dt_s=dt)
    for model in MODELS:
        name = f"prediction_{model}.json"
        if completion is None or name not in completion["files"]:
            predictions[model] = {"status": "missing", "reason": "scenario_or_prediction_incomplete",
                                  "modes": []}
            continue
        artifact = json.loads((directory / name).read_text())
        prediction = artifact["prediction"]
        validate_prediction(prediction, validation_input, definition["config"])
        prediction = dict(prediction)
        if "wall_latency_ms" in artifact and prediction["status"] == "ok":
            prediction["diagnostics"] = dict(prediction.get("diagnostics", {}))
            prediction["diagnostics"]["process_wall_ms"] = artifact["wall_latency_ms"]
        prediction["modes"] = sorted(prediction["modes"], key=lambda m: m["probability"], reverse=True)
        predictions[model] = prediction
    return reference, predictions


def score_run(run, directory, thresholds, bootstrap_samples, seed, pairwise_details):
    manifest = json.loads((run / "run_manifest.json").read_text())
    definition = manifest["definition"]
    if not all(model in definition["predictors"] for model in MODELS):
        raise ValueError("Scoring comparisons requires both centerline and simpl in the run")
    if len(set(definition["scenario_ids"])) != len(definition["scenario_ids"]):
        raise ValueError("Duplicate scenario IDs in run")
    config = definition["config"]
    protocol = config["protocol"]
    threshold = protocol["miss_threshold_m"]
    horizons = sorted(set(protocol["horizons_s"]))
    horizon_steps = {}
    for horizon in horizons:
        steps = round(horizon / protocol["dt_s"])
        if (not 1 <= steps <= protocol["forecast_steps"]
                or not math.isclose(steps * protocol["dt_s"], horizon, abs_tol=1e-9)):
            raise ValueError("Horizon must be a supported future grid endpoint")
        horizon_steps[horizon] = steps
    max_rank = config["simpl"]["num_modes"]
    groups = defaultdict(lambda: {"eligible": 0, "available": [], "paired": []})
    ranks = defaultdict(list)
    pairs = defaultdict(lambda: {"count": 0, "similar": Counter(), "endpoint": 0.0,
                                 "mean": 0.0, "max": 0.0})
    comparisons = defaultdict(lambda: defaultdict(list))
    status_counts = {model: Counter() for model in MODELS}
    methods = {model: Counter() for model in MODELS}
    timings = {model: defaultdict(list) for model in MODELS}
    subset_counts = Counter()
    crosschecks = 0
    with ExitStack() as stack:
        metrics_writer = csv_writer(stack, directory, "forecast_metrics.csv", METRIC_FIELDS)
        rank_writer = csv_writer(stack, directory, "mode_rank_details.csv", RANK_FIELDS)
        pair_writer = (csv_writer(stack, directory, "mode_pair_details.csv", SIMILARITY_FIELDS)
                       if pairwise_details else None)
        for scenario_id in definition["scenario_ids"]:
            reference, predictions = read_scenario(run, scenario_id, definition)
            subsets = ["all_focal_targets"]
            if reference["moving_vehicle"]:
                subsets.append("moving_vehicle_focal_targets")
            subset_counts.update(subsets)
            labels = [reference["object_type"], "all"]
            paired = all(predictions[model]["status"] == "ok" for model in MODELS)
            for model, prediction in predictions.items():
                status = prediction["status"]
                status_counts[model][status + ":" + prediction.get("reason", "")] += 1
                if status == "ok":
                    diagnostics = prediction.get("diagnostics", {})
                    methods[model][diagnostics.get("method", model) + ":" +
                                   diagnostics.get("fallback_reason", "")] += 1
                    for name, value in diagnostics.items():
                        if name.endswith("_ms"):
                            if not math.isfinite(value) or value < 0:
                                raise ValueError("Invalid latency diagnostic")
                            timings[model][name].append(value)

            for horizon, steps in horizon_steps.items():
                scores = {}
                for model, prediction in predictions.items():
                    modes = prediction["modes"]
                    score = None
                    if prediction["status"] == "ok":
                        if model == "simpl" and len(modes) > max_rank:
                            raise ValueError("More SIMPL modes than configured")
                        if model == "centerline" and len(modes) != 1:
                            raise ValueError("Centerline must publish a single mode")
                        ades, fdes = mode_errors(modes, reference["xy_m"], steps)
                        # Cross-check per-mode primitives with the installed official AV2 functions.
                        xy = np.asarray([m["xy_m"][:steps] for m in modes])
                        truth = np.asarray(reference["xy_m"][:steps])
                        np.testing.assert_allclose(ades, compute_ade(xy, truth))
                        np.testing.assert_allclose(fdes, compute_fde(xy, truth))
                        np.testing.assert_array_equal(fdes > threshold,
                                                      compute_is_missed_prediction(xy, truth, threshold))
                        crosschecks += 1
                        score = {
                            "ade_m": float(ades[0]), "fde_m": float(fdes[0]),
                            "miss": int(fdes[0] > threshold), "min_ade_m": float(ades.min()),
                            "min_fde_m": float(fdes.min()), "min_miss": int(fdes.min() > threshold),
                        }
                        scores[model] = score
                    for subset in subsets:
                        row = {
                            "subset": subset, "scenario_id": scenario_id,
                            "target_track_id": reference["target_track_id"],
                            "object_type": reference["object_type"], "horizon_s": horizon,
                            "model": model, "status": prediction["status"],
                            "reason": prediction.get("reason", ""), "paired": int(paired),
                            "mode_count": len(modes), "miss_threshold_m": threshold,
                        }
                        if score is not None:
                            row.update(score)
                        metrics_writer.writerow(row)
                        for label in labels:
                            group = groups[subset, label, horizon, model]
                            group["eligible"] += 1
                            if score is not None:
                                group["available"].append(score)
                                if paired:
                                    group["paired"].append(score)

                    if model == "simpl" and score is not None:
                        ranked = rank_metrics(ades, fdes, threshold, max_rank)
                        for item in ranked:
                            rank = item["rank"]
                            mode = modes[rank - 1] if rank <= len(modes) else None
                            probability = mode["probability"] if mode else None
                            item["recovered_below_15"] = int(
                                item["recovered"] and probability is not None and probability < 0.15)
                            for subset in subsets:
                                detail = {
                                    "subset": subset, "scenario_id": scenario_id,
                                    "target_track_id": reference["target_track_id"],
                                    "object_type": reference["object_type"], "horizon_s": horizon,
                                    "paired": int(paired), "probability": probability,
                                    "mode_ade_m": float(ades[rank - 1]) if mode else None,
                                    "mode_fde_m": float(fdes[rank - 1]) if mode else None,
                                    **{key: value for key, value in item.items()
                                       if key != "recovered_below_15"},
                                }
                                rank_writer.writerow(detail)
                                for label in labels:
                                    ranks[subset, label, horizon, "available", rank].append(item)
                                    if paired:
                                        ranks[subset, label, horizon, "paired", rank].append(item)

                        for (a, first), (b, second) in combinations(enumerate(modes, 1), 2):
                            endpoint, average, maximum = pair_separation(first, second, steps)
                            if pair_writer:
                                pair_writer.writerow({
                                    "scenario_id": scenario_id,
                                    "target_track_id": reference["target_track_id"],
                                    "object_type": reference["object_type"], "horizon_s": horizon,
                                    "moving_vehicle": int(reference["moving_vehicle"]),
                                    "paired": int(paired), "rank_a": a, "rank_b": b,
                                    "probability_a": first["probability"],
                                    "probability_b": second["probability"],
                                    "endpoint_separation_m": endpoint,
                                    "mean_separation_m": average, "max_separation_m": maximum,
                                })
                            for subset in subsets:
                                for label in labels:
                                    for cohort in (["available", "paired"] if paired else ["available"]):
                                        group = pairs[subset, label, horizon, cohort, a, b]
                                        group["count"] += 1
                                        group["endpoint"] += endpoint
                                        group["mean"] += average
                                        group["max"] += maximum
                                        for distance in thresholds:
                                            group["similar"][distance] += maximum <= distance
                if paired:
                    for subset in subsets:
                        for label in labels:
                            group = comparisons[subset, label, horizon]
                            for metric in ("ade_m", "fde_m", "miss"):
                                group[metric].append((scores["centerline"][metric], scores["simpl"][metric]))

        write_summaries(stack, directory, groups, ranks, pairs, comparisons,
                        threshold, thresholds, bootstrap_samples, seed)

    diagnostics = {
        "selected_scenarios": len(definition["scenario_ids"]),
        "subset_scenarios": dict(subset_counts), "official_metric_crosschecks": crosschecks,
        "models": {},
        "latency_interpretation": (
            "Original SIMPL uses a persistent PyTorch model; first_inference marks cold execution. "
            "Centerline timings were copied from the baseline run."
            if definition.get("inference_policy", "").startswith("one persistent") else
            "fresh process/session; timings include cold execution"),
    }
    for model in MODELS:
        diagnostics["models"][model] = {
            "status_counts": dict(status_counts[model]), "methods": dict(methods[model]),
            "latency_ms": {name: {"samples": len(values), "mean": mean(values),
                                  "median": percentile(values, 0.5), "p90": percentile(values, 0.9)}
                           for name, values in timings[model].items()},
        }
    write_json(directory / "diagnostics.json", diagnostics)
    return diagnostics


def write_summaries(stack, directory, groups, ranks, pairs, comparisons,
                    miss_threshold, thresholds, bootstrap_samples, seed):
    writer = csv_writer(stack, directory, "summary.csv", SUMMARY_FIELDS)
    for (subset, label, horizon, model), group in sorted(groups.items()):
        scored, available = group["paired"], group["available"]
        writer.writerow({
            "subset": subset, "object_type": label, "horizon_s": horizon, "model": model,
            "eligible": group["eligible"], "usable": len(available), "paired": len(scored),
            "coverage": len(available) / group["eligible"],
            "mean_ade_m": mean([row["ade_m"] for row in scored]),
            "mean_fde_m": mean([row["fde_m"] for row in scored]),
            "median_fde_m": percentile([row["fde_m"] for row in scored], 0.5),
            "p90_fde_m": percentile([row["fde_m"] for row in scored], 0.9),
            "miss_rate": mean([row["miss"] for row in scored]),
            "mean_min_ade_m": mean([row["min_ade_m"] for row in scored]),
            "mean_min_fde_m": mean([row["min_fde_m"] for row in scored]),
            "min_miss_rate": mean([row["min_miss"] for row in scored]),
            "miss_threshold_m": miss_threshold,
            "available_mean_ade_m": mean([row["ade_m"] for row in available]),
            "available_mean_fde_m": mean([row["fde_m"] for row in available]),
            "available_miss_rate": mean([row["miss"] for row in available]),
        })
    writer = csv_writer(stack, directory, "mode_rank_summary.csv", RANK_SUMMARY_FIELDS)
    for (subset, label, horizon, cohort, rank), rows in sorted(ranks.items()):
        top = ranks[subset, label, horizon, cohort, 1]
        misses = sum(row["miss"] for row in rows)
        previous_misses = sum(row["previous_miss"] or 0 for row in rows)
        recovered = sum(row["recovered"] for row in rows)
        writer.writerow({
            "subset": subset, "object_type": label, "horizon_s": horizon, "cohort": cohort,
            "rank": rank, "forecasts": len(rows),
            "usable_at_rank": sum(row["usable_at_rank"] for row in rows),
            "mean_min_ade_m": mean([row["min_ade_m"] for row in rows]),
            "mean_min_fde_m": mean([row["min_fde_m"] for row in rows]),
            "miss_rate": misses / len(rows), "misses": misses,
            "previous_misses": previous_misses if rank > 1 else None, "recovered": recovered,
            "fraction_previous_misses_recovered": recovered / previous_misses if previous_misses else None,
            "cumulative_top1_misses_recovered": sum(row["miss"] for row in top) - misses,
            "mean_ade_reduction_m": mean([row["ade_reduction_m"] for row in rows]) if rank > 1 else None,
            "mean_fde_reduction_m": mean([row["fde_reduction_m"] for row in rows]) if rank > 1 else None,
            "recoveries_below_15_percent": sum(row["recovered_below_15"] for row in rows),
            "miss_threshold_m": miss_threshold,
        })
    writer = csv_writer(stack, directory, "mode_similarity_summary.csv", SIMILARITY_SUMMARY_FIELDS)
    for (subset, label, horizon, cohort, a, b), group in sorted(pairs.items()):
        count = group["count"]
        for threshold in thresholds:
            writer.writerow({
                "subset": subset, "object_type": label, "horizon_s": horizon, "cohort": cohort,
                "rank_a": a, "rank_b": b, "comparisons": count, "threshold_m": threshold,
                "similar_pairs": group["similar"][threshold],
                "fraction_similar": group["similar"][threshold] / count,
                "mean_endpoint_separation_m": group["endpoint"] / count,
                "mean_separation_m": group["mean"] / count,
                "mean_max_separation_m": group["max"] / count,
            })
    writer = csv_writer(stack, directory, "paired_comparison.csv", COMPARISON_FIELDS)
    rng = np.random.default_rng(seed)
    for (subset, label, horizon), group in sorted(comparisons.items()):
        for metric, values in sorted(group.items()):
            array = np.asarray(values)
            difference = array[:, 1] - array[:, 0]
            low, high = bootstrap_mean_interval(difference, bootstrap_samples, rng)
            writer.writerow({
                "subset": subset, "object_type": label, "horizon_s": horizon,
                "metric": metric, "paired_scenarios": len(values),
                "centerline_mean": mean(array[:, 0]), "simpl_mean": mean(array[:, 1]),
                "delta_simpl_minus_centerline": mean(difference),
                "delta_ci95_low": low, "delta_ci95_high": high,
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--similarity-thresholds-m", nargs="+", type=float, default=[0.5, 1, 2])
    parser.add_argument("--pairwise-details", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be nonnegative")
    if any(not math.isfinite(value) or value < 0 for value in args.similarity_thresholds_m):
        parser.error("Similarity thresholds must be finite and nonnegative")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir, prefix=".scoring-") as temporary:
        stage = Path(temporary)
        diagnostics = score_run(
            args.run_dir, stage, sorted(set(args.similarity_thresholds_m)),
            args.bootstrap_samples, args.seed, args.pairwise_details)
        files = sorted(stage.iterdir())
        scoring_manifest = {
            "run_dir": str(args.run_dir.resolve()),
            "run_manifest_sha256": file_hash(args.run_dir / "run_manifest.json"),
            "similarity_thresholds_m": sorted(set(args.similarity_thresholds_m)),
            "bootstrap_samples": args.bootstrap_samples, "seed": args.seed,
            "sources": {str(path.relative_to(ROOT)): file_hash(path) for path in
                        [ROOT / "benchmark/evaluation/scoring.py", ROOT / "benchmark/evaluation/metrics.py"]},
            "metric_implementation": "independent minima over top-K modes; paired primary summaries",
            "metric_crosscheck": "official av2 compute_ade, compute_fde, compute_is_missed_prediction",
            "versions": {name: importlib.metadata.version(name) for name in ("av2", "numpy")},
            "official_metric_module_sha256": file_hash(Path(inspect.getfile(compute_ade))),
            "files": {path.name: file_hash(path) for path in files},
        }
        # Compute everything before replacing old reports. Manifest is published last.
        for path in files:
            path.replace(args.output_dir / path.name)
        stale_pairs = args.output_dir / "mode_pair_details.csv"
        if not args.pairwise_details and stale_pairs.exists():
            stale_pairs.unlink()
        write_json(stage / "scoring_manifest.json", scoring_manifest)
        (stage / "scoring_manifest.json").replace(args.output_dir / "scoring_manifest.json")
    print(json.dumps({"output_dir": str(args.output_dir.resolve()), **diagnostics}, indent=2))


if __name__ == "__main__":
    main()
