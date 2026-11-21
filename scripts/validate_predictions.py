#!/usr/bin/env python3
"""Check pilot prediction geometry, temporal grids, diagnostics, and equivariance."""
import argparse
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.av2_reader import load_scenario
from benchmark.runner import execute_predictor, file_hash, validate_prediction, write_json


def transform_adapted(original, angle, translation):
    data = copy.deepcopy(original)
    c, s = math.cos(angle), math.sin(angle)

    def point(x, y):
        return c * x - s * y + translation[0], s * x + c * y + translation[1]

    def velocity(x, y):
        return c * x - s * y, s * x + c * y

    def actor(state):
        if not state["is_valid"]:
            return
        state["x"], state["y"] = point(state["x"], state["y"])
        state["vx"], state["vy"] = velocity(state["vx"], state["vy"])
        state["yaw"] += angle

    simpl = data["simpl"]
    actor(simpl["current_ego"])
    for history in simpl["agent_histories"]:
        for state in history["states"]:
            actor(state)
    for polyline in simpl["polylines"]:
        for p in polyline["points"]:
            p[0], p[1] = point(p[0], p[1])
    for lane in data["centerline"]["lane_map"]["lanes"]:
        for p in lane["points"]:
            p[0], p[1] = point(*p)
    for frame in data["centerline"]["frames"]:
        for track in frame["tracks"]:
            track["position"] = list(point(*track["position"]))
            track["velocity"] = list(velocity(*track["velocity"]))
            track["yaw"] += angle
            track["center"]["position"][:2] = track["position"]
            track["center"]["orientation_xyzw"] = [
                0, 0, math.sin(track["yaw"] / 2), math.cos(track["yaw"] / 2)]
            track["velocity_3d"][:2] = track["velocity"]
    return data


def equivariance_check(directory, config, predictors):
    original = json.loads((directory / "adapted_input.json").read_text())
    inputs, _ = load_scenario(config["paths"]["dataset"], original["scenario_id"], config)
    angle, translation = 0.63, (37.0, -21.0)
    transformed = transform_adapted(original, angle, translation)
    results = {}
    for name, executable in predictors.items():
        saved = json.loads((directory / f"prediction_{name}.json").read_text())["prediction"]
        repeated = execute_predictor(Path(executable), inputs, config, 120, original)["prediction"]
        rotated = execute_predictor(Path(executable), inputs, config, 120, transformed)["prediction"]
        if saved["status"] != "ok":
            continue
        if len(saved["modes"]) != len(rotated["modes"]):
            raise ValueError("Mode count changed under rigid transformation")
        max_error = repeat_error = score_error = 0.0
        for a, b, repeated_mode in zip(saved["modes"], rotated["modes"], repeated["modes"]):
            score_error = max(score_error, abs(a["probability"] - b["probability"]))
            for p, q, r in zip(a["xy_m"], b["xy_m"], repeated_mode["xy_m"]):
                expected = (math.cos(angle) * p[0] - math.sin(angle) * p[1] + translation[0],
                            math.sin(angle) * p[0] + math.cos(angle) * p[1] + translation[1])
                max_error = max(max_error, math.dist(expected, q))
                repeat_error = max(repeat_error, math.dist(p, r))
        if max_error > 0.03 or repeat_error > 0.01 or score_error > 0.001:
            raise ValueError(f"{name} coordinate/repeatability check failed: "
                             f"{max_error}, {repeat_error}, {score_error}")
        results[name] = {
            "max_rigid_transform_error_m": max_error,
            "max_repeat_error_m": repeat_error,
            "max_transformed_probability_error": score_error,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-equivariance", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    config = manifest["definition"]["config"]
    summary = defaultdict(lambda: {"status": Counter(), "method": Counter(),
                                   "mode_counts": Counter(), "timing_ms": defaultdict(list)})
    for scenario_id in manifest["definition"]["scenario_ids"]:
        directory = args.run_dir / "scenarios" / scenario_id
        completion = json.loads((directory / "completion.json").read_text())
        for name, expected in completion["files"].items():
            if file_hash(directory / name) != expected:
                raise ValueError("Modified artifact")
        inputs, _ = load_scenario(config["paths"]["dataset"], scenario_id, config)
        current = next(actor for actor in inputs.actors if actor.is_target).states[-1]
        for model in manifest["definition"]["predictors"]:
            artifact = json.loads((directory / f"prediction_{model}.json").read_text())
            prediction = artifact["prediction"]
            validate_prediction(prediction, inputs, config)
            group = summary[model]
            group["status"][prediction["status"]] += 1
            if prediction["status"] != "ok":
                continue
            expected_modes = config["simpl"]["num_modes"] if model == "simpl" else 1
            if len(prediction["modes"]) != expected_modes:
                raise ValueError("Unexpected number of modes")
            group["mode_counts"][len(prediction["modes"])] += 1
            diagnostics = prediction["diagnostics"]
            if math.dist(diagnostics["start_xy_m"], (current.x, current.y)) > 0.002:
                raise ValueError("Prediction origin differs from observed target")
            if model == "centerline":
                group["method"][diagnostics["method"] + ":" + diagnostics["fallback_reason"]] += 1
            for name, value in diagnostics.items():
                if name.endswith("_ms"):
                    if not math.isfinite(value) or value < 0:
                        raise ValueError("Invalid timing")
                    group["timing_ms"][name].append(value)
    report = {
        "scenarios": len(manifest["definition"]["scenario_ids"]),
        "run_signature": manifest["signature"], "models": {},
    }
    for model, group in summary.items():
        report["models"][model] = {
            "status": dict(group["status"]), "methods": dict(group["method"]),
            "mode_counts": dict(group["mode_counts"]),
            "mean_timing_ms": {name: statistics.fmean(values)
                               for name, values in group["timing_ms"].items()},
        }
    if args.check_equivariance:
        sid = manifest["definition"]["scenario_ids"][0]
        report["rigid_transform_and_repeatability"] = equivariance_check(
            args.run_dir / "scenarios" / sid, config,
            {name: value["executable"] for name, value in manifest["definition"]["predictors"].items()})
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
