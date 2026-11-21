#!/usr/bin/env python3
"""Validate prepared adapter artifacts and summarize target/map coverage."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.runner import file_hash
from benchmark.adapters import history_sample_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    definition = manifest["definition"]
    totals = Counter()
    statuses = Counter()
    for scenario_id in definition["scenario_ids"]:
        directory = args.run_dir / "scenarios" / scenario_id
        completion = json.loads((directory / "completion.json").read_text())
        if completion["run_signature"] != manifest["signature"]:
            raise ValueError("Scenario/run signature mismatch")
        for name, expected in completion["files"].items():
            if file_hash(directory / name) != expected:
                raise ValueError(f"Artifact changed: {directory / name}")
        raw = json.loads((directory / "input.json").read_text())
        adapted = json.loads((directory / "adapted_input.json").read_text())
        if adapted["scenario_id"] != scenario_id or adapted["target_track_id"] != raw["target_track_id"]:
            raise ValueError("Adapter identity mismatch")
        lanes = adapted["centerline"]["lane_map"]["lanes"]
        lane_ids = {lane["id"] for lane in lanes}
        for lane in lanes:
            if len(lane["points"]) < 2 or not set(lane["successors"]) <= lane_ids:
                raise ValueError("Invalid exported centerline geometry/connectivity")
        source = {actor["track_id"]: actor for actor in raw["actors"]}
        config = definition["config"]
        indices = history_sample_indices(
            config["simpl"]["num_past"], raw["cutoff_timestep"],
            raw["dt_s"], config["simpl"]["history_dt_s"])
        if "history_sampling" in adapted["simpl"]:
            if adapted["simpl"]["history_sampling"]["timesteps"] != indices:
                raise ValueError("Recorded sampling indices differ from the configured spacing")
        for history in adapted["simpl"]["agent_histories"]:
            actor = source[history["agent_id"]]
            if len(history["states"]) != len(indices):
                raise ValueError("Wrong number of sampled history states")
            expected = [actor["states"][index] for index in indices]
            for converted, original in zip(history["states"], expected):
                if converted["is_valid"] != (original is not None):
                    raise ValueError("History mask mismatch")
                if original is not None:
                    values = [original["x"], original["y"], original["heading_rad"],
                              original["vx_mps"], original["vy_mps"]]
                    converted_values = [converted[key] for key in ("x", "y", "yaw", "vx", "vy")]
                    if values != converted_values or original["time_s"] > 0:
                        raise ValueError("Actor coordinate/heading/velocity mismatch")
        for frame in adapted["centerline"]["frames"]:
            if frame["time_s"] > 0:
                raise ValueError("Future state appeared in warmup")
        for polyline in adapted["simpl"]["polylines"]:
            if any(not math.isfinite(value) for point in polyline["points"] for value in point):
                raise ValueError("Nonfinite map sample")
        totals.update(adapted["map_diagnostics"])
        statuses[adapted["simpl"]["target_status"]] += 1
        totals["selected_actors"] += adapted["simpl"]["diagnostics"]["selected_agents"]
    report = {
        "run_dir": str(args.run_dir.resolve()), "run_signature": manifest["signature"],
        "scenarios_validated": len(definition["scenario_ids"]),
        "simpl_target_status": dict(statuses), "totals": dict(totals),
    }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
