#!/usr/bin/env python3
"""Audit the local checkpoint and AV2 files and freeze the benchmark inputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess

import onnx
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def tensor_spec(value):
    tensor = value.type.tensor_type
    dimensions = [
        dimension.dim_value if dimension.HasField("dim_value") else dimension.dim_param
        for dimension in tensor.shape.dim
    ]
    return {"name": value.name, "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
            "shape": dimensions}


def inspect_scenario(path, scenario_id):
    table = pq.read_table(path)
    required = {"observed", "timestep", "track_id", "object_type", "object_category",
                "position_x", "position_y", "heading", "velocity_x", "velocity_y",
                "focal_track_id", "num_timestamps"}
    if missing := required - set(table.column_names):
        raise ValueError(f"{scenario_id} missing columns {sorted(missing)}")
    records = table.to_pylist()
    observed = sorted({row["timestep"] for row in records if row["observed"]})
    future = sorted({row["timestep"] for row in records if not row["observed"]})
    if observed != list(range(50)) or future != list(range(50, 110)):
        raise ValueError(f"{scenario_id} does not match the configured observation/future split")
    focal_ids = {row["focal_track_id"] for row in records}
    if len(focal_ids) != 1:
        raise ValueError(f"{scenario_id} has inconsistent focal IDs")
    focal = next(iter(focal_ids))
    focal_rows = [row for row in records if row["track_id"] == focal]
    if {row["timestep"] for row in focal_rows} != set(range(110)):
        raise ValueError(f"{scenario_id} focal track does not cover all 110 steps")
    if any(row["object_category"] != 3 for row in focal_rows):
        raise ValueError(f"{scenario_id} focal track category is inconsistent")
    return {
        "scenario_id": scenario_id, "rows": len(records),
        "track_count": len({row["track_id"] for row in records}),
        "observed_timesteps": observed, "future_timesteps": future,
        "focal_track_id": focal, "focal_type": focal_rows[0]["object_type"],
        "classes": sorted({row["object_type"] for row in records}),
        "schema": str(table.schema), "sha256": sha256(path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    dataset = Path(config["paths"]["dataset"])
    repo = Path(config["paths"]["artemis"])
    checkpoint = Path(config["paths"]["onnx"])
    model = onnx.load(str(checkpoint))
    onnx.checker.check_model(model)
    inputs = [tensor_spec(value) for value in model.graph.input]
    outputs = [tensor_spec(value) for value in model.graph.output]
    expected = {"actor": [50, 12, 8], "lane": [300, 10, 4], "rpe": [350, 350, 5]}
    if {item["name"]: item["shape"] for item in inputs} != expected:
        raise ValueError(f"Unexpected checkpoint inputs: {inputs}")
    if any(item["dtype"] != "FLOAT" for item in inputs + outputs):
        raise ValueError("Expected float32 model tensors")
    output_shapes = {item["name"]: item["shape"] for item in outputs}
    if output_shapes != {"pred_scores": [50, 6], "pred_trajs": [50, 6, 80, 4]}:
        raise ValueError(f"Unexpected checkpoint outputs: {outputs}")

    scenario_ids = sorted(path.name for path in dataset.iterdir()
                          if path.is_dir() and (path / f"scenario_{path.name}.parquet").is_file())
    if not scenario_ids:
        raise ValueError("No AV2 scenarios found")
    missing_maps = [sid for sid in scenario_ids
                    if not (dataset / sid / f"log_map_archive_{sid}.json").is_file()]
    if missing_maps:
        raise ValueError(f"Missing maps for {len(missing_maps)} scenarios")
    ordered = sorted(scenario_ids, key=lambda sid: hashlib.sha256(
        (config["selection"]["seed"] + "/" + sid).encode()).hexdigest())
    pilot_ids = ordered[:config["selection"]["pilot_size"]]
    samples = []
    map_sample = None
    for sid in pilot_ids:
        samples.append(inspect_scenario(dataset / sid / f"scenario_{sid}.parquet", sid))
        if map_sample is None:
            map_path = dataset / sid / f"log_map_archive_{sid}.json"
            map_sample = json.loads(map_path.read_text())
            if not map_sample.get("lane_segments"):
                raise ValueError("Sample map has no lane segments")

    source_paths = []
    for directory, subdirectories, filenames in os.walk(repo / "prediction"):
        subdirectories[:] = [
            name for name in subdirectories
            if not name.startswith(("build", "install", "log", "__pycache__"))
        ]
        for filename in filenames:
            path = Path(directory) / filename
            if path.suffix in {".cpp", ".hpp", ".yaml", ".py", ".xml"}:
                source_paths.append(path)
    sources = {str(path.relative_to(repo)): sha256(path) for path in sorted(source_paths)}
    sources["prediction/CMakeLists.txt"] = sha256(repo / "prediction/CMakeLists.txt")
    source_config = yaml.safe_load(
        (repo / "prediction/simpl_prediction/config/simpl_prediction.yaml").read_text()
    )["/**"]["ros__parameters"]
    model_readme = checkpoint.parent / "README.md"
    selection = {
        "seed": config["selection"]["seed"], "scenario_count": len(ordered),
        "ordered_scenario_ids": ordered,
        "pilot_scenario_ids": pilot_ids,
        "initial_scenario_ids": ordered[:config["selection"]["initial_subset_size"]],
    }
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "config_sha256": sha256(args.config),
        "checkpoint": {
            "path": str(checkpoint), "bytes": checkpoint.stat().st_size,
            "sha256": sha256(checkpoint), "inputs": inputs, "outputs": outputs,
            "opsets": [{"domain": item.domain, "version": item.version} for item in model.opset_import],
            "metadata": {item.key: item.value for item in model.metadata_props},
            "local_documentation": str(model_readme),
            "documentation_sha256": sha256(model_readme),
        },
        "source": {
            "repo": str(repo), "revision": git(repo, "rev-parse", "HEAD"),
            "branch": git(repo, "branch", "--show-current"),
            "status": git(repo, "status", "--short").splitlines(),
            "prediction_file_sha256": sources,
            "simpl_ros_parameters": source_config,
        },
        "dataset": {
            "root": str(dataset), "scenario_count": len(ordered),
            "scenario_ids_sha256": hashlib.sha256("\n".join(scenario_ids).encode()).hexdigest(),
            "deep_inspected_scenarios": len(samples),
            "focal_types_in_sample": dict(Counter(item["focal_type"] for item in samples)),
            "sample_map_sections": sorted(map_sample),
            "sample_lane_count": len(map_sample["lane_segments"]),
            "scenario_samples": samples,
        },
        "environment": {name: importlib.metadata.version(name)
                        for name in ["onnx", "pyarrow", "PyYAML", "numpy"]},
        "status": "step_1_verified_inputs_and_defined_protocol",
        "limitations": config["open_questions"],
    }
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "scenario_selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    manifest["selection_sha256"] = sha256(reports / "scenario_selection.json")
    (reports / "preflight.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "scenarios": len(ordered), "deep_inspected": len(samples),
        "focal_types": manifest["dataset"]["focal_types_in_sample"],
        "inputs": inputs, "outputs": outputs,
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "report": str(reports / "preflight.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
