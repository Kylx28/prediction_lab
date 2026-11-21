"""Deterministic scenario preparation and external predictor orchestration."""
import argparse
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import yaml

from .av2_reader import load_scenario, source_paths
from .adapters import adapt_scenario, history_sample_indices

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process is using {directory}") from None
        yield


def validate_prediction(result, inputs, config):
    if result["scenario_id"] != inputs.scenario_id:
        raise ValueError("Prediction scenario ID mismatch")
    if result["target_track_id"] != inputs.target_track_id:
        raise ValueError("Prediction target ID mismatch")
    if result["frame_id"] != inputs.frame_id:
        raise ValueError("Predictions must use scenario_map coordinates")
    if not math.isclose(result["dt_s"], inputs.dt_s, abs_tol=1e-9):
        raise ValueError("Prediction sampling differs from the configured grid")
    if not math.isclose(result["start_offset_s"], inputs.dt_s, abs_tol=1e-9):
        raise ValueError("First predicted point must follow the observed cutoff")
    modes = result["modes"]
    status = result.get("status", "ok")
    if status == "excluded":
        if modes or not isinstance(result.get("reason"), str) or not result["reason"]:
            raise ValueError("Excluded predictions require a reason and no modes")
        return
    if status != "ok":
        raise ValueError(f"Unknown prediction status: {status}")
    if not 1 <= len(modes) <= 16:
        raise ValueError("Expected between 1 and 16 prediction modes")
    for mode in modes:
        probability = mode["probability"]
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid mode probability")
        if len(mode["xy_m"]) != config["protocol"]["forecast_steps"]:
            raise ValueError("Prediction must cover exactly the configured future grid")
        if any(len(point) != 2 or not all(math.isfinite(value) for value in point)
               for point in mode["xy_m"]):
            raise ValueError("Invalid predicted position")


def execute_predictor(executable, inputs, config, timeout, adapted=None):
    # A new process per scenario also resets any state held by C++ adapters.
    payload = {
        "schema_version": 1,
        "scenario": inputs.to_dict(),
        "adapted": adapted,
        "parameters": {"simpl": config["simpl"], "centerline": config["centerline"],
                       "model_path": config["paths"]["onnx"]},
    }
    environment = os.environ.copy()
    directories = config.get("runtime", {}).get("library_directories", [])
    if directories:
        for directory in directories:
            if not Path(directory).is_dir():
                raise ValueError(f"Runtime library directory is missing: {directory}")
        environment["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*directories, environment.get("LD_LIBRARY_PATH", "")])
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="av2-predictor-") as directory:
        try:
            process = subprocess.run(
                [str(executable)], input=json.dumps(payload, allow_nan=False),
                text=True, capture_output=True, cwd=directory, timeout=timeout, check=True, env=environment)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"{executable.name} failed for {inputs.scenario_id}: {error.stderr}"
            ) from error
    result = json.loads(process.stdout)
    validate_prediction(result, inputs, config)
    return {"prediction": result, "wall_latency_ms": (time.perf_counter() - start) * 1000,
            "stderr": process.stderr}


def predictors_from_args(arguments):
    predictors = {}
    for argument in arguments:
        name, separator, path = argument.partition("=")
        if not separator or not name or not name.replace("_", "").isalnum():
            raise ValueError("Use --predictor NAME=/absolute/path/to/executable")
        if name in predictors:
            raise ValueError(f"Duplicate predictor name {name}")
        executable = Path(path).expanduser().resolve()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError(f"Predictor is not executable: {executable}")
        predictors[name] = executable
    return predictors


def validate_preflight(config, preflight):
    if preflight["config"] != config:
        raise ValueError("Configuration changed; rerun scripts/inspect_inputs.py first")
    checkpoint = Path(config["paths"]["onnx"])
    if file_hash(checkpoint) != preflight["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint changed; refresh the preflight audit")
    repo = Path(config["paths"]["artemis"])
    for relative, expected in preflight["source"]["prediction_file_sha256"].items():
        path = repo / relative
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Predictor source changed: {relative}; refresh the preflight audit")


def predictor_provenance(predictors, preflight):
    provenance = {}
    for name, executable in predictors.items():
        if executable.parent != ROOT / "build":
            continue
        path = executable.parent / "predictor_build.json"
        if not path.exists():
            raise ValueError("Run scripts/build_predictors.py before using local wrappers")
        build = json.loads(path.read_text())
        if build["artemis_source_hashes"] != preflight["source"]["prediction_file_sha256"]:
            raise ValueError("Artemis sources changed since the wrappers were built")
        for relative, expected in build["wrapper_sources"].items():
            if file_hash(ROOT / relative) != expected:
                raise ValueError(f"Rebuild changed wrapper source: {relative}")
        if file_hash(executable) != build["binaries"][executable.name]:
            raise ValueError(f"Rebuild modified executable: {executable}")
        if file_hash(Path(build["onnxruntime_library"])) != build["onnxruntime_sha256"]:
            raise ValueError("ONNX Runtime changed since the wrapper build")
        provenance[name] = build
    return provenance



def prepare_run(args, config, predictors, audited_config=None):
    preflight_path = ROOT / "reports/preflight.json"
    selection_path = ROOT / "reports/scenario_selection.json"
    preflight = json.loads(preflight_path.read_text())
    validate_preflight(audited_config if audited_config is not None else config, preflight)
    if file_hash(selection_path) != preflight["selection_sha256"]:
        raise ValueError("Scenario selection changed since the preflight audit")
    selection = json.loads(selection_path.read_text())
    keys = {"pilot": "pilot_scenario_ids", "initial": "initial_scenario_ids",
            "full": "ordered_scenario_ids"}
    scenario_ids = selection[keys[args.subset]]
    if args.limit is not None:
        scenario_ids = scenario_ids[:args.limit]
    if not scenario_ids:
        raise ValueError("No scenarios selected")
    source_hashes = {
        scenario_id: [file_hash(path) for path in source_paths(
            config["paths"]["dataset"], scenario_id)]
        for scenario_id in scenario_ids
    }
    return {
        "schema_version": 1, "config": config, "subset": args.subset,
        "scenario_ids": scenario_ids, "source_hashes": source_hashes,
        "preflight_sha256": file_hash(preflight_path),
        "source_parameters": preflight["source"]["simpl_ros_parameters"],
        "runner_sources": {str(path.relative_to(ROOT)): file_hash(path)
                           for path in sorted((ROOT / "benchmark").glob("*.py"))},
        "predictors": {name: {"executable": str(path), "sha256": file_hash(path)}
                       for name, path in predictors.items()},
        "predictor_timeout_s": args.predictor_timeout_s,
        "build_provenance": predictor_provenance(predictors, preflight),
        "mode": "predict" if predictors else "prepare",
    }


def process_scenario(run_dir, scenario_id, config, predictors, timeout, signature, source_hashes,
                     source_parameters=None):
    destination = run_dir / "scenarios" / scenario_id
    if destination.exists():
        completion = json.loads((destination / "completion.json").read_text())
        if completion["run_signature"] != signature:
            raise ValueError(f"Scenario {scenario_id} belongs to a different run")
        for filename, expected in completion["files"].items():
            if file_hash(destination / filename) != expected:
                raise ValueError(f"Scenario artifact was modified: {scenario_id}/{filename}")
        return "resumed"

    paths = source_paths(config["paths"]["dataset"], scenario_id)
    if [file_hash(path) for path in paths] != source_hashes:
        raise ValueError(f"Source data changed during the run: {scenario_id}")
    inputs, reference = load_scenario(config["paths"]["dataset"], scenario_id, config)
    if source_parameters is None:
        parameter_path = (Path(config["paths"]["artemis"]) /
                          "prediction/simpl_prediction/config/simpl_prediction.yaml")
        source_parameters = yaml.safe_load(parameter_path.read_text())["/**"]["ros__parameters"]
    adapted = adapt_scenario(inputs, config, source_parameters)
    with tempfile.TemporaryDirectory(dir=run_dir / "scenarios", prefix=".staging-") as directory:
        stage = Path(directory)
        write_json(stage / "input.json", inputs.to_dict())
        write_json(stage / "reference.json", reference.to_dict())
        write_json(stage / "adapted_input.json", adapted)
        (stage / "centerline_map.yaml").write_text(
            yaml.safe_dump(adapted["centerline"]["lane_map"], sort_keys=False))
        filenames = ["input.json", "reference.json", "adapted_input.json", "centerline_map.yaml"]
        for name, executable in predictors.items():
            result = execute_predictor(executable, inputs, config, timeout, adapted)
            filename = f"prediction_{name}.json"
            write_json(stage / filename, result)
            filenames.append(filename)
        write_json(stage / "completion.json", {
            "run_signature": signature,
            "status": "predicted" if predictors else "prepared",
            "files": {name: file_hash(stage / name) for name in filenames},
        })
        # Commit all artifacts together. An interrupted scenario is retried on resume.
        os.replace(stage, destination)
    return "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/experiment.json")
    parser.add_argument("--subset", choices=["pilot", "initial", "full"], default="pilot")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--predictor", action="append", default=[],
                        help="NAME=/absolute/path/to/executable; omit to prepare scenarios")
    parser.add_argument("--predictor-timeout-s", type=float, default=120)
    parser.add_argument("--history-dt-s", type=float,
                        help="SIMPL history spacing in seconds, e.g. 0.2, 0.5, or 0.7")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not math.isfinite(args.predictor_timeout_s) or args.predictor_timeout_s <= 0:
        parser.error("--predictor-timeout-s must be finite and positive")
    audited_config = json.loads(args.config.read_text())
    config = copy.deepcopy(audited_config)
    if args.history_dt_s is not None:
        config["simpl"]["history_dt_s"] = args.history_dt_s
        config["simpl"]["history_policy"] = (
            "eight observed grid states at the configured history_dt_s, ending at cutoff; "
            "mask missing observations")
    try:
        history_sample_indices(config["simpl"]["num_past"], config["protocol"]["cutoff_timestep"],
                               config["protocol"]["dt_s"], config["simpl"]["history_dt_s"])
    except ValueError as error:
        parser.error(str(error))
    predictors = predictors_from_args(args.predictor)
    definition = prepare_run(args, config, predictors, audited_config)
    signature = json_hash(definition)
    run_dir = args.run_dir.resolve()
    with run_lock(run_dir):
        manifest = run_dir / "run_manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["signature"] != signature:
                raise ValueError("Run definition changed; use a new --run-dir")
        else:
            # Atomic creation allows the same run to resume after interruption.
            with tempfile.NamedTemporaryFile(mode="w", dir=run_dir, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"signature": signature, "definition": definition,
                           "created_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
            temporary.replace(manifest)
        (run_dir / "scenarios").mkdir(exist_ok=True)
        completed = resumed = 0
        for scenario_id in definition["scenario_ids"]:
            status = process_scenario(
                run_dir, scenario_id, config, predictors, args.predictor_timeout_s,
                signature, definition["source_hashes"][scenario_id],
                definition["source_parameters"])
            completed += status == "completed"
            resumed += status == "resumed"
            print(json.dumps({"scenario_id": scenario_id, "status": status}), flush=True)
        print(json.dumps({"mode": definition["mode"], "completed": completed,
                          "resumed": resumed, "run_dir": str(run_dir)}), flush=True)


if __name__ == "__main__":
    main()
