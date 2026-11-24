"""Experiment 1: audit the frozen Autoware SIMPL adapter without changing its inputs."""
import argparse
import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from .adapters import adapt_scenario
from .predictors import scenario_from_dict
from .runner import ROOT, execute_predictor, file_hash, write_json
from .scenario import ActorHistory, ActorState, ScenarioInput


def rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def rigid_transform(scenario, angle, translation):
    """Change world coordinates for all actors, headings, vectors and map points."""
    rot = rotation(angle)
    def state(s):
        if s is None:
            return None
        xy = rot @ [s.x, s.y] + translation
        velocity = rot @ [s.vx_mps, s.vy_mps]
        return replace(s, x=float(xy[0]), y=float(xy[1]), heading_rad=s.heading_rad + angle,
                       vx_mps=float(velocity[0]), vy_mps=float(velocity[1]))
    geometry = copy.deepcopy(scenario.map_geometry)
    def move(value):
        if isinstance(value, dict):
            if "x" in value and "y" in value:
                xy = rot @ [value["x"], value["y"]] + translation
                value["x"], value["y"] = map(float, xy)
            else:
                for item in value.values():
                    move(item)
        elif isinstance(value, list):
            for item in value:
                move(item)
    move(geometry)
    return replace(scenario, actors=tuple(replace(a, states=tuple(state(s) for s in a.states))
                                         for a in scenario.actors), map_geometry=geometry)


def synthetic_scenario(kind):
    """Nonzero headings and lateral velocity expose accidental double rotations."""
    dt = 0.1
    actors = []
    classes = [("vehicle", "VEHICLE"), ("pedestrian", "PEDESTRIAN"),
               ("motorcyclist", "MOTORCYCLIST"), ("cyclist", "CYCLIST"), ("bus", "LARGE_VEHICLE")]
    for j, (object_type, label) in enumerate(classes):
        states = []
        for i in range(50):
            t = (i - 49) * dt
            if kind == "turning":
                yaw = 0.4 + 0.25 * t
                x = 10 + 20 * (math.sin(yaw) - math.sin(0.4))
                y = 4 + 20 * (math.cos(0.4) - math.cos(yaw))
                vx, vy = 5 * math.cos(yaw), 5 * math.sin(yaw)
            else:
                vx, vy = (0., 0.) if kind == "stationary" else (4., 2.)
                yaw, x, y = 0.4, 10 + vx * t, 4 + vy * t
            states.append(ActorState(i, t, x + j * 7, y + j * 3, yaw + j * 0.1, vx, vy))
        if kind == "missing_history":
            states[44] = None
        actors.append(ActorHistory("AV" if j == 0 else f"actor_{j}", j + 1,
                                   object_type, label, 3 if j == 0 else 1,
                                   j == 0, j == 0, True,
                                   tuple(s is not None for s in states), tuple(states)))
    def points(y):
        return [{"x": x, "y": y, "z": 0.} for x in (-20., 60.)]
    lane = {"id": 1, "lane_type": "VEHICLE", "centerline": points(4.),
            "left_lane_boundary": points(6.3), "right_lane_boundary": points(1.),
            "left_lane_mark_type": "SOLID_WHITE", "right_lane_mark_type": "DASHED_WHITE",
            "successors": []}
    # The model's map splitting will be checked on the resulting real polylines.
    return ScenarioInput(1, f"audit_{kind}", "synthetic", "scenario_map", dt, 49,
                         tuple((i - 49) * dt for i in range(50)), "AV", "AV", tuple(actors),
                         {"lane_segments": {"1": lane}, "pedestrian_crossings": {}, "drivable_areas": {}})


def actor_oracle(adapted, ids, shape):
    """Analytic row-vector coordinate transforms; includes current missing-slot policy."""
    expected = np.zeros(shape, dtype=np.float64)
    histories = {h["agent_id"]: h for h in adapted["simpl"]["agent_histories"]}
    labels = adapted["simpl"]["preprocess"]["labels"]
    for index, aid in enumerate(ids):
        h = histories[aid]
        current = h["states"][-1]
        local = []
        for s in h["states"]:
            if not s["is_valid"]:
                local.append((np.zeros(2), None))
            else:
                xy = (np.array([s["x"], s["y"]]) - [current["x"], current["y"]]) @ rotation(current["yaw"])
                local.append((xy, s))
        for t, (xy, s) in enumerate(local):
            if t:
                expected[index, :2, t] = xy - local[t - 1][0]
            relative_yaw = s["yaw"] - current["yaw"] if s else 0.
            expected[index, 2:4, t] = [math.cos(relative_yaw), math.sin(relative_yaw)]
            expected[index, 4:6, t] = np.array([s["vx"], s["vy"]]) @ rotation(current["yaw"]) if s else 0.
            expected[index, 6 + labels.index(h["label"]), t] = 1.
            expected[index, -1, t] = float(s is not None)
    return expected


def midpoint(points):
    if len(points) == 1:
        return points[0]
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    middle = cumulative[-1] / 2
    idx = max(0, min(len(points) - 2, int(np.searchsorted(cumulative, middle)) - 1))
    denominator = cumulative[idx + 1] - cumulative[idx]
    fraction = (middle - cumulative[idx]) / denominator if denominator > 1e-6 else 0.
    return points[idx] + fraction * (points[idx + 1] - points[idx])


def map_oracle(adapted, shape):
    data = adapted["simpl"]
    p, ego = data["preprocess"], data["current_ego"]
    reference = np.array([ego["x"], ego["y"]])
    points = []
    for poly in data["polylines"]:
        xy = np.array(poly["points"], dtype=float)[:, :2]
        if np.linalg.norm(midpoint(xy) - reference) <= p["polyline_range_distance"]:
            points.extend(xy)
    pieces, buffer = [], []
    for point in points:
        if buffer and (len(buffer) >= p["max_num_point"] or
                       np.linalg.norm(point - buffer[-1]) > p["polyline_break_distance"]):
            pieces.append(np.array(buffer)); buffer = []
        buffer.append(point)
    if buffer:
        pieces.append(np.array(buffer))
    pieces.sort(key=lambda xy: np.linalg.norm(midpoint(xy) - reference))
    expected = np.zeros(shape)
    centers, vectors = [], []
    for i, xy in enumerate(pieces[:shape[0]]):
        xy = (xy - reference) @ rotation(ego["yaw"])
        center = midpoint(xy)
        direction = xy[-1] - xy[0]
        norm = np.linalg.norm(direction)
        vector = direction / np.clip(norm, 1e-6, 1e9)
        local = (xy - center) @ rotation(math.atan2(vector[1], vector[0]))
        expected[i, :len(xy)-1, :2] = (local[1:] + local[:-1]) / 2
        expected[i, :len(xy)-1, 2:] = np.diff(local, axis=0)
        centers.append(center); vectors.append(vector)
    return expected, centers, vectors


def require_close(actual, expected, name, atol=1e-5, rtol=0.):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError(f"{name}: shape mismatch or nonfinite values: {a.shape} vs {b.shape}")
    error = float(np.max(np.abs(a - b))) if a.size else 0.
    if not np.allclose(a, b, atol=atol, rtol=rtol):
        raise AssertionError(f"{name}: maximum absolute error {error:g} exceeds tolerance {atol:g}")
    return error


def rpe_oracle(adapted, ids, map_centers, map_vectors, nodes):
    data = adapted["simpl"]
    ego = data["current_ego"]
    histories = {h["agent_id"]: h for h in data["agent_histories"]}
    actor_capacity = data["preprocess"]["max_num_agent"]
    centers, vectors, indices = [], [], []
    for i, aid in enumerate(ids):
        s = histories[aid]["states"][-1]
        centers.append((np.array([s["x"], s["y"]]) - [ego["x"], ego["y"]]) @ rotation(ego["yaw"]))
        vectors.append([math.cos(s["yaw"] - ego["yaw"]), math.sin(s["yaw"] - ego["yaw"])])
        indices.append(i)
    centers.extend(map_centers); vectors.extend(map_vectors)
    indices.extend(range(actor_capacity, actor_capacity + len(map_centers)))
    result = np.zeros((nodes, nodes, 5))
    for ii, i in enumerate(indices):
        for jj, j in enumerate(indices):
            a, b = np.asarray(vectors[jj]), np.asarray(vectors[ii])
            delta = np.asarray(centers[jj]) - centers[ii]
            denominator = np.clip(np.linalg.norm(a) * np.linalg.norm(b), 1e-6, 1e9)
            den_position = np.clip(np.linalg.norm(a) * np.linalg.norm(delta), 1e-6, 1e9)
            result[i, j] = [a @ b / denominator, (a[0] * b[1] - a[1] * b[0]) / denominator,
                            a @ delta / den_position, (a[0] * delta[1] - a[1] * delta[0]) / den_position,
                            np.linalg.norm(delta) / 50.]
    return result


def validate_case(scenario, adapted, dump, prediction, config):
    arrays = {"actor": np.asarray(dump["actor"]).reshape(dump["actor_shape"]),
              "lane": np.asarray(dump["lane"]).reshape(dump["lane_shape"])}
    ids = dump["agent_ids"]
    checks = {"actor_feature_max_error": require_close(arrays["actor"], actor_oracle(adapted, ids, arrays["actor"].shape), "actor features")}
    expected_map, map_centers, map_vectors = map_oracle(adapted, arrays["lane"].shape)
    checks["map_feature_max_error"] = require_close(arrays["lane"], expected_map, "map features", atol=2e-5)
    n, modes, future = arrays["actor"].shape[0], config["simpl"]["num_modes"], config["simpl"]["num_future"]
    arrays["scores"] = np.asarray(dump["scores"]).reshape(n, modes)
    arrays["raw_trajectories"] = np.asarray(dump["raw_trajectories"]).reshape(n, modes, future, 4)
    nodes = n + arrays["lane"].shape[0]
    arrays["rpe"] = np.asarray(dump["rpe"]).reshape(nodes, nodes, 5)
    checks["rpe_feature_max_error"] = require_close(arrays["rpe"],
        rpe_oracle(adapted, ids, map_centers, map_vectors, nodes), "RPE features", atol=2e-5)
    for key, array in arrays.items():
        require_close(array, array, key)
    if np.any(arrays["scores"] < 0) or np.any(arrays["scores"] > 1):
        raise AssertionError("Invalid probabilities")
    require_close(arrays["scores"][:len(ids)].sum(axis=1), np.ones(len(ids)), "probability normalization", atol=1e-5)
    histories = {h["agent_id"]: h for h in adapted["simpl"]["agent_histories"]}
    target = histories[scenario.target_track_id]
    origin = target["states"][-1]
    row = ids.index(scenario.target_track_id)
    order = np.argsort(-arrays["scores"][row], kind="stable")
    converted = arrays["raw_trajectories"][row, order, :, :2] @ rotation(origin["yaw"]).T + [origin["x"], origin["y"]]
    # Artemis messages store world positions in float32, including large AV2 coordinates.
    converted_float32 = converted.astype(np.float32).astype(np.float64)
    checks["world_float32_quantization_max_m"] = float(np.max(np.abs(converted - converted_float32)))
    post = dump["postprocessed"][str(target["numeric_id"])]
    require_close([p["probability"] for p in post], arrays["scores"][row, order], "score ordering", atol=1e-6)
    checks["local_to_world_max_error_m"] = require_close(np.array([p["states"] for p in post])[:, 1:, :2], converted_float32,
                                                         "raw output reconstruction", atol=1e-5)
    crop = config["simpl"]["output_crop_steps"]
    checks["frozen_wrapper_max_error_m"] = require_close([m["xy_m"] for m in prediction["modes"]],
                                                       converted_float32[:, :crop], "frozen wrapper parity", atol=1e-5)
    require_close([m["probability"] for m in prediction["modes"]], arrays["scores"][row, order], "wrapper scores", atol=1e-6)
    dt = config["simpl"]["output_dt_s"]
    require_close([prediction["dt_s"], prediction["start_offset_s"]], [dt, dt], "forecast grid", atol=1e-9)
    expected_times = dt * np.arange(crop + 1)
    if not math.isclose(expected_times[-1], 6.):
        raise AssertionError("Expected six-second crop")
    for aid in ids:
        history = histories[aid]; s = history["states"][-1]
        canned = dump["canned"][str(history["numeric_id"])][0]
        local = np.c_[0.5 * np.arange(future + 1), np.zeros(future + 1)]
        expected = local @ rotation(s["yaw"]).T + [s["x"], s["y"]]
        require_close(np.asarray(canned["states"])[:, :2], expected.astype(np.float32), "known trajectory/current point", atol=1e-5)
        require_close(canned["dt"], dt, "postprocessor dt", atol=1e-7)
        if len(canned["states"]) != future + 1:
            raise AssertionError("Expected current state plus all future points")
    checks.update(status="passed", actors=len(ids), output_modes=len(post),
                  first_future_s=float(expected_times[1]), last_evaluated_s=float(expected_times[-1]),
                  missing_slot_policy="invalid slots: zero velocity/position, yaw cos=1, class retained, mask=0",
                  first_boundary_displacement="first slot zero; subsequent differences include zero-position missing slots")
    return checks, arrays


def verify_frozen(config):
    build = json.loads((ROOT / "build/predictor_build.json").read_text())
    if file_hash(ROOT / "build/simpl_adapter") != build["binaries"]["simpl_adapter"]:
        raise ValueError("Frozen SIMPL adapter binary changed")
    for name, expected in build["wrapper_sources"].items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"Frozen wrapper source changed: {name}")
    source = Path(config["paths"]["artemis"])
    # Verify headers used with the frozen static library; ignore unrelated ROS node headers.
    for name, expected in build["artemis_source_hashes"].items():
        linked = name.startswith("prediction/simpl_prediction/include/simpl_prediction/archetype/") or name in {
            "prediction/simpl_prediction/include/simpl_prediction/processing/preprocessor.hpp",
            "prediction/simpl_prediction/include/simpl_prediction/processing/postprocessor.hpp",
            "prediction/simpl_prediction/include/simpl_prediction/inference/onnx_runtime_engine.hpp"}
        if linked and file_hash(source / name) != expected:
            raise ValueError(f"Frozen core header changed: {name}")
    if file_hash(Path(build["onnxruntime_library"])) != build["onnxruntime_sha256"]:
        raise ValueError("Frozen ONNX Runtime library changed")
    preflight = json.loads((ROOT / "reports/preflight.json").read_text())
    if file_hash(Path(config["paths"]["onnx"])) != preflight["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint differs from the evaluated Autoware model")
    return build, preflight


def build_audit(config, build_dir, onnxruntime_dir):
    subprocess.run(["cmake", "-S", str(ROOT / "cpp/audit"), "-B", str(build_dir),
                    "-DCMAKE_BUILD_TYPE=Release", f"-DSIMPL_HEADERS={config['paths']['artemis']}/prediction/simpl_prediction/include",
                    f"-DFROZEN_CORE={ROOT}/build/libsimpl_core.a", f"-Donnxruntime_DIR={onnxruntime_dir}"], check=True)
    subprocess.run(["cmake", "--build", str(build_dir), "-j2"], check=True)
    return build_dir / "simpl_audit"


def run(output_dir, base_run, scenario_count=3, build_dir=None, onnxruntime_dir=None):
    import onnx
    output_dir, base_run = Path(output_dir).resolve(), Path(base_run).resolve()
    if output_dir.exists():
        raise ValueError("Audit output exists; use a new --output-dir")
    if scenario_count < 1:
        raise ValueError("Scenario count must be positive")
    config = json.loads((ROOT / "config/experiment.json").read_text())
    if config["simpl"]["score_threshold"] != 0 or config["simpl"]["stationary_override"]:
        raise ValueError("Audit requires all modes with no stationary override")
    build, preflight = verify_frozen(config)
    params = preflight["source"]["simpl_ros_parameters"]
    model = onnx.load(config["paths"]["onnx"])
    onnx.checker.check_model(model)
    tensors = {x.name: {"shape": [d.dim_value or d.dim_param for d in x.type.tensor_type.shape.dim],
                       "element_type": x.type.tensor_type.elem_type}
               for x in [*model.graph.input, *model.graph.output]}
    expected = {"actor": [50, 12, 8], "lane": [300, 10, 4], "rpe": [350, 350, 5],
                "pred_scores": [50, 6], "pred_trajs": [50, 6, 80, 4]}
    if {k: v["shape"] for k, v in tensors.items()} != expected or any(v["element_type"] != 1 for v in tensors.values()):
        raise ValueError("Export tensor names, shapes or dtypes differ from the audited contract")
    executable = build_audit(config, Path(build_dir or ROOT / "build/autoware_audit"),
                             onnxruntime_dir or "/opt/onnxruntime-gpu/lib/cmake/onnxruntime")
    cases = [synthetic_scenario(k) for k in ("straight", "stationary", "turning", "missing_history")]
    manifest = json.loads((base_run / "run_manifest.json").read_text())
    ids = manifest["definition"]["scenario_ids"][:scenario_count]
    for sid in ids:
        directory = base_run / "scenarios" / sid
        completion = json.loads((directory / "completion.json").read_text())
        if completion["run_signature"] != manifest["signature"]:
            raise ValueError("Base scenario signature differs")
        if file_hash(directory / "input.json") != completion["files"]["input.json"]:
            raise ValueError("Base observed input changed")
        cases.append(scenario_from_dict(json.loads((directory / "input.json").read_text())))
    # Include both positive and negative rotations and isolate translation from rotation.
    transforms = [("translated", 0., np.array([123., -57.])),
                  ("rotated", 0.73, np.zeros(2)), ("rotated_negative", -1.1, np.zeros(2))]
    environment = os.environ.copy()
    environment["LD_LIBRARY_PATH"] = ":".join([*config["runtime"]["library_directories"], environment.get("LD_LIBRARY_PATH", "")])
    output_dir.mkdir(parents=True)
    report = {"experiment": "autoware_adapter_correctness", "status": "running", "checks": {},
              "model_tensors": tensors, "base_run": str(base_run), "real_scenarios": ids,
              "config": config, "limitations": [
                  "Checks export/adapter consistency, not training-time feature semantics or cadence.",
                  "Checks learned predictions for finite values and coordinate consistency, not ideal synthetic accuracy.",
                  "Uses frozen preprocessing/postprocessing; does not exercise ROS node callbacks or upstream PyTorch export parity."],
              "provenance": {"checkpoint_sha256": file_hash(Path(config["paths"]["onnx"])),
                             "frozen_adapter_sha256": build["binaries"]["simpl_adapter"],
                             "frozen_core_sha256": file_hash(ROOT / "build/libsimpl_core.a"),
                             "audit_binary_sha256": file_hash(executable),
                             "onnxruntime_sha256": build["onnxruntime_sha256"],
                             "sources": {str(p.relative_to(ROOT)): file_hash(p) for p in [
                                 ROOT / "benchmark/autoware_audit.py", ROOT / "cpp/simpl_audit.cpp", ROOT / "cpp/audit/CMakeLists.txt",
                                 ROOT / "benchmark/adapters.py", ROOT / "scripts/validate_autoware_adapter.py"]}}}
    def invoke(scenario, name):
        adapted = adapt_scenario(scenario, config, params)
        request = {"schema_version": 1, "scenario": scenario.to_dict(), "adapted": adapted,
                   "parameters": {"simpl": config["simpl"], "model_path": config["paths"]["onnx"]}}
        process = subprocess.run([str(executable)], input=json.dumps(request, allow_nan=False),
                                 capture_output=True, text=True, timeout=120, env=environment)
        if process.returncode:
            raise RuntimeError(process.stderr)
        dump = json.loads(process.stdout)
        prediction = execute_predictor(ROOT / "build/simpl_adapter", scenario, config, 120, adapted)["prediction"]
        if prediction["status"] != "ok":
            raise AssertionError("Audit scenario unexpectedly excluded")
        checks, arrays = validate_case(scenario, adapted, dump, prediction, config)
        directory = output_dir / name
        directory.mkdir()
        write_json(directory / "input.json", scenario.to_dict())
        write_json(directory / "prediction.json", prediction)
        write_json(directory / "checks.json", checks)
        np.savez_compressed(directory / "tensors.npz", **arrays)
        report["checks"][name] = {**checks, "files": {p.name: file_hash(p) for p in directory.iterdir()}}
        print(json.dumps({"case": name, "status": "passed"}), flush=True)
        return arrays, prediction
    try:
        for scenario in cases:
            name = scenario.scenario_id
            original, prediction = invoke(scenario, name)
            for suffix, angle, translation in transforms:
                moved, shifted = invoke(rigid_transform(scenario, angle, translation), name + "_" + suffix)
                errors = {k: require_close(moved[k], original[k], f"{suffix} {k}", atol=5e-5)
                          for k in ("actor", "lane", "rpe")}
                expected_xy = np.array([m["xy_m"] for m in prediction["modes"]]) @ rotation(angle).T + translation
                errors["prediction_m"] = require_close([m["xy_m"] for m in shifted["modes"]], expected_xy,
                                                         "world-coordinate equivariance", atol=0.01)
                errors["probability"] = require_close([m["probability"] for m in shifted["modes"]],
                                                      [m["probability"] for m in prediction["modes"]],
                                                      "probability invariance", atol=1e-4)
                report["checks"][name + "_" + suffix]["equivariance_max_errors"] = errors
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["frozen_artifacts_unchanged"] = file_hash(ROOT / "build/simpl_adapter") == build["binaries"]["simpl_adapter"] and file_hash(ROOT / "build/libsimpl_core.a") == report["provenance"]["frozen_core_sha256"]
        write_json(output_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, default=ROOT / "runs/pilot_predictions")
    parser.add_argument("--scenario-count", type=int, default=3)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/autoware_audit")
    parser.add_argument("--onnxruntime-dir", type=Path, default=Path("/opt/onnxruntime-gpu/lib/cmake/onnxruntime"))
    args = parser.parse_args()
    result = run(args.output_dir, args.base_run, args.scenario_count, args.build_dir, args.onnxruntime_dir)
    print(json.dumps({"status": result["status"], "cases": len(result["checks"]),
                      "report": str(args.output_dir.resolve() / "report.json")}, indent=2))


if __name__ == "__main__":
    main()
