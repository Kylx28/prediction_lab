"""AV2 actor/map conversion for the unmodified Artemis predictor interfaces."""
from collections import Counter
import math

AGENT_LABELS = {
    "VEHICLE": 0, "PEDESTRIAN": 1, "MOTORCYCLIST": 2, "CYCLIST": 3, "LARGE_VEHICLE": 4,
}
MAP_LABELS = {
    "ROADWAY": 0, "BUS_LANE": 1, "BIKE_LANE": 2, "DASH_SOLID": 3,
    "DASHED": 4, "DOUBLE_DASH": 5, "SOLID": 6, "DOUBLE_SOLID": 7,
    "SOLID_DASH": 8, "CROSSWALK": 9, "UNKNOWN": 10,
}
LANE_LABELS = {"VEHICLE": "ROADWAY", "BUS": "BUS_LANE", "BIKE": "BIKE_LANE"}
CLASSIFICATIONS = {
    "vehicle": "car", "bus": "bus", "pedestrian": "pedestrian",
    "motorcyclist": "motorcycle", "cyclist": "bicycle",
}


def clean_points(raw):
    """Keep finite XYZ coordinates, removing consecutive zero-length XY segments."""
    points = []
    for point in raw:
        xyz = tuple(float(point[axis]) for axis in ("x", "y", "z"))
        if not all(math.isfinite(value) for value in xyz):
            raise ValueError("Nonfinite map geometry")
        if not points or math.dist(xyz[:2], points[-1][:2]) > 1e-6:
            points.append(xyz)
    return points


def resample(points, count):
    """Match the Artemis lane converter's equal-XY-distance interpolation."""
    if count < 2:
        raise ValueError("At least two resampling points are required")
    if len(points) < 2:
        return []
    distances = [0.0]
    for a, b in zip(points, points[1:]):
        distances.append(distances[-1] + math.dist(a[:2], b[:2]))
    output = []
    segment = 0
    for i in range(count - 1):
        target = distances[-1] * i / (count - 1)
        while segment + 2 < len(points) and distances[segment + 1] < target:
            segment += 1
        length = distances[segment + 1] - distances[segment]
        fraction = (target - distances[segment]) / length
        a, b = points[segment], points[segment + 1]
        output.append(tuple(x + fraction * (y - x) for x, y in zip(a, b)))
    output.append(points[-1])
    return output


def aligned_edges(left, right):
    if len(left) < 2 or len(right) < 2:
        return left, right
    direct = math.dist(left[0][:2], right[0][:2]) + math.dist(left[-1][:2], right[-1][:2])
    reverse = math.dist(left[0][:2], right[-1][:2]) + math.dist(left[-1][:2], right[0][:2])
    return left, list(reversed(right)) if reverse < direct else right


def marking_label(marking):
    # AV2's line colors do not have a channel in Artemis MapLabel.
    pattern = marking.removesuffix("_WHITE").removesuffix("_YELLOW").removesuffix("_BLUE")
    mapping = {
        "DASH_SOLID": "DASH_SOLID", "DASHED": "DASHED", "DOUBLE_DASH": "DOUBLE_DASH",
        "SOLID": "SOLID", "DOUBLE_SOLID": "DOUBLE_SOLID", "SOLID_DASH": "SOLID_DASH",
    }
    return mapping.get(pattern, "UNKNOWN")


def adapt_map(geometry, settings):
    lanes = []
    polylines = []
    boundary_keys = set()
    diagnostics = Counter()
    lane_records = sorted(geometry["lane_segments"].values(), key=lambda lane: int(lane["id"]))

    def append_polyline(points, label, source, deduplicate=False):
        if len(points) < 2:
            diagnostics["degenerate_polylines"] += 1
            return
        if deduplicate:
            coordinates = tuple(points)
            key = (label, min(coordinates, tuple(reversed(coordinates))))
            if key in boundary_keys:
                diagnostics["duplicate_boundaries"] += 1
                return
            boundary_keys.add(key)
        polylines.append({
            "id": len(polylines) + 1, "source": source,
            "label": label, "label_id": MAP_LABELS[label],
            "points": [list(point) for point in resample(points, settings["map_polyline_points"])],
        })

    seen_lane_ids = set()
    for lane in lane_records:
        lane_id = int(lane["id"])
        if lane_id in seen_lane_ids:
            raise ValueError(f"Duplicate lane ID {lane_id}")
        seen_lane_ids.add(lane_id)
        lane_type = lane["lane_type"]
        diagnostics["lane_type_" + lane_type] += 1
        left = clean_points(lane.get("left_lane_boundary", []))
        right = clean_points(lane.get("right_lane_boundary", []))
        center = clean_points(lane.get("centerline", []))
        if len(center) < 2 and len(left) >= 2 and len(right) >= 2:
            edge_left, edge_right = aligned_edges(left, right)
            center = [tuple((a + b) / 2 for a, b in zip(p, q))
                      for p, q in zip(resample(edge_left, 20), resample(edge_right, 20))]
            diagnostics["derived_centerlines"] += 1
        if len(center) < 2:
            diagnostics["degenerate_lanes"] += 1
            continue
        if lane_type in settings["centerline_lane_types"]:
            lanes.append({"id": lane_id, "points": [[p[0], p[1]] for p in center],
                          "successors": sorted(set(int(s) for s in lane["successors"]))})
        else:
            diagnostics["centerline_excluded_lane_types"] += 1
        append_polyline(center, LANE_LABELS.get(lane_type, "UNKNOWN"),
                        f"lane/{lane_id}/center")
        append_polyline(left, marking_label(lane["left_lane_mark_type"]),
                        f"lane/{lane_id}/left", True)
        append_polyline(right, marking_label(lane["right_lane_mark_type"]),
                        f"lane/{lane_id}/right", True)

    available = {lane["id"] for lane in lanes}
    for lane in lanes:
        successors = lane["successors"]
        lane["successors"] = [sid for sid in successors if sid in available]
        diagnostics["unavailable_successor_links"] += len(successors) - len(lane["successors"])

    for crossing in sorted(geometry["pedestrian_crossings"].values(), key=lambda c: int(c["id"])):
        edge1, edge2 = aligned_edges(clean_points(crossing["edge1"]),
                                     clean_points(crossing["edge2"]))
        if len(edge1) < 2 or len(edge2) < 2:
            diagnostics["degenerate_crosswalks"] += 1
            continue
        # Match the open polygon sequence used by Artemis's LaneletConverter.
        polygon = edge1 + list(reversed(edge2))
        append_polyline(polygon, "CROSSWALK", f"crosswalk/{crossing['id']}")
    diagnostics["centerline_lanes"] = len(lanes)
    diagnostics["simpl_polylines"] = len(polylines)
    diagnostics["drivable_areas_preserved_in_input_only"] = len(geometry["drivable_areas"])
    return {"lanes": lanes}, polylines, dict(diagnostics)


def simpl_state(state, z):
    if state is None:
        return {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0,
                "vx": 0.0, "vy": 0.0, "is_valid": False}
    return {"x": state.x, "y": state.y, "z": z, "yaw": state.heading_rad,
            "vx": state.vx_mps, "vy": state.vy_mps, "is_valid": True}


def centerline_state(actor, state, scenario, settings):
    stamp = settings["centerline_clock_origin_s"] + state.timestep * scenario.dt_s
    return {
        "valid": True, "id": actor.numeric_id, "track_id": actor.track_id,
        "classification": CLASSIFICATIONS.get(actor.object_type, "unknown"),
        "frame_id": scenario.frame_id, "stamp_sec": stamp, "prediction_stamp_sec": stamp,
        "position": [state.x, state.y], "yaw": state.heading_rad,
        "velocity": [state.vx_mps, state.vy_mps],
        "speed": math.hypot(state.vx_mps, state.vy_mps),
        "size": settings["actor_dimensions_m"],
        "center": {"position": [state.x, state.y, settings["actor_z_m"]],
                   "orientation_xyzw": [0.0, 0.0, math.sin(state.heading_rad / 2),
                                        math.cos(state.heading_rad / 2)]},
        "velocity_3d": [state.vx_mps, state.vy_mps, 0.0],
    }


def history_sample_indices(num_past, cutoff_timestep, grid_dt_s, spacing_s):
    """Select oldest-to-newest observation slots, always ending at the cutoff."""
    if not math.isfinite(spacing_s) or spacing_s <= 0:
        raise ValueError("History spacing must be finite and positive")
    if not math.isfinite(grid_dt_s) or grid_dt_s <= 0:
        raise ValueError("Observation grid spacing must be finite and positive")
    if not isinstance(num_past, int) or isinstance(num_past, bool) or num_past < 1:
        raise ValueError("Invalid SIMPL history length")
    stride = round(spacing_s / grid_dt_s)
    if stride < 1 or not math.isclose(stride * grid_dt_s, spacing_s, abs_tol=1e-9):
        raise ValueError(
            f"History spacing must be a positive multiple of the {grid_dt_s:g} s observation grid")
    first = cutoff_timestep - (num_past - 1) * stride
    if first < 0:
        raise ValueError(
            f"{num_past} states at {spacing_s:g} s spacing exceed the available observed history")
    return list(range(first, cutoff_timestep + 1, stride))


def adapt_actors(scenario, config, preprocess):
    settings = config["adapters"]
    if config["simpl"]["pedestrian_heading"] != "dataset_heading":
        raise ValueError("This adapter implements the dataset-heading experiment")
    count = config["simpl"]["num_past"]
    indices = history_sample_indices(
        count, scenario.cutoff_timestep, scenario.dt_s, config["simpl"]["history_dt_s"])
    ego = next(actor for actor in scenario.actors if actor.is_ego)
    current_ego = simpl_state(ego.states[-1], settings["actor_z_m"])
    candidates = []
    exclusions = Counter()
    for actor in scenario.actors:
        if not actor.active_at_cutoff:
            exclusions["inactive_at_cutoff"] += 1
        elif actor.model_class not in preprocess["labels"]:
            exclusions["unsupported_class"] += 1
        else:
            candidates.append(actor)
    candidates.sort(key=lambda actor: (
        math.hypot(actor.states[-1].x - current_ego["x"],
                   actor.states[-1].y - current_ego["y"]), actor.numeric_id))
    selected = candidates[:preprocess["max_num_agent"]]
    histories = [{
        "agent_id": actor.track_id, "numeric_id": actor.numeric_id,
        "label": actor.model_class, "label_id": AGENT_LABELS[actor.model_class],
        "states": [simpl_state(actor.states[index], settings["actor_z_m"]) for index in indices],
    } for actor in selected]
    target = next(actor for actor in scenario.actors if actor.is_target)
    selected_ids = {actor.track_id for actor in selected}
    if not target.active_at_cutoff:
        target_status = "inactive_at_cutoff"
    elif target.model_class not in preprocess["labels"]:
        target_status = "unsupported_class"
    elif target.track_id not in selected_ids:
        target_status = "outside_agent_capacity"
    else:
        target_status = "ready"
    frames = []
    for timestep, time_s in enumerate(scenario.observed_times_s):
        tracks = [centerline_state(actor, actor.states[timestep], scenario, settings)
                  for actor in scenario.actors if actor.states[timestep] is not None]
        frames.append({"timestep": timestep, "time_s": time_s, "tracks": tracks})
    return {
        "current_ego": current_ego, "agent_histories": histories,
        "preprocess": preprocess, "target_status": target_status,
        "history_sampling": {
            "spacing_s": config["simpl"]["history_dt_s"],
            "span_s": (indices[-1] - indices[0]) * scenario.dt_s,
            "timesteps": indices,
            "times_s": [scenario.observed_times_s[index] for index in indices],
            "policy": "subsample observed grid; retain missing-state masks",
        },
        "diagnostics": {
            **exclusions, "eligible_agents": len(candidates), "selected_agents": len(selected),
            "capacity_excluded_agents": max(0, len(candidates) - len(selected)),
            "selected_missing_history_states": sum(
                not state["is_valid"] for history in histories for state in history["states"]),
        },
    }, {"target_numeric_id": target.numeric_id, "frames": frames}


def adapt_scenario(scenario, config, source_parameters):
    """Produce only observed inputs for downstream C++ wrappers."""
    settings = config["adapters"]
    if (not math.isfinite(settings["actor_z_m"])
            or len(settings["actor_dimensions_m"]) != 3
            or any(not math.isfinite(value) or value < 0 for value in settings["actor_dimensions_m"])
            or settings["centerline_clock_origin_s"] <= 0):
        raise ValueError("Invalid missing-field defaults or predictor clock origin")
    preprocess = dict(source_parameters["preprocess"])
    if preprocess["num_past"] != config["simpl"]["num_past"]:
        raise ValueError("SIMPL configured history differs from source preprocessing")
    lane_map, polylines, diagnostics = adapt_map(scenario.map_geometry, settings)
    simpl, centerline = adapt_actors(scenario, config, preprocess)
    simpl["polylines"] = polylines
    centerline["lane_map"] = lane_map
    centerline["target_status"] = "ready" if lane_map["lanes"] else "cv_fallback_no_lane_map"
    return {
        "schema_version": 1, "scenario_id": scenario.scenario_id,
        "target_track_id": scenario.target_track_id, "frame_id": scenario.frame_id,
        "dt_s": scenario.dt_s, "simpl": simpl, "centerline": centerline,
        "map_diagnostics": diagnostics,
    }
