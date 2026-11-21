"""Load AV2 into observed predictor inputs and separate scoring labels."""
from collections import defaultdict
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from .scenario import ActorHistory, ActorState, ScenarioInput, ScenarioReference


def source_paths(dataset, scenario_id):
    if Path(scenario_id).name != scenario_id or scenario_id in {".", ".."}:
        raise ValueError("Scenario ID must be a directory name")
    directory = Path(dataset) / scenario_id
    return (directory / f"scenario_{scenario_id}.parquet",
            directory / f"log_map_archive_{scenario_id}.json")


def finite_values(row, fields):
    values = tuple(float(row[field]) for field in fields)
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Nonfinite actor data for track {row['track_id']}")
    return values


def observed_rows_to_input(rows, map_geometry, scenario_id, config):
    """This function accepts observed rows only, never future annotations."""
    protocol = config["protocol"]
    cutoff = protocol["cutoff_timestep"]
    steps = protocol["observed_steps"]
    dt = protocol["dt_s"]
    if not rows or any(not row["observed"] or not 0 <= row["timestep"] <= cutoff
                       for row in rows):
        raise ValueError("Predictor input contains invalid or future rows")
    focal_ids = {row["focal_track_id"] for row in rows}
    cities = {row["city"] for row in rows}
    if len(focal_ids) != 1 or len(cities) != 1:
        raise ValueError("Inconsistent scenario metadata")
    focal = next(iter(focal_ids))
    histories = defaultdict(list)
    for row in rows:
        if row["scenario_id"] != scenario_id:
            raise ValueError("Scenario ID differs from its directory")
        histories[row["track_id"]].append(row)
    if focal not in histories or "AV" not in histories:
        raise ValueError("Missing observed focal or ego track")
    actors = []
    for numeric_id, track_id in enumerate(sorted(histories), start=1):
        track_rows = histories[track_id]
        types = {row["object_type"] for row in track_rows}
        categories = {int(row["object_category"]) for row in track_rows}
        if len(types) != 1 or len(categories) != 1:
            raise ValueError(f"Inconsistent observed type/category for {track_id}")
        states = [None] * steps
        for row in track_rows:
            timestep = int(row["timestep"])
            if states[timestep] is not None:
                raise ValueError(f"Duplicate state for {track_id} at {timestep}")
            x, y, heading, vx, vy = finite_values(
                row, ("position_x", "position_y", "heading", "velocity_x", "velocity_y"))
            states[timestep] = ActorState(
                timestep, round((timestep - cutoff) * dt, 9), x, y, heading, vx, vy)
        object_type = next(iter(types))
        actors.append(ActorHistory(
            track_id, numeric_id, object_type, config["class_mapping"].get(object_type),
            next(iter(categories)), track_id == "AV", track_id == focal,
            states[-1] is not None, tuple(state is not None for state in states),
            tuple(states)))
    focal_actor = next(actor for actor in actors if actor.is_target)
    ego_actor = next(actor for actor in actors if actor.is_ego)
    if not focal_actor.active_at_cutoff or not ego_actor.active_at_cutoff:
        raise ValueError("Focal/ego track is absent at the forecast cutoff")
    if focal_actor.category != 3:
        raise ValueError("Target is not an AV2 focal track")
    return ScenarioInput(
        1, scenario_id, next(iter(cities)), "scenario_map", dt, cutoff,
        tuple(round((i - cutoff) * dt, 9) for i in range(steps)),
        focal, "AV", tuple(actors), map_geometry)


def future_rows_to_reference(rows, inputs, config):
    protocol = config["protocol"]
    first = protocol["first_future_timestep"]
    steps = protocol["forecast_steps"]
    focal_rows = sorted(
        (row for row in rows if row["track_id"] == inputs.target_track_id),
        key=lambda row: row["timestep"])
    if [row["timestep"] for row in focal_rows] != list(range(first, first + steps)):
        raise ValueError("Focal future is incomplete or duplicated")
    if any(row["observed"] for row in focal_rows):
        raise ValueError("Observed data appeared in the future reference")
    points = tuple(finite_values(row, ("position_x", "position_y")) for row in focal_rows)
    target = next(actor for actor in inputs.actors if actor.is_target)
    window_steps = round(protocol["motion_window_s"] / inputs.dt_s)
    if not math.isclose(window_steps * inputs.dt_s, protocol["motion_window_s"], abs_tol=1e-9):
        raise ValueError("Motion window must align with the observation grid")
    start = inputs.cutoff_timestep - window_steps
    complete = start >= 0 and all(target.availability[start:])
    displacement = None
    if complete:
        a, b = target.states[start], target.states[-1]
        displacement = math.hypot(b.x - a.x, b.y - a.y)
    moving = (complete and target.object_type in {"vehicle", "bus"}
              and displacement >= protocol["motion_min_displacement_m"])
    return ScenarioReference(
        1, inputs.scenario_id, target.track_id, target.object_type, inputs.frame_id,
        tuple(round((i + 1) * inputs.dt_s, 9) for i in range(steps)),
        points, moving, displacement, complete)


def load_scenario(dataset, scenario_id, config):
    protocol = config["protocol"]
    if (protocol["observed_steps"] != protocol["cutoff_timestep"] + 1
            or protocol["first_future_timestep"] != protocol["observed_steps"]):
        raise ValueError("Invalid observation/future boundary")
    parquet_path, map_path = source_paths(dataset, scenario_id)
    geometry = json.loads(map_path.read_text())
    if not isinstance(geometry.get("lane_segments"), dict) or not geometry["lane_segments"]:
        raise ValueError("Map has no lane-segment dictionary")
    for section in ("drivable_areas", "pedestrian_crossings"):
        if section not in geometry:
            raise ValueError(f"Map missing {section}")
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    observed = [row for row in rows if row["observed"]]
    future = [row for row in rows if not row["observed"]]
    if any(row["timestep"] < protocol["first_future_timestep"] for row in future):
        raise ValueError("Unobserved row before prediction cutoff")
    inputs = observed_rows_to_input(observed, geometry, scenario_id, config)
    reference = future_rows_to_reference(future, inputs, config)
    return inputs, reference
