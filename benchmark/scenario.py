"""Shared, predictor-independent scenario records."""
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ActorState:
    timestep: int
    time_s: float
    x: float
    y: float
    heading_rad: float
    vx_mps: float
    vy_mps: float


@dataclass(frozen=True)
class ActorHistory:
    track_id: str
    numeric_id: int
    object_type: str
    model_class: str | None
    category: int
    is_ego: bool
    is_target: bool
    active_at_cutoff: bool
    availability: tuple[bool, ...]
    states: tuple[ActorState | None, ...]


@dataclass(frozen=True)
class ScenarioInput:
    schema_version: int
    scenario_id: str
    city: str
    frame_id: str
    dt_s: float
    cutoff_timestep: int
    observed_times_s: tuple[float, ...]
    target_track_id: str
    ego_track_id: str
    actors: tuple[ActorHistory, ...]
    map_geometry: dict[str, Any]

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class ScenarioReference:
    schema_version: int
    scenario_id: str
    target_track_id: str
    object_type: str
    frame_id: str
    offsets_s: tuple[float, ...]
    xy_m: tuple[tuple[float, float], ...]
    moving_vehicle: bool
    motion_displacement_m: float | None
    motion_history_complete: bool

    def to_dict(self):
        return asdict(self)
