"""Observed-only context caps for the original checkpoint (no synthetic tokens)."""
from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ContextLimits:
    max_agents: int | None = None
    max_map_tokens: int | None = None
    agent_radius_m: float | None = None
    map_radius_m: float | None = None

    def __post_init__(self):
        for key in ("max_agents", "max_map_tokens"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"{key} must be a positive integer or null")
        for key in ("agent_radius_m", "map_radius_m"):
            value = getattr(self, key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{key} must be positive and finite or null")

    @property
    def native(self):
        return all(value is None for value in asdict(self).values())

    def to_dict(self):
        return {**asdict(self), "selection": "nearest_anchor_to_focal; native_index_breaks_ties; retain_native_order",
                "agent_cap_includes_focal": True, "focal_always_retained": True,
                "map_token": "native_10_point_polyline", "padding": "none; limits_are_caps",
                "sampling": "native_geometry_and_sampling_unchanged"}


def add_context_arguments(parser):
    parser.add_argument("--max-agents", type=int, help="Original model: maximum valid actors including focal")
    parser.add_argument("--max-map-tokens", type=int, help="Original model: maximum native map polylines")
    parser.add_argument("--agent-radius-m", type=float, help="Original model: focal-centered actor-anchor radius")
    parser.add_argument("--map-radius-m", type=float, help="Original model: focal-centered polyline-anchor radius")


def context_from_args(args):
    values = {key: getattr(args, key) for key in ContextLimits.__dataclass_fields__}
    return values if any(value is not None for value in values.values()) else None


def _select(centers, focal, cap, radius, keep_focal=False):
    distances = np.linalg.norm(np.asarray(centers) - focal, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite context anchor")
    indices = np.arange(len(distances))
    candidates = indices if radius is None else indices[distances <= radius]
    if keep_focal:
        candidates = candidates[candidates != 0]
    nearest = candidates[np.argsort(distances[candidates], kind="stable")]
    if cap is not None:
        nearest = nearest[:cap - int(keep_focal)]
    chosen = np.sort(np.concatenate(([0], nearest)) if keep_focal else nearest).astype(int)
    return chosen, distances


def apply_context_limits(sample, limits):
    """Slice the native sample and both RPE axes before collation/history masking."""
    if not isinstance(limits, ContextLimits):
        limits = ContextLimits(**limits)
    trajs, graph = sample["TRAJS"], sample["LANE_GRAPH"]
    na, nm = len(trajs["TRAJS_CTRS"]), len(graph["lane_ctrs"])
    if na < 1:
        raise ValueError("Missing focal actor")
    focal = np.asarray(trajs["TRAJS_CTRS"])[0]
    agents, ad = _select(trajs["TRAJS_CTRS"], focal, limits.max_agents, limits.agent_radius_m, True)
    lanes, md = _select(graph["lane_ctrs"], focal, limits.max_map_tokens, limits.map_radius_m)
    if len(lanes) == 0:
        raise ValueError("Context limits removed all map tokens; increase --map-radius-m")
    metadata = {**limits.to_dict(), "available_agents": na, "selected_agents": len(agents),
                "available_map_tokens": nm, "selected_map_tokens": len(lanes),
                "selected_scene_tokens": len(agents) + len(lanes),
                "agent_indices": agents.tolist(), "map_indices": lanes.tolist(),
                "actor_track_ids": [trajs["TRAJS_TID"][i] for i in agents],
                "agent_distances_m": ad[agents].tolist(), "map_distances_m": md[lanes].tolist()}
    if limits.native:
        return sample, metadata
    result = dict(sample)
    result["TRAJS"] = {key: value[agents].copy() if isinstance(value, np.ndarray)
                       else [value[i] for i in agents] for key, value in trajs.items()}
    result["LANE_GRAPH"] = {key: value[lanes].copy() if isinstance(value, np.ndarray) else value
                            for key, value in graph.items()}
    result["LANE_GRAPH"]["num_lanes"] = len(lanes)
    result["LANE_GRAPH"]["num_nodes"] = len(lanes) * graph["node_ctrs"].shape[1]
    indices = np.concatenate((agents, na + lanes))
    result["RPE"] = {}
    for key, value in sample["RPE"].items():
        if value is None:
            result["RPE"][key] = None
        else:
            result["RPE"][key] = value[..., indices, :][..., indices]
    return result, metadata
