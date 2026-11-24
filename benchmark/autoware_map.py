"""Autoware-style map geometry expressed in upstream SIMPL's feature interface."""
import json

import numpy as np

from .adapters import adapt_map
from .autoware_audit import map_oracle, rotation
from .runner import ROOT, file_hash


def construction_settings():
    config = json.loads((ROOT / "config/experiment.json").read_text())
    preflight = json.loads((ROOT / "reports/preflight.json").read_text())
    return {"adapters": config["adapters"],
            "preprocess": preflight["source"]["simpl_ros_parameters"]["preprocess"],
            "reference": "ego_at_cutoff", "synthetic_padding": False,
            "semantic_policy": "zero_all_12_semantic_channels",
            "source_preflight_sha256": file_hash(ROOT / "reports/preflight.json"),
            "construction": "audited_autoware_resample_flatten_split_range_and_nearest_token_selection"}


def apply_autoware_map(sample, payload, dataset, settings):
    """Only replace the graph and map-related RPE. Actor features/roster stay native."""
    import torch
    ego = next(a for a in payload["actors"] if a["is_ego"])["states"][-1]
    if ego is None:
        raise ValueError("Autoware map selection requires ego observed at cutoff")
    _, polylines, diagnostics = adapt_map(payload["map_geometry"], settings["adapters"])
    p = settings["preprocess"]
    adapted = {"simpl": {"preprocess": p, "polylines": polylines,
                          "current_ego": {"x": ego["x"], "y": ego["y"], "yaw": ego["heading_rad"]}}}
    geometry, centers, vectors = map_oracle(adapted, (p["max_num_polyline"], p["max_num_point"], 4))
    count = len(centers)
    if not count:
        raise ValueError("Autoware map construction produced no tokens")
    if p["max_num_point"] != 10:
        raise ValueError("Upstream checkpoint requires 10 map point slots")
    # Convert ego-relative anchors to the native focal scene frame. Token-local
    # geometry is independent of the outer scene frame and can be copied directly.
    ego_rotation = rotation(ego["heading_rad"])
    world_centers = np.asarray(centers) @ ego_rotation.T + [ego["x"], ego["y"]]
    scene_centers = (world_centers - sample["ORIG"]) @ sample["ROT"]
    scene_vectors = np.asarray(vectors) @ ego_rotation.T @ sample["ROT"]
    graph = {"node_ctrs": geometry[:count, :, :2].astype(np.float32),
             "node_vecs": geometry[:count, :, 2:].astype(np.float32),
             "lane_ctrs": scene_centers.astype(np.float32),
             "lane_vecs": scene_vectors.astype(np.float32),
             "num_lanes": count, "num_nodes": count * 10}
    for key, width in (("intersect", None), ("lane_type", 3), ("cross_left", 3),
                       ("cross_right", 3), ("left", None), ("right", None)):
        graph[key] = np.zeros((count, 10) if width is None else (count, 10, width), dtype=np.float32)
    result = dict(sample)
    result["LANE_GRAPH"] = graph
    ctrs = torch.cat((torch.from_numpy(sample["TRAJS"]["TRAJS_CTRS"]), torch.from_numpy(graph["lane_ctrs"])))
    vecs = torch.cat((torch.from_numpy(sample["TRAJS"]["TRAJS_VECS"]), torch.from_numpy(graph["lane_vecs"])))
    scene, mask = dataset._get_rpe(ctrs, vecs)
    result["RPE"] = {"scene": scene, "scene_mask": mask}
    metadata = {"mode": "autoware", "settings": settings,
                "native_map_tokens": int(sample["LANE_GRAPH"]["num_lanes"]),
                "constructed_map_tokens": count, "source_polylines": len(polylines),
                "unused_capacity_not_inserted": p["max_num_polyline"] - count,
                "map_diagnostics": diagnostics, "actor_inputs": "native_unchanged",
                "rpe": "native_encoding_recomputed_for_new_map_anchors"}
    return result, metadata
