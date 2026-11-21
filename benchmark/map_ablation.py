"""Map-information ablations without changing original SIMPL geometry/context."""
from dataclasses import dataclass

MAP_FEATURE_MODES = ("full", "geometry-only")


@dataclass(frozen=True)
class MapFeatures:
    mode: str = "full"

    def __post_init__(self):
        if self.mode not in MAP_FEATURE_MODES:
            raise ValueError("map_features must be full or geometry-only")

    def to_dict(self):
        return {
            "mode": self.mode, "lane_channels": 16,
            "geometry_channels": [0, 1, 2, 3],
            "zeroed_channels": list(range(4, 16)) if self.mode == "geometry-only" else [],
            "semantic_channels": {"intersection": [4], "lane_type": [5, 6, 7],
                                  "left_crossability": [8, 9, 10], "right_crossability": [11, 12, 13],
                                  "left_neighbor": [14], "right_neighbor": [15]},
            "context_policy": "native_lane_geometry_sampling_selection_anchors_and_rpe_unchanged",
        }


def apply_map_features(batch, features):
    """Only LANES enters the model; raw map attributes stay available for provenance."""
    if not isinstance(features, MapFeatures):
        features = MapFeatures(features)
    lanes = batch["LANES"]
    if lanes.ndim != 3 or tuple(lanes.shape[1:]) != (10, 16):
        raise ValueError("Expected original lane tensor with shape M x 10 x 16")
    if features.mode == "full":
        return batch, features.to_dict()
    result = dict(batch)
    result["LANES"] = lanes.clone()
    result["LANES"][..., 4:] = 0
    return result, features.to_dict()
