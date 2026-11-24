"""Match Autoware temporal features within the original checkpoint's 48-slot input."""
import math

import numpy as np


def apply_history_encoding(batch, payload, window, mode):
    """Keep native context/anchors; optionally rebuild only real-actor temporal features."""
    import torch
    if mode not in {"native", "autoware"}:
        raise ValueError("history_encoding must be native or autoware")
    first = 50 - window.steps
    metadata = {"mode": mode, "encoder_slots": 48, "retained_observations": window.steps,
                "raw_slots": [first, 49], "span_s": round((window.steps - 1) * .1, 9),
                "scope": "all_real_actors; roster_and_anchors_unchanged",
                "architecture": "original_48_slot_encoder; not_native_8_slot_export"}
    if mode == "native":
        metadata["policy"] = "existing_upstream_features_and_controlled_history_mask"
        return batch, metadata
    actors = {a["track_id"]: a for a in payload["actors"]}
    ids = batch["TRAJS"][0]["TRAJS_TID"]
    existing = batch["ACTORS"]
    if tuple(existing.shape[1:]) != (14, 48) or len(ids) != len(existing):
        raise ValueError("History encoding must run on real actors before token padding")
    features = np.zeros(tuple(existing.shape), dtype=np.float32)
    for i, aid in enumerate(ids):
        states = actors[aid]["states"]
        current = states[-1]
        if current is None:
            raise ValueError("Selected actor is not observed at cutoff")
        c, s = math.cos(current["heading_rad"]), math.sin(current["heading_rad"])
        rot = np.array([[c, -s], [s, c]])
        previous = None
        for raw in range(first, 50):
            state = states[raw]
            slot = raw - 2
            if state is None:
                xy, velocity, yaw = np.zeros(2), np.zeros(2), 0.
            else:
                xy = (np.array([state["x"], state["y"]]) - [current["x"], current["y"]]) @ rot
                velocity = np.array([state["vx_mps"], state["vy_mps"]]) @ rot
                yaw = state["heading_rad"] - current["heading_rad"]
            if previous is not None:
                features[i, :2, slot] = xy - previous
            previous = xy
            features[i, 2:4, slot] = [math.cos(yaw), math.sin(yaw)]
            features[i, 4:6, slot] = velocity
            # Preserve the original checkpoint's seven class channels. The five
            # shared classes agree with Autoware; unknown/static remain native.
            features[i, 6:13, slot] = existing[i, 6:13, -1].numpy()
            features[i, 13, slot] = state is not None
    result = dict(batch)
    result["ACTORS"] = torch.from_numpy(features).to(dtype=existing.dtype)
    metadata.update(policy="autoware_temporal_features_in_recent_encoder_slots",
                    hidden_prefix="all_channels_zero", first_retained_displacement="zero",
                    missing_position="actor_local_zero", missing_heading="cos=1; sin=0",
                    missing_velocity="zero", missing_class="current_class_retained",
                    missing_availability=0, precision="raw_observed_coordinates_then_float32_features")
    return result, metadata
