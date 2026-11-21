"""Fixed-shape history ablations for the original SIMPL AV2 checkpoint."""
import copy
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HistoryWindow:
    steps: int = 48

    def __post_init__(self):
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or not 1 <= self.steps <= 48:
            raise ValueError("history_steps must be an integer between 1 and 48")

    @property
    def native(self):
        return self.steps == 48

    def to_dict(self):
        return {
            "history_steps": self.steps,
            "policy": "native_50_observations" if self.native else "recent_observations_masked_prefix",
            "scope": "all_actors", "grid_dt_s": 0.1,
            "encoder_tensor_steps": 48, "raw_observation_slots": 50,
            "available_history_span_s": round((self.steps - 1) * 0.1, 9),
            "first_retained_raw_slot": 2 if self.native else 50 - self.steps,
            "context_policy": "native_full_observation_actor_selection_frozen",
            "boundary_displacement": "upstream_native" if self.native else "zero_first_retained",
            "padding_policy": "upstream_native" if self.native else
                "hidden_features_zero; positions_repeat_first_retained_observation; retained_gaps_forward_then_backward_fill",
        }


def apply_history_window(sample, window):
    """Mask temporal features after native context selection, before displacement creation.

    Anchors, actor identities, map features, RPE, and forecast cutoff are fixed.
    Native 48 is an exact passthrough of upstream's 50-slot preprocessing,
    including its boundary displacement from raw slot 1 into encoder slot 2.
    """
    if not isinstance(window, HistoryWindow):
        window = HistoryWindow(window)
    trajs = sample["TRAJS"]
    flags = np.asarray(trajs["PAD_OBS"])
    if flags.ndim != 2 or flags.shape[1] != 50:
        raise ValueError("Expected native 50-slot observations before collation")
    if not np.all(flags[:, -1] == 1):
        raise ValueError("Every selected actor must be observed at the cutoff")
    metadata = window.to_dict()
    metadata["actor_track_ids"] = list(trajs["TRAJS_TID"])
    first = metadata["first_retained_raw_slot"]
    metadata["valid_observations_per_actor"] = flags[:, first:].sum(axis=1).astype(int).tolist()
    if window.native:
        return sample, metadata
    result = dict(sample)
    masked = copy.deepcopy(trajs)
    result["TRAJS"] = masked
    for i in range(flags.shape[0]):
        observed = np.flatnonzero(flags[i, first:] == 1) + first
        # Repad only from retained real observations, never an older padded value.
        for key in ("TRAJS_POS_OBS", "TRAJS_ANG_OBS"):
            values = masked[key][i]
            last = int(observed[0])
            for j in range(first, 50):
                if flags[i, j] == 1:
                    last = j
                values[j] = trajs[key][i, last]
        masked["TRAJS_POS_OBS"][i, :first] = masked["TRAJS_POS_OBS"][i, first]
        # Zero hidden angle, velocity, class and availability channels. Positions
        # above yield zero hidden displacements and zero boundary displacement.
        for key in ("TRAJS_ANG_OBS", "TRAJS_VEL_OBS", "TRAJS_TYPE", "PAD_OBS"):
            masked[key][i, :first] = 0
        missing = flags[i] == 0
        masked["TRAJS_VEL_OBS"][i, missing] = 0
        masked["TRAJS_TYPE"][i, missing] = 0
    return result, metadata
