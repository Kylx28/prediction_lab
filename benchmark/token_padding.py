"""Controlled zero-token padding with an explicit masked control."""
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TokenPadding:
    mode: str = "none"
    actor_capacity: int = 50
    map_capacity: int = 300

    def __post_init__(self):
        if self.mode not in {"none", "unmasked", "masked"}:
            raise ValueError("token_padding must be none, unmasked or masked")
        for key in ("actor_capacity", "map_capacity"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")

    def to_dict(self):
        return {**asdict(self), "capacity_policy": "minimum_size; never_trim_real_tokens",
                "dummy_features": "all_channels_zero", "dummy_rpe": "zero_for_any_dummy_pair",
                "mask": "exclude_dummy_keys_at_every_fusion_layer" if self.mode == "masked" else "none_added"}


def apply_token_padding(batch, spec):
    """Pad after feature creation so dummy actors are entirely zero, including cos(yaw)."""
    import torch
    if not isinstance(spec, TokenPadding):
        spec = TokenPadding(spec)
    if batch["BATCH_SIZE"] != 1:
        raise ValueError("Padding experiment requires one scenario per batch")
    na, nm = len(batch["ACTORS"]), len(batch["LANES"])
    pa = na if spec.mode == "none" else max(na, spec.actor_capacity)
    pm = nm if spec.mode == "none" else max(nm, spec.map_capacity)
    metadata = {**spec.to_dict(), "real_actors": na, "real_map_tokens": nm,
                "tensor_actors": pa, "tensor_map_tokens": pm,
                "dummy_actors": pa - na, "dummy_map_tokens": pm - nm,
                "actor_capacity_exceeded": na > spec.actor_capacity,
                "map_capacity_exceeded": nm > spec.map_capacity}
    if spec.mode == "none":
        return batch, metadata
    result = dict(batch)
    actors = batch["ACTORS"].new_zeros((pa, *batch["ACTORS"].shape[1:]))
    lanes = batch["LANES"].new_zeros((pm, *batch["LANES"].shape[1:]))
    actors[:na] = batch["ACTORS"]
    lanes[:nm] = batch["LANES"]
    result.update(ACTORS=actors, LANES=lanes,
                  ACTOR_IDCS=[torch.arange(pa)], LANE_IDCS=[torch.arange(pm)])
    original = batch["RPE"][0]
    indices = torch.cat((torch.arange(na), pa + torch.arange(nm)))
    rpe = original["scene"].new_zeros((5, pa + pm, pa + pm))
    rpe[:, indices[:, None], indices[None, :]] = original["scene"]
    old_mask = original["scene_mask"]
    mask = None
    if spec.mode == "masked" or old_mask is not None:
        mask = torch.zeros((pa + pm, pa + pm), dtype=torch.bool)
        if old_mask is not None:
            mask[indices[:, None], indices[None, :]] = old_mask
        if spec.mode == "masked":
            # MHA key_padding_mask[query, key]: every query excludes dummy keys.
            dummy = torch.ones(pa + pm, dtype=torch.bool)
            dummy[indices] = False
            mask[:, dummy] = True
    result["RPE"] = [{"scene": rpe, "scene_mask": mask}]
    return result, metadata
