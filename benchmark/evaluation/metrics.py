"""Forecast metrics on aligned future samples, independent of ROS."""
import numpy as np


def mode_errors(modes, reference, steps):
    xy = np.asarray([mode["xy_m"][:steps] for mode in modes], dtype=np.float64)
    target = np.asarray(reference[:steps], dtype=np.float64)
    if xy.ndim != 3 or target.shape != xy.shape[1:] or target.shape != (steps, 2):
        raise ValueError("Forecast and reference must share an (N,2) future grid")
    errors = np.linalg.norm(xy - target, axis=-1)
    return errors.mean(axis=1), errors[:, -1]


def rank_metrics(ades, fdes, threshold, max_rank):
    """Minimize ADE and FDE independently within each probability-ranked prefix."""
    rows = []
    previous_ade = previous_fde = None
    for k in range(1, max_rank + 1):
        used = min(k, len(ades))
        ade = float(np.min(ades[:used]))
        fde = float(np.min(fdes[:used]))
        recovered = k > 1 and previous_fde > threshold and fde <= threshold
        rows.append({
            "rank": k, "usable_at_rank": k <= len(ades),
            "min_ade_m": ade, "min_fde_m": fde, "miss": int(fde > threshold),
            "previous_miss": None if k == 1 else int(previous_fde > threshold),
            "recovered": int(recovered),
            "ade_reduction_m": None if k == 1 else previous_ade - ade,
            "fde_reduction_m": None if k == 1 else previous_fde - fde,
        })
        previous_ade, previous_fde = ade, fde
    return rows


def pair_separation(a, b, steps):
    distances = np.linalg.norm(
        np.asarray(a["xy_m"][:steps]) - np.asarray(b["xy_m"][:steps]), axis=1)
    return float(distances[-1]), float(distances.mean()), float(distances.max())


def mean(values):
    return float(np.mean(values)) if len(values) else None


def percentile(values, q):
    return float(np.quantile(values, q)) if len(values) else None


def bootstrap_mean_interval(values, samples, rng):
    """One resampling unit per focal scenario."""
    if samples == 0 or len(values) < 2:
        return None, None
    values = np.asarray(values, dtype=np.float64)
    estimates = np.empty(samples)
    # Avoid allocating a samples-by-full-dataset matrix.
    for i in range(samples):
        estimates[i] = rng.choice(values, size=len(values), replace=True).mean()
    return float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))
