#!/usr/bin/env python3
"""Audit probability assigned to independently best ADE/FDE modes in frozen AV2 forecasts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.compare_simpl_models import compare_case
from benchmark.evaluation.metrics import mode_errors
from benchmark.runner import file_hash, write_json


THRESHOLDS = (0.001, 0.01, 0.05, 0.15)


def describe(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    return dict(mean=float(values.mean()), **{
        f"p{q}": float(np.percentile(values, q)) for q in (10, 25, 50, 75, 90)})


def diagnose(probabilities, errors):
    """Use stable probability order for error ties; report material regret separately."""
    p, e = np.asarray(probabilities, dtype=float), np.asarray(errors, dtype=float)
    if p.shape != (6,) or e.shape != (6,) or not np.isfinite([p, e]).all():
        raise ValueError("Expected six finite probabilities and errors")
    if (p < 0).any() or (p > 1).any() or not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError("Scores must be normalized probabilities")
    if (np.diff(p) > 0).any():
        raise ValueError("Modes must be in descending probability order")
    best = int(np.argmin(e))
    return dict(best_probability=float(p[best]), top1_probability=float(p[0]),
                best_probability_rank=best + 1, best_error_m=float(e[best]),
                top1_error_m=float(e[0]), top1_regret_m=float(e[0] - e[best]),
                probability_weighted_error_m=float(p @ e),
                uniform_weighted_error_m=float(e.mean()),
                best_tie_count=int(np.isclose(e, e[best], rtol=0, atol=1e-9).sum()),
                mode_probabilities=p.tolist(), mode_errors_m=e.tolist())


def summarize(rows):
    n = len(rows)
    regrets = np.array([r["top1_regret_m"] for r in rows])
    out = dict(forecasts=n,
               best_probability=describe([r["best_probability"] for r in rows]),
               top1_probability=describe([r["top1_probability"] for r in rows]),
               top1_regret_m=describe(regrets),
               best_rank_counts={str(k): sum(r["best_probability_rank"] == k for r in rows)
                                 for k in range(1, 7)},
               tied_best_count=sum(r["best_tie_count"] > 1 for r in rows),
               mean_probability_weighted_error_m=float(np.mean([
                   r["probability_weighted_error_m"] for r in rows])),
               mean_uniform_weighted_error_m=float(np.mean([
                   r["uniform_weighted_error_m"] for r in rows])),
               thresholds={}, material_regret={})
    for t in THRESHOLDS:
        low = [r for r in rows if r["best_probability"] < t]
        recoverable = [r for r in rows if r["top1_error_m"] > 2 and r["best_error_m"] <= 2]
        # A hypothetical score filter retains scores >= t, always keeping top-1.
        lost_successes = sum(not any(p >= t and e <= 2 for p, e in zip(
            r["mode_probabilities"], r["mode_errors_m"])) for r in recoverable)
        out["thresholds"][str(t)] = dict(
            best_below_count=len(low), best_below_fraction=len(low)/n,
            uniform_random_mode_below_fraction=float(np.mean([
                np.mean(np.array(r["mode_probabilities"]) < t) for r in rows])),
            mean_top1_regret_when_best_below_m=float(np.mean([
                r["top1_regret_m"] for r in low])) if low else None,
            top1_over_2m_oracle_within_2m_count=len(recoverable),
            recoveries_lost_by_score_filter=lost_successes,
            recovered_fraction_lost=lost_successes/len(recoverable) if recoverable else None)
    for gap in (0.5, 2.0):
        selected = [r for r in rows if r["top1_regret_m"] >= gap]
        out["material_regret"][str(gap)] = dict(
            forecasts=len(selected), fraction=len(selected)/n,
            best_probability=describe([r["best_probability"] for r in selected]),
            best_below_1pct_fraction=float(np.mean([
                r["best_probability"] < .01 for r in selected])) if selected else None)
    return out


def plot(rows, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for model, color in (("autoware", "tab:blue"), ("original", "tab:orange")):
        selected = [r for r in rows if r["model"] == model and r["metric"] == "fde"
                    and r["horizon_s"] == 6 and r["moving_vehicle"]]
        p = np.sort([r["best_probability"] for r in selected])
        axes[0].step(np.maximum(p, 1e-12), np.arange(1, len(p)+1)/len(p),
                     where="post", label=model, color=color)
        counts = [np.mean([r["best_probability_rank"] == k for r in selected])
                  for k in range(1, 7)]
        offset = -.18 if model == "autoware" else .18
        axes[1].bar(np.arange(1, 7)+offset, counts, width=.36, label=model, color=color)
    axes[0].set(xscale="log", xlabel="Probability of best-FDE mode (log scale)",
                ylabel="Fraction at or below probability", ylim=(0, 1))
    for t in (.001, .01, .05, .15):
        axes[0].axvline(t, color="gray", alpha=.35, linestyle="--")
    axes[1].set(xlabel="Probability rank of best-FDE mode", ylabel="Fraction of scenarios",
                xticks=range(1, 7))
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle("AV2 moving focal vehicles: all six modes, 6-second horizon")
    fig.tight_layout()
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a new output directory")
    manifest_path = args.run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    definition = manifest["definition"]
    protocol = definition["config"]["protocol"]
    if protocol["forecast_steps"] != 60 or protocol["dt_s"] != .1:
        raise ValueError("Requires six-second AV2 forecasts at 0.1-second spacing")
    rows = []
    for i, sid in enumerate(definition["scenario_ids"], 1):
        reference, models, _ = compare_case(args.run_dir, sid, definition)
        for model, prediction in models.items():
            probabilities = [m["probability"] for m in prediction["modes"]]
            for horizon in (1, 3, 6):
                ade, fde = mode_errors(prediction["modes"], reference["xy_m"], horizon*10)
                for metric, errors in (("ade", ade), ("fde", fde)):
                    rows.append(dict(scenario_id=sid, target_track_id=reference["target_track_id"],
                                     moving_vehicle=reference["moving_vehicle"],
                                     object_type=reference["object_type"], model=model,
                                     metric=metric, horizon_s=horizon,
                                     **diagnose(probabilities, errors)))
        if i % 200 == 0:
            print(f"Verified {i}/{len(definition['scenario_ids'])} scenarios", flush=True)
    summaries = []
    for subset in ("all_focal_targets", "moving_vehicle_focal_targets"):
        for model in ("autoware", "original"):
            for horizon in (1, 3, 6):
                for metric in ("ade", "fde"):
                    selected = [r for r in rows if r["model"] == model
                                and r["horizon_s"] == horizon and r["metric"] == metric
                                and (subset == "all_focal_targets" or r["moving_vehicle"])]
                    summaries.append(dict(subset=subset, model=model, horizon_s=horizon,
                                          metric=metric, **summarize(selected)))
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "details.json", rows)
    write_json(args.output_dir / "summary.json", dict(
        run_dir=str(args.run_dir.resolve()), run_signature=manifest["signature"],
        manifest_sha256=file_hash(manifest_path), script_sha256=file_hash(Path(__file__)),
        comparison_helper_sha256=file_hash(Path(__file__).with_name("compare_simpl_models.py")),
        details_sha256=file_hash(args.output_dir / "details.json"),
        policy="Hash-verified frozen forecasts; all selected scenarios, no visual example selection; independent ADE/FDE minima",
        tie_policy="Stable probability order breaks equal-error ties; tie count and material error regret reported",
        interpretation="Oracle mode probability is a ranking diagnostic, not a calibration test; a single realized future need not be the most probable. The 2m success statistic is conventional miss recovery only for FDE.",
        summary=summaries))
    plot(rows, args.output_dir / "best_mode_probability.png")
    print(f"Saved {len(rows)} diagnostic rows to {args.output_dir}")


if __name__ == "__main__":
    main()
