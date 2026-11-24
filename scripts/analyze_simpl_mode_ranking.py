#!/usr/bin/env python3
"""Measure probability-rank agreement with six-second oracle ADE/FDE ranks."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.compare_simpl_models import compare_case
from benchmark.runner import file_hash, write_json


def rank_agreement(errors):
    """Errors enter in descending probability order; stable ties favor that order."""
    values = np.asarray(errors, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("Six finite mode errors are required")
    oracle = np.argsort(values, kind="stable")
    tied_best = np.isclose(values, values.min(), rtol=0, atol=1e-9)
    return {
        "best_probability_rank": int(oracle[0]) + 1,
        "best_in_top1": bool(oracle[0] == 0),
        "best_in_top2": bool(oracle[0] < 2),
        "both_top2_are_oracle_top2": set(oracle[:2]) == {0, 1},
        "top2_match_oracle_in_order": list(oracle[:2]) == [0, 1],
        "best_in_top2_tie_aware": bool(tied_best[:2].any()),
        "tied_best": bool(tied_best.sum() > 1),
        "top2_error_regret_m": float(values[:2].min() - values.min()),
    }


def aggregate(details):
    summaries = []
    for subset in ("all_focal_targets", "moving_vehicle_focal_targets"):
        for model in ("autoware", "original"):
            for metric in ("ade", "fde"):
                rows = [r for r in details if r["model"] == model and r["metric"] == metric
                        and (subset == "all_focal_targets" or r["moving_vehicle"])]
                if not rows:
                    continue
                n = len(rows)
                row = dict(subset=subset, model=model, metric=metric, forecasts=n,
                           best_mode_rank_counts={str(rank): sum(r["best_probability_rank"] == rank
                                                                for r in rows)
                                                  for rank in range(1, 7)})
                for key in ("best_in_top1", "best_in_top2", "both_top2_are_oracle_top2",
                            "top2_match_oracle_in_order", "best_in_top2_tie_aware", "tied_best"):
                    count = sum(r[key] for r in rows)
                    row[key] = dict(count=count, fraction=count/n)
                row["mean_top2_error_regret_m"] = float(np.mean([r["top2_error_regret_m"]
                                                                 for r in rows]))
                summaries.append(row)
    return summaries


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
        raise ValueError("Requires the standard six-second AV2 grid")
    details = []
    for i, sid in enumerate(definition["scenario_ids"], 1):
        reference, _, scores = compare_case(args.run_dir, sid, definition)
        for model, errors in scores.items():
            for metric in ("ade", "fde"):
                details.append(dict(scenario_id=sid, target_track_id=reference["target_track_id"],
                                    moving_vehicle=reference["moving_vehicle"],
                                    object_type=reference["object_type"], model=model, metric=metric,
                                    mode_errors_m=errors[metric], **rank_agreement(errors[metric])))
        if i % 200 == 0:
            print(f"Verified and ranked {i}/{len(definition['scenario_ids'])}", flush=True)
    summary = aggregate(details)
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "details.json", details)
    write_json(args.output_dir / "summary.json", dict(
        run_dir=str(args.run_dir.resolve()), run_signature=manifest["signature"],
        manifest_sha256=file_hash(manifest_path), script_sha256=file_hash(Path(__file__)),
        comparison_helper_sha256=file_hash(Path(__file__).with_name("compare_simpl_models.py")),
        details_sha256=file_hash(args.output_dir / "details.json"), horizon_s=6,
        definition="Compare probability order against independent ADE/FDE error order across all six modes",
        tie_policy="Stable error sort favors probability rank on exact ties; also report any best within 1e-9m",
        summary=summary))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
