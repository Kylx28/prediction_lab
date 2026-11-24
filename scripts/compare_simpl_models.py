#!/usr/bin/env python3
"""Score and visualize saved native SIMPL versus Autoware SIMPL forecasts."""
import argparse
import csv
import html
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D

from benchmark.runner import file_hash, validate_prediction, write_json
from benchmark.evaluation.metrics import mode_errors
from benchmark.evaluation.rendering import COLORS, load_case, plot_map
from benchmark.evaluation.scoring import read_scenario
from benchmark.evaluation.video_rendering import frame_times, interpolate_path

LABELS = {"autoware": "Autoware SIMPL", "original": "Original SIMPL"}


def compare_case(run, sid, definition):
    reference, predictions = read_scenario(run, sid, definition)
    directory = run / "scenarios" / sid
    completion = json.loads((directory / "completion.json").read_text())
    name = "prediction_simpl_autoware.json"
    if name not in completion["files"]:
        raise ValueError(f"Missing committed Autoware forecast: {sid}")
    autoware = json.loads((directory / name).read_text())["prediction"]
    validate_prediction(autoware, SimpleNamespace(
        scenario_id=sid, target_track_id=reference["target_track_id"],
        frame_id=reference["frame_id"], dt_s=0.1), definition["config"])
    models = {"original": predictions["simpl"], "autoware": autoware}
    scores = {}
    for model, prediction in models.items():
        if prediction["status"] != "ok" or len(prediction["modes"]) != 6:
            raise ValueError(f"Six usable modes required: {sid}/{model}")
        prediction["modes"] = sorted(prediction["modes"],
                                     key=lambda m: m["probability"], reverse=True)
        ade, fde = mode_errors(prediction["modes"], reference["xy_m"], 60)
        scores[model] = {"ade": ade.tolist(), "fde": fde.tolist()}
    return reference, models, scores


def metrics_row(sid, reference, model, scores):
    ade, fde = np.asarray(scores["ade"]), np.asarray(scores["fde"])
    return dict(scenario_id=sid, target_track_id=reference["target_track_id"],
                object_type=reference["object_type"], moving_vehicle=reference["moving_vehicle"],
                model=model, ade_m=float(ade[0]), fde_m=float(fde[0]),
                min_ade_m=float(ade.min()), min_fde_m=float(fde.min()),
                miss=bool(fde[0] > 2), min_miss=bool(fde.min() > 2))


def summarize(rows):
    result = []
    for subset in ("all_focal_targets", "moving_vehicle_focal_targets"):
        for model in LABELS:
            selected = [r for r in rows if r["model"] == model
                        and (subset == "all_focal_targets" or r["moving_vehicle"])]
            if not selected:
                continue
            top_misses = sum(r["miss"] for r in selected)
            recovered = sum(r["miss"] and not r["min_miss"] for r in selected)
            row = dict(subset=subset, model=model, horizon_s=6, paired=len(selected))
            for key in ("ade_m", "fde_m", "min_ade_m", "min_fde_m", "miss", "min_miss"):
                row[key] = float(np.mean([r[key] for r in selected]))
            row["top1_misses_recovered"] = recovered / top_misses if top_misses else None
            result.append(row)
    return result


def choose_examples(candidates):
    """Deterministic diagnostic examples; not an unbiased performance sample."""
    definitions = [
        ("turning", lambda c: 25 <= c["turn_deg"] <= 140
         and c["initial_displacement_m"] >= 2 and c["final_displacement_m"] >= 2,
         lambda c: c["turn_deg"]),
        ("original_alternate_recovers", lambda c: c["scores"]["original"]["fde"][0] > 2
         and min(c["scores"]["original"]["fde"]) <= 2,
         lambda c: c["scores"]["original"]["fde"][0] - min(c["scores"]["original"]["fde"])),
        ("original_better", lambda c: True,
         lambda c: c["scores"]["autoware"]["fde"][0] - c["scores"]["original"]["fde"][0]),
        ("autoware_better", lambda c: True,
         lambda c: c["scores"]["original"]["fde"][0] - c["scores"]["autoware"]["fde"][0]),
        ("straight", lambda c: c["turn_deg"] <= 12, lambda c: c["travel_m"]),
    ]
    selected = []
    used = set()
    for category, eligible, rank in definitions:
        options = [c for c in candidates if c["scenario_id"] not in used and eligible(c)]
        if options:
            chosen = sorted(options, key=lambda c: (-rank(c), c["scenario_id"]))[0]
            selected.append((category, chosen))
            used.add(chosen["scenario_id"])
    return selected


def scene(case, category):
    origin = case["origin"]
    history = np.array([[s["x"], s["y"]] if s else [np.nan, np.nan]
                        for s in case["target"]["states"]]) - origin
    truth = np.vstack([np.zeros(2), case["truth"] - origin])
    paths = {model: [np.vstack([np.zeros(2), np.asarray(m["xy_m"][:60]) - origin])
                     for m in case["models"][model]["modes"]] for model in LABELS}
    points = np.vstack([truth, history[np.isfinite(history).all(axis=1)],
                        *paths["original"], *paths["autoware"]])
    mid = (points.min(axis=0) + points.max(axis=0)) / 2
    half = max(12, np.ptp(points, axis=0).max() / 2 + 5)
    bounds = (mid[0]-half, mid[0]+half, mid[1]-half, mid[1]+half)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=100)
    fig.subplots_adjust(left=.06, right=.97, top=.82, bottom=.30, wspace=.15)
    fig.suptitle(f"SIMPL comparison | 6 s | {category.replace('_', ' ')}", y=.975,
                 fontsize=19, fontweight="bold")
    fig.text(.5, .933, f"Scenario {case['scenario_id']} | Track {case['reference']['target_track_id']}",
             ha="center", fontsize=10)
    fig.text(.5, .903, "All 6 modes, ranked independently by probability in each panel", ha="center")
    clock = fig.text(.5, .865, "", ha="center", fontsize=12)
    moving = []
    for axis, model in zip(axes, LABELS):
        plot_map(axis, case, bounds)
        for actor in case["observed"]["actors"]:
            state = actor["states"][-1]
            if state and not actor["is_target"]:
                axis.scatter(state["x"]-origin[0], state["y"]-origin[1], s=8,
                             color="#9AA4AA", alpha=.6, zorder=2)
        axis.plot(*history.T, color="#65727A", linestyle=":", linewidth=2)
        axis.plot(*truth.T, color="#17242A", linewidth=2.5, zorder=3)
        axis.scatter(*truth[-1], color="#17242A", marker="*", s=90, zorder=5)
        truth_dot, = axis.plot([], [], "o", color="#17242A", markersize=9, zorder=12)
        dots = []
        for i in reversed(range(6)):
            path = paths[model][i]
            axis.plot(*path.T, color=COLORS[i], linewidth=2.5 if i == 0 else 1.5, alpha=.9)
            axis.scatter(*path[-1], color=COLORS[i], s=22, marker="x", zorder=7)
            dot, = axis.plot([], [], "o", color=COLORS[i], markersize=7, zorder=10)
            dots.append((dot, path))
        axis.set(xlim=bounds[:2], ylim=bounds[2:], xlabel="Relative map x (m)",
                 ylabel="Relative map y (m)")
        axis.set_aspect("equal")
        axis.grid(alpha=.12)
        axis.set_title(LABELS[model], fontsize=16, fontweight="bold", pad=12)
        center = (axis.get_position().x0 + axis.get_position().x1)/2
        score = case["scores"][model]
        fig.text(center, .225, f"Top-1 ADE/FDE: {score['ade'][0]:.2f}/{score['fde'][0]:.2f} m"
                 f" | minADE/minFDE: {min(score['ade']):.2f}/{min(score['fde']):.2f} m",
                 ha="center", fontsize=10)
        handles = []
        for i, mode in enumerate(case["models"][model]["modes"]):
            p = mode["probability"]
            label = "<0.1%" if 0 < p < .001 else f"{p:.1%}"
            handles.append(Line2D([0], [0], color=COLORS[i], label=f"Rank {i+1}: {label}"))
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(center, .16),
                   ncol=3, frameon=False, fontsize=10)
        moving.append((truth_dot, dots))
    common = [Line2D([0],[0],color="#65727A",linestyle=":",label="Observed history"),
              Line2D([0],[0],color="#17242A",label="Ground truth")]
    fig.legend(handles=common, loc="center", bbox_to_anchor=(.5,.075), ncol=2, frameon=False)
    fig.text(.5,.038,"One frozen forecast at cutoff; context actors are frozen. Rank colors do not match intent across models.",
             ha="center",fontsize=9)
    fig.text(.5,.015,"Original: native 50-state input (48 encoder slots). Autoware: 8 states. Independent minADE/minFDE over all modes.",
             ha="center",fontsize=9)

    def update(t):
        clock.set_text(f"Future time: {t:.2f} / 6.00 s")
        point = interpolate_path(truth, t, .1)
        for truth_dot, dots in moving:
            truth_dot.set_data([point[0]], [point[1]])
            for dot, path in dots:
                p = interpolate_path(path,t,.1)
                dot.set_data([p[0]],[p[1]])
    update(0)
    return fig, update


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a new output directory to preserve existing results")
    manifest_path = args.run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    definition = manifest["definition"]
    if definition["config"]["protocol"]["forecast_steps"] != 60 or definition["config"]["protocol"]["dt_s"] != .1:
        raise ValueError("This comparison requires the standard 60-step AV2 evaluation grid")
    if definition["predictors"]["simpl"]["variant"] != "simpl_original_av2":
        raise ValueError("A native original-model run with preserved Autoware forecasts is required")
    rows, candidates = [], []
    for i, sid in enumerate(definition["scenario_ids"], 1):
        reference, models, scores = compare_case(args.run_dir, sid, definition)
        for model in LABELS:
            rows.append(metrics_row(sid, reference, model, scores[model]))
        if reference["moving_vehicle"]:
            # Only retain selection metadata; large map inputs are loaded for selected cases later.
            obs = json.loads((args.run_dir / "scenarios" / sid / "input.json").read_text())
            target = next(a for a in obs["actors"] if a["is_target"])
            state = target["states"][-1]
            future = np.vstack([[state["x"],state["y"]], reference["xy_m"]])
            travel = float(np.linalg.norm(future[-1]-future[0]))
            a,b = future[10]-future[0], future[-1]-future[-11]
            turn = float(abs(np.degrees(np.arctan2(a[0]*b[1]-a[1]*b[0],np.dot(a,b)))))
            if travel >= 15:
                candidates.append(dict(scenario_id=sid, travel_m=travel, turn_deg=turn, scores=scores,
                                       initial_displacement_m=float(np.linalg.norm(a)),
                                       final_displacement_m=float(np.linalg.norm(b))))
        if i % 100 == 0:
            print(f"Verified and scored {i}/{len(definition['scenario_ids'])}", flush=True)
    selected = choose_examples(candidates)
    args.output_dir.mkdir(parents=True)
    summary = summarize(rows)
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "forecast_metrics.csv", rows)
    videos = []
    for category, candidate in selected:
        sid = candidate["scenario_id"]
        case = load_case(args.run_dir, sid, definition, 6)
        _, case["models"], case["scores"] = compare_case(args.run_dir, sid, definition)
        fig, update = scene(case, category)
        name = f"{category}_{sid}"
        update(6)
        fig.savefig(args.output_dir / f"{name}.png", dpi=100)
        update(0)
        print(f"Rendering {name}", flush=True)
        writer = FFMpegWriter(fps=15, codec="libx264", extra_args=["-crf","20","-pix_fmt","yuv420p","-movflags","+faststart"])
        output = args.output_dir / f"{name}.mp4"
        times = frame_times(6,15,.5,1)
        with writer.saving(fig,str(output),100):
            for t in times:
                update(float(t))
                writer.grab_frame(facecolor="white")
        plt.close(fig)
        videos.append(dict(category=category, scenario_id=sid,
                           target_track_id=case["reference"]["target_track_id"],
                           travel_m=case["travel_m"], turn_deg=case["turn_deg"],
                           scores=case["scores"], video=output.name, preview=f"{name}.png",
                           sha256=file_hash(output), frames=len(times), fps=15))
    write_json(args.output_dir / "comparison.json", dict(
        run=str(args.run_dir.resolve()), run_signature=manifest["signature"],
        manifest_sha256=file_hash(manifest_path), script_sha256=file_hash(Path(__file__)),
        horizon_s=6, scenarios=len(definition["scenario_ids"]), modes_per_model=6,
        source_policy="reuse hash-verified saved forecasts; no new inference",
        metric_policy="top probability mode; independent minima over all six modes; miss FDE > 2m",
        selection_policy="diagnostic selections using future labels; moving vehicles with >=15m net future displacement",
        summary=summary, videos=videos))
    cards = "".join(f'<article><h2>{html.escape(v["category"].replace("_"," "))}</h2>'
                    f'<p>Track {html.escape(str(v["target_track_id"]))} | {v["travel_m"]:.1f} m displacement</p>'
                    f'<video controls preload="metadata" poster="{v["preview"]}" src="{v["video"]}"></video></article>'
                    for v in videos)
    (args.output_dir / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Autoware vs Original SIMPL</title>'
        '<style>body{font-family:system-ui;max-width:1600px;margin:30px auto;padding:0 20px}video{width:100%}article{margin:35px 0}</style>'
        '<h1>Autoware SIMPL vs Original SIMPL — 6 seconds, all six modes</h1>'
        '<p>Left: Autoware. Right: original, native history and preprocessing. Frozen forecasts at the same cutoff. '
        'Half-speed playback. Selected diagnostic examples do not represent aggregate performance.</p>'+cards+'</html>',encoding="utf-8")
    print(json.dumps(dict(summary=summary, videos=len(videos),output=str(args.output_dir)),indent=2))


if __name__ == "__main__":
    main()
