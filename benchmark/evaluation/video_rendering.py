"""Animate frozen AV2 SIMPL/centerline forecasts in synchronized map panels."""
import argparse
import html
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, writers
from matplotlib.lines import Line2D

from ..runner import file_hash, write_json
from .rendering import (COLORS, CENTERLINE_COLOR, category_candidates, choose_cases,
                        load_case, plot_map, visible)


TRUTH_COLOR = "#17242A"


def frame_times(horizon, fps, speed, hold):
    """Include both endpoints exactly; speed controls simulated seconds per second."""
    count = math.ceil(horizon / speed * fps)
    times = np.minimum(np.arange(count + 1) * speed / fps, horizon)
    return np.concatenate([times, np.full(round(hold * fps), horizon)])


def interpolate_path(path, time_s, dt):
    times = np.arange(len(path)) * dt
    return np.array([np.interp(time_s, times, path[:, dimension]) for dimension in (0, 1)])


def forecast_paths(case, simpl_modes):
    paths = {}
    for model in ("simpl", "centerline"):
        prediction = case["predictions"][model]
        if prediction["status"] != "ok" or not prediction["modes"]:
            raise ValueError(f"Both forecasts must be available: {case['scenario_id']} ({model})")
        modes = prediction["modes"]
        if model == "centerline" or simpl_modes == "top1":
            modes = modes[:1]
        paths[model] = [np.vstack([np.zeros(2), np.asarray(mode["xy_m"][:case["steps"]])
                                  - case["origin"]]) for mode in modes]
    return paths


def create_scene(case, horizon, simpl_modes="all", dpi=100):
    """Return the figure and a deterministic animation update function."""
    paths = forecast_paths(case, simpl_modes)
    origin = case["origin"]
    history = np.array([[s["x"], s["y"]] if s else [np.nan, np.nan]
                        for s in case["target"]["states"]]) - origin
    truth = np.vstack([np.zeros(2), case["truth"] - origin])
    points = np.vstack([truth, history[np.isfinite(history).all(axis=1)],
                        *paths["simpl"], *paths["centerline"]])
    midpoint = (points.min(axis=0) + points.max(axis=0)) / 2
    half = max(12.0, float(np.ptp(points, axis=0).max()) / 2 + 6.0)
    bounds = (midpoint[0] - half, midpoint[0] + half, midpoint[1] - half, midpoint[1] + half)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9), dpi=dpi, facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.97, bottom=0.29, top=0.81, wspace=0.18)
    clock = fig.text(0.5, 0.865, "", ha="center", fontsize=13)
    fig.suptitle(f"AV2  |  Track {case['reference']['target_track_id']}  |  {horizon:g} s forecast",
                 y=0.975, fontsize=19, fontweight="bold")
    fig.text(0.5, 0.93, case["scenario_id"], ha="center", fontsize=10, color="#53616A")
    fig.text(0.5, 0.903,
             "Single forecast at observation cutoff; markers advance along saved paths",
             ha="center", fontsize=10, color="#53616A")
    animated = []
    for axis, model in zip(axes, ("simpl", "centerline")):
        plot_map(axis, case, bounds)
        for actor in case["observed"]["actors"]:
            state = actor["states"][-1]
            if actor["is_target"] or state is None:
                continue
            point = np.array([state["x"], state["y"]]) - origin
            if visible([point], bounds):
                axis.scatter(*point, color="#98A3AA", s=22 if actor["is_ego"] else 10,
                             marker="s" if actor["is_ego"] else "o", alpha=0.6, zorder=2)
        axis.plot(*history.T, color="#59656D", linestyle=":", linewidth=2, zorder=3)
        axis.plot(*truth.T, color=TRUTH_COLOR, linewidth=2.5, alpha=0.75, zorder=4)
        axis.scatter(*truth[-1], color=TRUTH_COLOR, marker="*", s=100, zorder=5)
        axis.scatter(0, 0, color=TRUTH_COLOR, marker="+", s=90, zorder=6)
        truth_dot, = axis.plot([], [], marker="o", color=TRUTH_COLOR,
                               markeredgecolor="white", markersize=10, linestyle="none", zorder=12)
        predicted_dots = []
        # Draw alternatives first so rank 1 remains visible at intersections.
        for i in reversed(range(len(paths[model]))):
            path = paths[model][i]
            color = COLORS[i % len(COLORS)] if model == "simpl" else CENTERLINE_COLOR
            axis.plot(*path.T, color=color, linestyle="-" if model == "simpl" else "--",
                      linewidth=2.5 if i == 0 else 1.4, alpha=0.95 if i == 0 else 0.7, zorder=7)
            dot, = axis.plot([], [], marker="s" if model == "centerline" else "o",
                             color=color, markeredgecolor="white", markersize=8 if i == 0 else 6,
                             linestyle="none", zorder=10)
            predicted_dots.append((dot, path))
        axis.set(xlim=bounds[:2], ylim=bounds[2:], xlabel="Relative map x (m)",
                 ylabel="Relative map y (m)")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=0.12)
        score = case["scores"][model]
        if model == "simpl":
            title = "SIMPL — all modes" if simpl_modes == "all" else "SIMPL — top probability mode"
            metrics = (f"Top-1 ADE / FDE: {score['ade'][0]:.2f} / {score['fde'][0]:.2f} m"
                       f"    |    minADE / minFDE: {min(score['ade']):.2f} / {min(score['fde']):.2f} m")
        else:
            title = "Centerline"
            metrics = f"ADE / FDE: {score['ade'][0]:.2f} / {score['fde'][0]:.2f} m"
        axis.set_title(title, fontsize=15, fontweight="bold", pad=12)
        center_x = 0.5 * (axis.get_position().x0 + axis.get_position().x1)
        fig.text(center_x, 0.19, metrics, ha="center", fontsize=9)
        error_text = fig.text(center_x, 0.161, "", ha="center", fontsize=10)
        animated.append((truth_dot, predicted_dots, error_text, paths[model][0]))
    handles = [Line2D([0], [0], color="#59656D", linestyle=":", label="Observed history"),
               Line2D([0], [0], color=TRUTH_COLOR, marker="o", label="Ground truth"),
               Line2D([0], [0], color=CENTERLINE_COLOR, linestyle="--", label="Centerline")]
    for i in range(len(paths["simpl"])):
        probability = case["predictions"]["simpl"]["modes"][i]["probability"]
        score_label = "<0.1%" if 0 < probability < 0.001 else f"{probability:.1%}"
        handles.append(Line2D([0], [0], color=COLORS[i % len(COLORS)],
                              label=f"SIMPL {i + 1} ({score_label})"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055),
               ncol=5, frameon=False, fontsize=9)
    diagnostic = case["predictions"]["centerline"].get("diagnostics", {})
    method = diagnostic.get("method", "unspecified")
    reason = diagnostic.get("fallback_reason")
    fig.text(0.5, 0.032, f"Centerline method: {method}" + (f" ({reason})" if reason else ""),
             ha="center", fontsize=9, color="#53616A")
    fig.text(0.5, 0.012,
             "Gray context actors are frozen at cutoff. Shared bounds and scale. "
             "minADE / minFDE use all saved SIMPL modes and are minimized independently.",
             ha="center", fontsize=9, color="#53616A")

    def update(time_s):
        true_point = interpolate_path(truth, time_s, case["dt_s"])
        clock.set_text(f"Future time: {time_s:.2f} / {horizon:g} s")
        for truth_dot, predicted_dots, error_text, top_path in animated:
            truth_dot.set_data([true_point[0]], [true_point[1]])
            for dot, path in predicted_dots:
                point = interpolate_path(path, time_s, case["dt_s"])
                dot.set_data([point[0]], [point[1]])
            error = np.linalg.norm(interpolate_path(top_path, time_s, case["dt_s"]) - true_point)
            error_text.set_text(f"Current top-1 position error: {error:.2f} m")
        return true_point

    update(0.0)
    return fig, update


def render_video(case, output, horizon, *, simpl_modes="all", fps=20, speed=1.0,
                 hold=1.0, dpi=100, overwrite=False):
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output}")
    if not writers.is_available("ffmpeg"):
        raise RuntimeError("ffmpeg is required for MP4 export; install it and put it on PATH")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.partial.mp4")
    if temporary.exists():
        raise FileExistsError(f"Temporary output already exists: {temporary}")
    fig, update = create_scene(case, horizon, simpl_modes, dpi)
    times = frame_times(horizon, fps, speed, hold)
    try:
        writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-crf", "20", "-pix_fmt", "yuv420p",
                                                                 "-movflags", "+faststart"],
                             metadata={"title": f"AV2 SIMPL vs centerline: {case['scenario_id']}"})
        with writer.saving(fig, str(temporary), dpi):
            for time_s in times:
                update(float(time_s))
                writer.grab_frame(facecolor="white")
        temporary.replace(output)
    finally:
        plt.close(fig)
        temporary.unlink(missing_ok=True)
    return {"scenario_id": case["scenario_id"], "target_track_id": case["reference"]["target_track_id"],
            "video": output.name, "video_sha256": file_hash(output), "frames": len(times),
            "duration_s": len(times) / fps, "travel_m": case["travel_m"], "scores": case["scores"]}


def video_gallery(output, entries):
    cards = []
    for entry in entries:
        video = html.escape(entry["video"], quote=True)
        sid = html.escape(entry["scenario_id"])
        cards.append(f'<article><h2>{sid}</h2><video controls preload="metadata" '
                     f'src="{video}"></video></article>')
    (output / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>AV2 comparison videos</title><style>'
        'body{font-family:system-ui;max-width:1600px;margin:30px auto;padding:0 20px}'
        'video{width:100%}h2{font-size:17px}article{margin:30px 0}</style>'
        '<h1>SIMPL vs Centerline</h1><p>Fixed forecasts animated against annotated futures. '
        'Selected diagnostic examples do not represent aggregate performance.</p>'
        + ''.join(cards) + '</html>', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scenario-id", action="append", help="Repeat to render specific scenarios")
    group.add_argument("--all", action="store_true", help="Render every eligible completed scenario")
    parser.add_argument("--limit", type=int, help="Maximum selected scenarios to render")
    parser.add_argument("--moving-only", action="store_true", help="Only moving vehicle focal tracks")
    parser.add_argument("--min-displacement-m", type=float, default=0)
    parser.add_argument("--horizon-s", type=float, default=6)
    parser.add_argument("--simpl-modes", choices=["all", "top1"], default="all")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--speed", type=float, default=1, help="Playback speed; 0.5 = half speed")
    parser.add_argument("--hold-s", type=float, default=1, help="Hold the last frame this many seconds")
    parser.add_argument("--dpi", type=int, default=100, help="100 produces 1600x900 video")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.fps <= 0 or args.dpi < 50 or not math.isfinite(args.speed) or args.speed <= 0
            or not math.isfinite(args.hold_s) or args.hold_s < 0
            or not math.isfinite(args.min_displacement_m) or args.min_displacement_m < 0
            or (args.limit is not None and args.limit <= 0)):
        parser.error("Require fps > 0, dpi >= 50, speed > 0, hold/displacement >= 0, limit > 0")
    manifest_path = args.run_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    definition = manifest["definition"]
    protocol = definition["config"]["protocol"]
    horizon = args.horizon_s
    steps = round(horizon / protocol["dt_s"]) if math.isfinite(horizon) else 0
    if (not 1 <= steps <= protocol["forecast_steps"]
            or not math.isclose(steps * protocol["dt_s"], horizon, abs_tol=1e-9)):
        parser.error("Horizon must be a supported future grid endpoint")
    scenario_ids = list(dict.fromkeys(args.scenario_id or definition["scenario_ids"]))
    if not set(scenario_ids) <= set(definition["scenario_ids"]):
        parser.error("Scenario ID is absent from the prediction run")
    cases, skipped = [], []
    for sid in scenario_ids:
        if not (args.run_dir / "scenarios" / sid / "completion.json").exists():
            skipped.append({"scenario_id": sid, "reason": "incomplete"})
            continue
        case = load_case(args.run_dir, sid, definition, horizon)
        if any(case["predictions"][model]["status"] != "ok" for model in ("simpl", "centerline")):
            skipped.append({"scenario_id": sid, "reason": "both_forecasts_required"})
        elif args.moving_only and not case["reference"]["moving_vehicle"]:
            skipped.append({"scenario_id": sid, "reason": "not_moving_vehicle"})
        elif case["travel_m"] < args.min_displacement_m:
            skipped.append({"scenario_id": sid, "reason": "displacement_below_minimum"})
        else:
            cases.append(case)
    if not cases:
        parser.error("No completed scenarios with both forecasts match the requested filters")
    selected, selection = (cases, []) if args.all or args.scenario_id else choose_cases(cases)
    if args.limit is not None:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.overwrite:
        targets = [args.output_dir / f"{case['scenario_id']}.mp4" for case in selected]
        targets += [args.output_dir / "index.html", args.output_dir / "video_manifest.json"]
        if any(path.exists() for path in targets):
            parser.error("Output files already exist; use a new directory or --overwrite")
    if not writers.is_available("ffmpeg"):
        parser.error("ffmpeg is required for MP4 export; install it and put it on PATH")
    entries = []
    for i, case in enumerate(selected, 1):
        output = args.output_dir / f"{case['scenario_id']}.mp4"
        print(f"[{i}/{len(selected)}] Rendering {output.name}", flush=True)
        entry = render_video(case, output, horizon, simpl_modes=args.simpl_modes, fps=args.fps,
                             speed=args.speed, hold=args.hold_s, dpi=args.dpi, overwrite=args.overwrite)
        entry["categories"] = list(category_candidates(case))
        entries.append(entry)
    video_gallery(args.output_dir, entries)
    write_json(args.output_dir / "video_manifest.json", {
        "run_dir": str(args.run_dir.resolve()), "run_signature": manifest["signature"],
        "run_manifest_sha256": file_hash(manifest_path),
        "renderer_sha256": file_hash(Path(__file__)),
        "shared_renderer_sha256": file_hash(Path(__file__).with_name("rendering.py")),
        "horizon_s": horizon, "simpl_modes": args.simpl_modes, "fps": args.fps,
        "speed": args.speed, "hold_s": args.hold_s, "dpi": args.dpi,
        "moving_only": args.moving_only, "min_displacement_m": args.min_displacement_m,
        "selection": selection, "skipped": skipped, "videos": entries,
        "forecast_policy": "fixed at observation cutoff; context actors frozen; linear display interpolation",
    })
    print(json.dumps({"videos": len(entries), "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
