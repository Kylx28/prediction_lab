"""Render annotated forecasts from frozen AV2 benchmark runs."""
import argparse
import html
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from ..adapters import aligned_edges, clean_points
from ..runner import ROOT, file_hash, write_json
from .metrics import mode_errors
from .scoring import read_scenario

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#B58B00", "#28A8B3"]
CENTERLINE_COLOR = "#7047A3"
CATEGORY_LABELS = {
    "straight": "Straight driving", "turn": "Turning",
    "stationary": "Stationary vehicle", "stopping": "Vehicle slowing to a stop",
    "pedestrian": "Pedestrian", "mode_recovery": "Alternate mode recovers a top-1 miss",
    "centerline_fallback": "Centerline falls back to constant velocity",
    "centerline_better": "Centerline has lower endpoint error",
    "simpl_better": "SIMPL top mode has lower endpoint error",
    "large_error": "Large forecast error",
}


def load_case(run, scenario_id, definition, horizon):
    reference, predictions = read_scenario(run, scenario_id, definition)
    directory = run / "scenarios" / scenario_id
    if not (directory / "completion.json").exists():
        return None
    observed = json.loads((directory / "input.json").read_text())
    adapted = json.loads((directory / "adapted_input.json").read_text())
    target = next(actor for actor in observed["actors"] if actor["is_target"])
    current = target["states"][-1]
    origin = np.array([current["x"], current["y"]])
    dt = definition["config"]["protocol"]["dt_s"]
    steps = round(horizon / dt)
    truth = np.asarray(reference["xy_m"][:steps], dtype=float)
    future = np.vstack([origin, truth])
    span = min(max(1, round(1 / dt)), steps)
    initial = future[span] - future[0]
    final = future[-1] - future[-1 - span]
    initial_speed = np.linalg.norm(initial) / (span * dt)
    final_speed = np.linalg.norm(final) / (span * dt)
    turn = 0.0
    if np.linalg.norm(initial) > 0.2 and np.linalg.norm(final) > 0.2:
        turn = abs(math.atan2(initial[0] * final[1] - initial[1] * final[0],
                              float(np.dot(initial, final))))
    travel = float(np.linalg.norm(truth[-1] - origin))
    scores = {}
    for model, prediction in predictions.items():
        if prediction["status"] == "ok":
            ades, fdes = mode_errors(prediction["modes"], reference["xy_m"], steps)
            scores[model] = {"ade": ades.tolist(), "fde": fdes.tolist()}
    threshold = definition["config"]["protocol"]["miss_threshold_m"]
    recovering = None
    if "simpl" in scores:
        errors = scores["simpl"]["fde"]
        if errors[0] > threshold:
            recovering = next((i + 1 for i, error in enumerate(errors)
                               if error <= threshold), None)
    return {
        "scenario_id": scenario_id, "reference": reference, "predictions": predictions,
        "observed": observed, "adapted": adapted, "target": target,
        "origin": origin, "truth": truth, "steps": steps, "dt_s": dt, "scores": scores,
        "travel_m": travel, "turn_deg": math.degrees(turn),
        "initial_speed_mps": float(initial_speed), "final_speed_mps": float(final_speed),
        "recovery_rank": recovering, "miss_threshold_m": threshold,
    }


def category_candidates(case):
    scores = case["scores"]
    vehicle = case["reference"]["object_type"] in {"vehicle", "bus"}
    moving = case["reference"]["moving_vehicle"]
    travel, turn = case["travel_m"], case["turn_deg"]
    result = {}
    if vehicle and moving and travel >= 10 and turn <= 12:
        result["straight"] = travel
    if vehicle and moving and travel >= 5 and turn >= 25:
        result["turn"] = turn
    if vehicle and not moving and travel < 2:
        result["stationary"] = -travel
    if (vehicle and moving and case["initial_speed_mps"] >= 1
            and case["final_speed_mps"] < 1
            and case["final_speed_mps"] < 0.5 * case["initial_speed_mps"]):
        result["stopping"] = case["initial_speed_mps"] - case["final_speed_mps"]
    if case["reference"]["object_type"] == "pedestrian":
        result["pedestrian"] = travel
    if case["recovery_rank"]:
        errors = scores["simpl"]["fde"]
        result["mode_recovery"] = errors[0] - min(errors)
    if "centerline" in scores:
        diagnostic = case["predictions"]["centerline"].get("diagnostics", {})
        if diagnostic.get("fallback_reason") in {"internal_cv_fallback", "no_lane_association",
                                                  "no_lane_map"}:
            result["centerline_fallback"] = scores["centerline"]["fde"][0]
    if "centerline" in scores and "simpl" in scores:
        difference = scores["centerline"]["fde"][0] - scores["simpl"]["fde"][0]
        if difference >= 1:
            result["simpl_better"] = difference
        elif difference <= -1:
            result["centerline_better"] = -difference
    if scores:
        result["large_error"] = max(values["fde"][0] for values in scores.values())
    return result


def choose_cases(cases):
    selected = {}
    selection = []
    # Prioritize scarce/diagnostic categories, then broad motion examples.
    priority = ["mode_recovery", "centerline_fallback", "pedestrian", "stopping",
                "stationary", "turn", "straight", "centerline_better", "simpl_better", "large_error"]
    for category in priority:
        candidates = [(category_candidates(case)[category], case)
                      for case in cases if category in category_candidates(case)]
        candidates.sort(key=lambda item: (-item[0], item[1]["scenario_id"]))
        if not candidates:
            selection.append({"category": category, "status": "not_present_in_run"})
            continue
        unused = [item for item in candidates if item[1]["scenario_id"] not in selected]
        _, chosen = (unused or candidates)[0]
        sid = chosen["scenario_id"]
        selected.setdefault(sid, chosen)
        selection.append({"category": category, "status": "selected", "scenario_id": sid})
    return list(selected.values()), selection


def visible(points, bounds):
    points = np.asarray(points)
    if len(points) == 0:
        return False
    return (points[:, 0].max() >= bounds[0] and points[:, 0].min() <= bounds[1]
            and points[:, 1].max() >= bounds[2] and points[:, 1].min() <= bounds[3])


def plot_map(axis, case, bounds):
    origin = case["origin"]
    boundaries, centers, crossings = [], [], []
    for lane in case["observed"]["map_geometry"]["lane_segments"].values():
        for field in ("left_lane_boundary", "right_lane_boundary"):
            points = np.array([[p["x"], p["y"]] for p in lane[field]]) - origin
            if visible(points, bounds):
                boundaries.append(points)
        points = np.array([[p["x"], p["y"]] for p in lane.get("centerline", [])]).reshape(-1, 2) - origin
        if visible(points, bounds):
            centers.append(points)
    for crossing in case["observed"]["map_geometry"]["pedestrian_crossings"].values():
        a, b = aligned_edges(clean_points(crossing["edge1"]), clean_points(crossing["edge2"]))
        if len(a) >= 2 and len(b) >= 2:
            polygon = np.asarray([p[:2] for p in a + list(reversed(b))]) - origin
            if visible(polygon, bounds):
                crossings.append(polygon)
    axis.add_collection(LineCollection(boundaries, colors="#C2C9CE", linewidths=0.75, zorder=1))
    axis.add_collection(LineCollection(centers, colors="#D5DBDE", linewidths=0.65,
                                       linestyles="dotted", zorder=1))
    axis.add_collection(PolyCollection(crossings, facecolors="#E6E0CF",
                                       edgecolors="#CEC6AF", linewidths=0.6, alpha=0.6, zorder=1))


def render_case(case, output, horizon, categories, dpi):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    origin = case["origin"]
    steps = case["steps"]
    scores = case["scores"]
    paths = {}
    all_points = [case["truth"] - origin]
    history = np.array([[s["x"], s["y"]] if s else [np.nan, np.nan]
                        for s in case["target"]["states"]]) - origin
    all_points.append(history[np.isfinite(history).all(axis=1)])
    for model, prediction in case["predictions"].items():
        if prediction["status"] == "ok":
            paths[model] = [np.vstack([origin, np.asarray(mode["xy_m"][:steps])]) - origin
                            for mode in prediction["modes"]]
            all_points.extend(paths[model])
    points = np.vstack(all_points)
    minimum, maximum = points.min(axis=0), points.max(axis=0)
    midpoint = (minimum + maximum) / 2
    half = max(12.0, float(np.max(maximum - minimum)) / 2 + 6)
    bounds = (midpoint[0] - half, midpoint[0] + half, midpoint[1] - half, midpoint[1] + half)

    fig = plt.figure(figsize=(15, 8.6), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.65, 1], height_ratios=[1, 1.05],
                           left=0.055, right=0.97, top=0.85, bottom=0.14, wspace=0.22, hspace=0.42)
    spatial = fig.add_subplot(grid[:, 0])
    error_axis = fig.add_subplot(grid[0, 1])
    table_axis = fig.add_subplot(grid[1, 1])
    plot_map(spatial, case, bounds)
    for actor in case["observed"]["actors"]:
        if actor["is_target"]:
            continue
        state = actor["states"][-1]
        if state is None:
            continue
        point = np.array([state["x"], state["y"]]) - origin
        if not visible([point], bounds):
            continue
        trail = np.array([[s["x"], s["y"]] if s else [np.nan, np.nan]
                          for s in actor["states"]]) - origin
        spatial.plot(*trail.T, color="#B9C1C6", linewidth=0.65, alpha=0.55, zorder=2)
        spatial.scatter(*point, color="#859198", s=16 if not actor["is_ego"] else 45,
                        marker="o" if not actor["is_ego"] else "s", zorder=3)
        if actor["is_ego"]:
            spatial.annotate("Ego", point, xytext=(4, 5), textcoords="offset points",
                             color="#53616A", fontsize=8)
    spatial.plot(*history.T, color="#59656D", linewidth=2, linestyle=":", zorder=6)
    truth = np.vstack([np.zeros(2), case["truth"] - origin])
    spatial.plot(*truth.T, color="#17242A", linewidth=3, zorder=8)
    spatial.scatter(*truth[-1], marker="*", color="#17242A", edgecolors="white", s=150, zorder=12)
    times = np.arange(1, steps + 1) * case["dt_s"]
    for i in reversed(range(len(paths.get("simpl", [])))):
        path = paths["simpl"][i]
        color = COLORS[i % len(COLORS)]
        spatial.plot(*path.T, color=color, linewidth=2.5 if i == 0 else 1.65,
                     alpha=0.9, zorder=7 if i == 0 else 5)
        spatial.scatter(*path[-1], facecolors="none", edgecolors=color, s=55, linewidths=1.5, zorder=10)
        errors = np.linalg.norm(np.asarray(case["predictions"]["simpl"]["modes"][i]["xy_m"][:steps])
                                - case["truth"], axis=1)
        error_axis.plot(times, errors, color=color, linewidth=2 if i == 0 else 1.3, alpha=0.9)
    if "centerline" in paths:
        spatial.plot(*paths["centerline"][0].T, color=CENTERLINE_COLOR,
                     linestyle="--", linewidth=2.5, zorder=7)
        spatial.scatter(*paths["centerline"][0][-1], marker="s", facecolors="none",
                        edgecolors=CENTERLINE_COLOR, s=65, zorder=11)
        errors = np.linalg.norm(
            np.asarray(case["predictions"]["centerline"]["modes"][0]["xy_m"][:steps])
            - case["truth"], axis=1)
        error_axis.plot(times, errors, color=CENTERLINE_COLOR, linewidth=2, linestyle="--")
    spatial.scatter(0, 0, color="#17242A", marker="+", s=130, zorder=15)
    spatial.set(xlim=bounds[:2], ylim=bounds[2:], xlabel="Map x relative to focal start (m)",
                ylabel="Map y relative to focal start (m)")
    spatial.set_aspect("equal", adjustable="box")
    spatial.grid(alpha=0.12)
    spatial.set_title("Map and trajectories", loc="left", fontweight="bold")
    error_axis.axhline(case["miss_threshold_m"], color="#919BA2", linewidth=1, linestyle=":")
    error_axis.set(xlim=(0, horizon), xlabel="Future time (s)", ylabel="Position error (m)")
    error_axis.grid(alpha=0.15)
    error_axis.set_title("Error against annotated future", loc="left", fontweight="bold")

    table_axis.axis("off")
    rows = []
    row_colors = []
    if "centerline" in scores:
        rows.append(["Centerline", "100%", f"{scores['centerline']['ade'][0]:.2f}",
                     f"{scores['centerline']['fde'][0]:.2f}"])
        row_colors.append(CENTERLINE_COLOR)
    if "simpl" in scores:
        best = int(np.argmin(scores["simpl"]["fde"]))
        for i, mode in enumerate(case["predictions"]["simpl"]["modes"]):
            name = f"SIMPL {i + 1}"
            if i == best:
                name += " *"
            probability = mode["probability"]
            score_label = "<0.1%" if 0 < probability < 0.001 else f"{probability:.1%}"
            rows.append([name, score_label, f"{scores['simpl']['ade'][i]:.2f}",
                         f"{scores['simpl']['fde'][i]:.2f}"])
            row_colors.append(COLORS[i % len(COLORS)])
    table = table_axis.table(cellText=rows, colLabels=["Forecast", "Score", "ADE (m)", "FDE (m)"],
                             cellLoc="left", colLoc="left", bbox=[0, 0.22, 1, 0.77],
                             colWidths=[0.34, 0.22, 0.22, 0.22])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#E0E5E8")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_facecolor("#EDF1F3")
            cell.set_text_props(weight="bold")
        elif column == 0:
            cell.set_text_props(color=row_colors[row - 1], weight="bold")
    status = case["predictions"]["centerline"].get("diagnostics", {})
    method = status.get("method", case["predictions"]["centerline"]["status"])
    reason = status.get("fallback_reason", "")
    caption = f"Centerline method: {method}" + (f" ({reason})" if reason else "")
    if case["recovery_rank"]:
        caption += f"\nFirst miss recovery at SIMPL rank {case['recovery_rank']}."
    caption += f"\n* Lowest SIMPL endpoint error. Dotted line marks {case['miss_threshold_m']:g} m."
    table_axis.text(0, 0.14, caption, transform=table_axis.transAxes, fontsize=9,
                    color="#53616A", va="top")

    kind = case["reference"]["object_type"].replace("_", " ").title()
    fig.suptitle(f"AV2  |  {kind} track {case['reference']['target_track_id']}  |  {horizon:g} s forecast",
                 x=0.055, y=0.975, ha="left", fontsize=19, fontweight="bold")
    fig.text(0.055, 0.927, case["scenario_id"], fontsize=10, color="#53616A")
    category_text = " · ".join(CATEGORY_LABELS.get(category, category) for category in categories)
    fig.text(0.055, 0.893, category_text, fontsize=10, color="#53616A")
    legend = [Line2D([0], [0], color="#59656D", linestyle=":", linewidth=2, label="Observed focal history"),
              Line2D([0], [0], color="#17242A", marker="*", linewidth=2.5, label="Annotated future"),
              Line2D([0], [0], color=CENTERLINE_COLOR, linestyle="--", linewidth=2.5, label="Centerline prediction")]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.055, 0.025),
               frameon=False, ncol=3, fontsize=10)
    fig.text(0.055, 0.015,
             f"Observed at 10 Hz. Focal future displacement {case['travel_m']:.1f} m. "
             "All available SIMPL modes are shown; colors match the error plot and table.",
             fontsize=9, color="#53616A")
    fig.savefig(output, dpi=dpi, facecolor="white")
    plt.close(fig)


def gallery(output, entries, missing, horizon):
    cards = []
    for entry in entries:
        labels = " · ".join(CATEGORY_LABELS.get(c, c) for c in entry["categories"])
        image = html.escape(entry["image"], quote=True)
        sid = html.escape(entry["scenario_id"])
        cards.append(f'<article><h2>{html.escape(labels)}</h2><p>{sid}</p>'
                     f'<a href="{image}"><img src="{image}" alt="Forecast comparison for {sid}" loading="lazy"></a>'
                     '</article>')
    unavailable = ", ".join(CATEGORY_LABELS[item["category"]] for item in missing)
    note = f"<p>Categories absent from this run: {html.escape(unavailable)}.</p>" if unavailable else ""
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AV2 prediction comparisons</title>
<style>
body{{font-family:system-ui,sans-serif;margin:32px auto;max-width:1450px;padding:0 20px;background:#f4f6f7;color:#17242a}}
h1{{font-size:28px}}h2{{font-size:18px;margin:0 0 8px}}p{{color:#53616a;line-height:1.5}}
article{{background:white;padding:20px;margin:24px 0;border:1px solid #dce2e5;border-radius:8px}}
img{{width:100%;height:auto;display:block}}a{{color:inherit}}
</style>
<h1>AV2 prediction comparisons</h1>
<p>{len(entries)} selected scenarios at {horizon:g} s. Click a figure for full resolution.
These examples are selected for diagnosis and do not represent aggregate performance.</p>
{note}{''.join(cards)}
</html>"""
    (output / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scenario-id", action="append")
    group.add_argument("--all", action="store_true")
    parser.add_argument("--horizon-s", type=float, default=6)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "run_manifest.json").read_text())
    definition = manifest["definition"]
    protocol = definition["config"]["protocol"]
    horizon = args.horizon_s
    steps = round(horizon / protocol["dt_s"]) if math.isfinite(horizon) else 0
    if (not 1 <= steps <= protocol["forecast_steps"]
            or not math.isclose(steps * protocol["dt_s"], horizon, abs_tol=1e-9)):
        parser.error("Horizon must be a supported future grid endpoint")
    if args.dpi < 50:
        parser.error("--dpi must be at least 50")
    scenario_ids = args.scenario_id or definition["scenario_ids"]
    if not set(scenario_ids) <= set(definition["scenario_ids"]):
        parser.error("Scenario ID is absent from the prediction run")
    cases = [case for sid in scenario_ids
             if (case := load_case(args.run_dir, sid, definition, horizon)) is not None]
    if not cases:
        parser.error("No completed scenarios available")
    if args.all or args.scenario_id:
        selected = cases
        selection = [{"category": category, "status": "selected", "scenario_id": case["scenario_id"]}
                     for case in cases for category in category_candidates(case)]
    else:
        selected, selection = choose_cases(cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for case in selected:
        sid = case["scenario_id"]
        categories = [item["category"] for item in selection
                      if item.get("scenario_id") == sid]
        filename = f"{sid}_{horizon:g}s.png"
        render_case(case, args.output_dir / filename, horizon, categories, args.dpi)
        entries.append({
            "scenario_id": sid, "target_track_id": case["reference"]["target_track_id"],
            "object_type": case["reference"]["object_type"], "image": filename,
            "categories": categories, "image_sha256": file_hash(args.output_dir / filename),
            "future_displacement_m": case["travel_m"],
            "future_turn_deg": case["turn_deg"], "recovery_rank": case["recovery_rank"],
            "metrics": case["scores"],
        })
    missing = [item for item in selection if item["status"] != "selected"]
    gallery(args.output_dir, entries, missing, horizon)
    write_json(args.output_dir / "selection.json", {
        "run_manifest_sha256": file_hash(args.run_dir / "run_manifest.json"),
        "renderer_sha256": file_hash(Path(__file__)), "horizon_s": horizon,
        "selection_rules": "diagnostic categories; unique scenarios preferred; ties by scenario ID",
        "selection": selection, "figures": entries,
    })
    print(json.dumps({"figures": len(entries), "output_dir": str(args.output_dir.resolve()),
                      "absent_categories": [item["category"] for item in missing]}, indent=2))


if __name__ == "__main__":
    main()
