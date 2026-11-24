"""Experiment 2: compare native upstream and frozen Autoware feature pipelines."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path

import numpy as np

from .adapters import adapt_scenario
from .autoware_audit import map_oracle, rotation, verify_frozen
from .original_simpl import OriginalSimplPredictor
from .predictors import scenario_from_dict
from .runner import ROOT, file_hash, write_json


def stats(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    if not values.size:
        return {"count": 0, "mean": None, "p90": None, "max": None}
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite comparison values")
    return {"count": int(values.size), "mean": float(np.mean(values)),
            "p90": float(np.percentile(values, 90)), "max": float(np.max(values))}


def common_actor_features(upstream):
    """Align native 14-channel features to the export's 12 common channels."""
    return np.concatenate((upstream[:, :11, -8:], upstream[:, -1:, -8:]), axis=1)


def world_map(lanes, centers, vectors):
    """Reconstruct actual encoded segment endpoints, excluding zero-length padding."""
    segments, lengths, token_ids = [], [], []
    for i, (token, center, vector) in enumerate(zip(lanes, centers, vectors)):
        angle = np.arctan2(vector[1], vector[0])
        for node in token:
            length = np.linalg.norm(node[2:4])
            if length <= 1e-8:
                continue
            endpoints = np.array([node[:2] - node[2:4] / 2, node[:2] + node[2:4] / 2])
            segments.append(endpoints @ rotation(angle).T + center)
            lengths.append(length); token_ids.append(i)
    return np.asarray(segments).reshape(-1, 2, 2), np.asarray(lengths), token_ids


def nearest_midpoints(a, b):
    """Directed sampling discrepancy, not lane correspondence or prediction error."""
    if len(a) == 0 or len(b) == 0:
        return stats([])
    aa, bb = a.mean(axis=1), b.mean(axis=1)
    values = []
    for start in range(0, len(aa), 256):
        values.extend(np.linalg.norm(aa[start:start+256, None] - bb[None], axis=2).min(axis=1))
    return stats(values)


def compare(scenario, adapted, frozen, batch):
    aut_ids = [h["agent_id"] for h in adapted["simpl"]["agent_histories"]]
    up_ids = list(batch["TRAJS"][0]["TRAJS_TID"])
    common = [aid for aid in up_ids if aid in aut_ids]
    if scenario.target_track_id not in common:
        raise ValueError("Focal actor missing from one pipeline")
    actors = {a.track_id: a for a in scenario.actors}
    up = batch["ACTORS"].numpy()
    aligned = common_actor_features(up)
    aa = frozen["actor"][[aut_ids.index(aid) for aid in common]]
    uu = aligned[[up_ids.index(aid) for aid in common]]
    both = (aa[:, -1] > .5) & (uu[:, -1] > .5)
    adjacent = both.copy()
    adjacent[:, 0] = False  # Native keeps displacement entering slot 42; export starts with zero.
    adjacent[:, 1:] &= both[:, :-1]
    missing_adjacent = ~adjacent
    missing_adjacent[:, 0] = False
    def differences(channels, mask):
        error = np.abs(aa[:, channels] - uu[:, channels])
        return stats(np.moveaxis(error, 1, -1)[mask])
    # Anchor comparisons must first undo each pipeline's scene coordinate transform.
    orig, rot = batch["ORIG"][0].numpy(), batch["ROT"][0].numpy()
    up_actor_xy = batch["TRAJS"][0]["TRAJS_CTRS"].numpy() @ rot.T + orig
    up_actor_vec = batch["TRAJS"][0]["TRAJS_VECS"].numpy() @ rot.T
    current = np.array([[actors[aid].states[-1].x, actors[aid].states[-1].y] for aid in common])
    selected = [up_ids.index(aid) for aid in common]
    anchor_error = np.linalg.norm(up_actor_xy[selected] - current, axis=1)
    per_actor = []
    for aid in common:
        ai, ui = aut_ids.index(aid), up_ids.index(aid)
        a = actors[aid]
        per_actor.append({"track_id": aid, "object_type": a.object_type,
                          "autoware_row": ai, "upstream_row": ui,
                          "autoware_valid_last8": int(frozen["actor"][ai, -1].sum()),
                          "upstream_valid_last8": int(aligned[ui, -1].sum()),
                          "upstream_valid_encoder48": int(up[ui, -1].sum()),
                          "missing_raw_slots_last8": [i for i in range(42, 50) if a.states[i] is None],
                          "missing_slot_autoware": frozen["actor"][ai, :, frozen["actor"][ai, -1] < .5].tolist(),
                          "missing_slot_upstream": aligned[ui, :, aligned[ui, -1] < .5].tolist()})
    up_graph = batch["LANE_GRAPH"][0]
    up_centers = up_graph["lane_ctrs"].numpy() @ rot.T + orig
    up_vectors = up_graph["lane_vecs"].numpy() @ rot.T
    up_lanes = batch["LANES"].numpy()[..., :4]
    up_segments, up_lengths, up_token_ids = world_map(up_lanes, up_centers, up_vectors)
    _, aut_centers_local, aut_vectors_local = map_oracle(adapted, frozen["lane"].shape)
    ego = adapted["simpl"]["current_ego"]
    aut_centers = np.asarray(aut_centers_local) @ rotation(ego["yaw"]).T + [ego["x"], ego["y"]]
    aut_vectors = np.asarray(aut_vectors_local) @ rotation(ego["yaw"]).T
    aut_lanes = frozen["lane"][:len(aut_centers)]
    aut_segments, aut_lengths, aut_token_ids = world_map(aut_lanes, aut_centers, aut_vectors)
    aut_rows = [aut_ids.index(aid) for aid in common]
    up_rows = [up_ids.index(aid) for aid in common]
    aut_rpe = frozen["rpe"][np.ix_(aut_rows, aut_rows, np.arange(5))]
    up_rpe = batch["RPE"][0]["scene"].numpy().transpose(1, 2, 0)[np.ix_(up_rows, up_rows, np.arange(5))]
    rpe = {name: stats(np.abs(aut_rpe[..., i] - up_rpe[..., i]))
           for i, name in enumerate(("relative_heading_cos", "relative_heading_sin", "bearing_cos", "bearing_sin", "distance_scaled"))}
    report = {
        "scenario_id": scenario.scenario_id, "target_track_id": scenario.target_track_id,
        "actors": {"autoware_selected": len(aut_ids), "upstream_selected": len(up_ids),
                   "common": len(common), "autoware_only": sorted(set(aut_ids) - set(up_ids)),
                   "upstream_only": sorted(set(up_ids) - set(aut_ids)),
                   "autoware_padded_slots": len(frozen["actor"]) - len(aut_ids),
                   "upstream_padded_actor_slots": 0,
                   "autoware_class_counts": dict(Counter(actors[aid].object_type for aid in aut_ids)),
                   "upstream_class_counts": dict(Counter(actors[aid].object_type for aid in up_ids)),
                   "physical_anchor_error_m": stats(anchor_error), "details": per_actor},
        "history": {"autoware_encoder_shape": list(frozen["actor"].shape),
                    "upstream_encoder_shape": list(up.shape),
                    "autoware_encoder_raw_slots": [42, 49], "upstream_encoder_raw_slots": [2, 49],
                    "autoware_span_s": .7, "upstream_span_s": 4.7,
                    "common_availability_disagreements": int(np.count_nonzero(aa[:, -1] != uu[:, -1])),
                    "velocity_valid_abs_error_mps": differences(slice(4, 6), both),
                    "heading_valid_cos_sin_abs_error": differences(slice(2, 4), both),
                    "class_valid_abs_error": differences(slice(6, 11), both),
                    "displacement_adjacent_valid_abs_error_m": differences(slice(0, 2), adjacent),
                    "displacement_all_last8_abs_error_m": stats(np.abs(aa[:, :2] - uu[:, :2])),
                    "first_slot_displacement_abs_error_m": stats(np.abs(aa[:, :2, 0] - uu[:, :2, 0])),
                    "missing_adjacent_displacement_abs_error_m": differences(slice(0, 2), missing_adjacent),
                    "missing_slots": int(np.count_nonzero(~both)),
                    "missing_heading_cos_sin_abs_error": differences(slice(2, 4), ~both),
                    "missing_class_abs_error": differences(slice(6, 11), ~both)},
        "map": {"autoware_tensor_shape": list(frozen["lane"].shape),
                "upstream_tensor_shape": list(batch["LANES"].shape),
                "autoware_valid_tokens": len(aut_centers), "upstream_valid_tokens": len(up_centers),
                "autoware_padded_tokens": len(frozen["lane"]) - len(aut_centers),
                "upstream_padded_tokens": 0,
                "autoware_degenerate_tokens": len(aut_centers) - len(set(aut_token_ids)),
                "upstream_degenerate_tokens": len(up_centers) - len(set(up_token_ids)),
                "autoware_segment_lengths_m": stats(aut_lengths), "upstream_segment_lengths_m": stats(up_lengths),
                "autoware_anchor_distance_from_focal_m": stats(np.linalg.norm(aut_centers - current[common.index(scenario.target_track_id)], axis=1)),
                "upstream_anchor_distance_from_focal_m": stats(np.linalg.norm(up_centers - current[common.index(scenario.target_track_id)], axis=1)),
                "autoware_source_polyline_types": dict(Counter(p["label"] for p in adapted["simpl"]["polylines"])),
                "autoware_to_upstream_nearest_midpoint_m": nearest_midpoints(aut_segments, up_segments),
                "upstream_to_autoware_nearest_midpoint_m": nearest_midpoints(up_segments, aut_segments)},
        "rpe": {"autoware_layout": "node,node,channel", "upstream_layout": "channel,node,node",
                "autoware_shape": list(frozen["rpe"].shape), "upstream_shape": list(batch["RPE"][0]["scene"].shape),
                "aligned_common_actor_pairs": rpe,
                "map_pairs": "not directly comparable: map token geometries and anchors differ"},
    }
    arrays = {"upstream_actor": up, "upstream_lane": batch["LANES"].numpy(),
              "upstream_rpe": batch["RPE"][0]["scene"].numpy(),
              "upstream_world_segments": up_segments, "autoware_world_segments": aut_segments,
              "upstream_world_map_anchors": up_centers, "autoware_world_map_anchors": aut_centers}
    return report, arrays, (aut_centers, aut_vectors, up_centers, up_vectors)


def plots(scenario, report, arrays, anchors, directory, frozen, batch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    target = next(a for a in scenario.actors if a.is_target)
    origin = np.array([target.states[-1].x, target.states[-1].y])
    colors = {"Autoware": "#d97706", "Upstream": "#2563eb"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ac, av, uc, uv = anchors
    for ax, extent in zip(axes, (80, 25)):
        for name, segments, centers, vectors in (("Upstream", arrays["upstream_world_segments"], uc, uv),
                                                 ("Autoware", arrays["autoware_world_segments"], ac, av)):
            ax.add_collection(LineCollection(segments - origin, colors=colors[name], linewidths=1.1, alpha=.7, label=f"{name} encoded segments"))
            ax.scatter(*(centers - origin).T, s=9, color=colors[name], alpha=.5)
            ax.quiver(*(centers - origin).T, *vectors.T, color=colors[name], angles="xy", scale_units="xy", scale=.6, width=.002)
        for a in scenario.actors:
            s = a.states[-1]
            if s is not None:
                xy = np.array([s.x, s.y]) - origin
                ax.plot(*xy, ".", color="gray", markersize=4)
        ax.plot(0, 0, "*", color="black", markersize=12, label="Focal actor")
        ego = next(a for a in scenario.actors if a.is_ego).states[-1]
        ax.plot(ego.x - origin[0], ego.y - origin[1], "s", color="green", label="Ego")
        ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal",
               xlabel="World x relative to focal (m)", ylabel="World y relative to focal (m)",
               title=f"Map segments, anchors and directions: ±{extent} m")
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.5, .01))
    fig.suptitle(scenario.scenario_id, fontsize=11)
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.savefig(directory / "map_overlay.png", dpi=150); plt.close(fig)
    focal = next(h for h in report["actors"]["details"] if h["track_id"] == target.track_id)
    missing = max(report["actors"]["details"], key=lambda h: len(h["missing_raw_slots_last8"]))
    selections = [(focal, "history_features.png", "Focal actor; full encoder histories", False)]
    if missing["missing_raw_slots_last8"]:
        selections.append((missing, "missing_history_features.png", "Context actor with missing observations; last 8 slots", True))
    for actor, filename, title, short in selections:
        aut = frozen["actor"][actor["autoware_row"]]
        upstream = batch["ACTORS"][actor["upstream_row"]].numpy()
        if short:
            upstream = upstream[:, -8:]
        fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
        for name, a in (("Upstream", upstream), ("Autoware", aut)):
            times = np.arange(-a.shape[-1]+1, 1) * .1
            axes[0].plot(times, np.linalg.norm(a[:2], axis=0), ".-", color=colors[name], label=name)
            axes[1].plot(times, a[4], ".-", color=colors[name], label=name + " vx")
            axes[1].plot(times, a[5], "--", color=colors[name], label=name + " vy")
            axes[2].plot(times, np.rad2deg(np.arctan2(a[3], a[2])), ".-", color=colors[name], label=name)
            axes[3].step(times, a[-1], where="mid", color=colors[name], label=name)
        for ax in axes:
            ax.grid(alpha=.2); ax.axvline(-.7, color="gray", linestyle=":")
        axes[0].set_ylabel("Displacement (m/slot)")
        axes[1].set_ylabel("Local velocity (m/s)")
        axes[2].set_ylabel("Relative heading (deg)")
        axes[3].set(ylabel="Availability", xlabel="Observation time relative to cutoff (s)", ylim=(-.1, 1.1))
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(.5, .01))
        fig.suptitle(f'{title}\n{scenario.scenario_id} / actor {actor["track_id"]}', fontsize=11)
        fig.tight_layout(rect=(0, .07, 1, .94))
        fig.savefig(directory / filename, dpi=150); plt.close(fig)


def run(source_audit, output_dir):
    source_audit, output_dir = Path(source_audit).resolve(), Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError("Output exists; use a new --output-dir")
    source = json.loads((source_audit / "report.json").read_text())
    if source["status"] != "passed" or not source["frozen_artifacts_unchanged"]:
        raise ValueError("Experiment 1 audit must have passed")
    config = source["config"]
    _, preflight = verify_frozen(config)
    if source["provenance"]["checkpoint_sha256"] != preflight["checkpoint"]["sha256"]:
        raise ValueError("Experiment 1 checkpoint differs")
    # All limits explicitly disabled; compare native pipelines, not context ablations.
    predictor = OriginalSimplPredictor(device="cpu", history_steps=48, map_features="full", context_limits={})
    output_dir.mkdir(parents=True)
    report = {"experiment": "pipeline_input_audit", "status": "running", "scenarios": [],
              "source_audit": str(source_audit), "source_audit_sha256": file_hash(source_audit / "report.json"),
              "original_checkpoint_sha256": predictor.settings["checkpoint_sha256"],
              "upstream_commit": predictor.provenance["commit"], "original_settings": predictor.settings,
              "source_sha256": file_hash(Path(__file__)),
              "limitations": ["Detailed real scenarios from experiment 1; not a dataset-wide effect-size estimate.",
                               "Feature differences do not establish their causal contribution to forecast accuracy.",
                               "Nearest segment-midpoint distances measure sampling/coverage, not matched lane error."]}
    try:
        for sid in source["real_scenarios"]:
            directory = source_audit / sid
            for name in ("input.json", "tensors.npz"):
                if file_hash(directory / name) != source["checks"][sid]["files"][name]:
                    raise ValueError(f"Experiment 1 artifact changed: {sid}/{name}")
            scenario = scenario_from_dict(json.loads((directory / "input.json").read_text()))
            adapted = adapt_scenario(scenario, config, preflight["source"]["simpl_ros_parameters"])
            frozen = dict(np.load(directory / "tensors.npz"))
            batch = predictor.prepare(scenario.to_dict())
            comparison, arrays, anchors = compare(scenario, adapted, frozen, batch)
            out = output_dir / sid
            out.mkdir()
            plots(scenario, comparison, arrays, anchors, out, frozen, batch)
            np.savez_compressed(out / "features.npz", **arrays)
            write_json(out / "comparison.json", comparison)
            report["scenarios"].append({**comparison, "files": {p.name: file_hash(p) for p in out.iterdir()}})
            print(json.dumps({"scenario_id": sid, "status": "compared"}), flush=True)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output_dir / "report.json", report)
    cards = []
    for item in report["scenarios"]:
        sid = html.escape(item["scenario_id"])
        missing = f'<img src="{sid}/missing_history_features.png">' if (output_dir / item["scenario_id"] / "missing_history_features.png").exists() else ''
        a, m = item["actors"], item["map"]
        cards.append(f'<section><h2>{sid}</h2><p>Actors: Autoware {a["autoware_selected"]}, upstream {a["upstream_selected"]}, '
                     f'common {a["common"]}. Map tokens: Autoware {m["autoware_valid_tokens"]}, upstream {m["upstream_valid_tokens"]}.</p>'
                     f'<img src="{sid}/map_overlay.png"><img src="{sid}/history_features.png">{missing}'
                     f'<p><a href="{sid}/comparison.json">Numeric comparison</a></p></section>')
    (output_dir / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Pipeline input audit</title>'
        '<style>body{font:16px system-ui;margin:30px auto;max-width:1450px;background:#f4f5f7;color:#18212b}'
        'section{background:white;padding:20px;margin:24px 0}img{max-width:100%;height:auto}h2{font-size:18px}</style>'
        '<h1>SIMPL pipeline input audit</h1><p>Same observed scenarios. Blue: upstream. Orange: Autoware. '
        'Map dots are token anchors; arrows show token directions. These are input differences, not prediction errors.</p>' + ''.join(cards))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.source_audit, args.output_dir)
    print(json.dumps({"status": report["status"], "scenarios": len(report["scenarios"]),
                      "report": str(args.output_dir.resolve() / "report.json")}, indent=2))


if __name__ == "__main__":
    main()
