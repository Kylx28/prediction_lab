"""Run controlled original-model history windows on a fixed baseline population."""
import argparse
import json
from pathlib import Path

from .history_ablation import HistoryWindow
from .map_ablation import MapFeatures
from .token_padding import TokenPadding
from .context_ablation import ContextLimits, add_context_arguments, context_from_args
from .original_runner import run
from .runner import ROOT, file_hash, json_hash, run_lock, write_json


def run_grid(base, output_root, steps=(8, 16, 32, 48), limit=None, device="cuda", settings=None, map_features=None, context_limits=None, map_construction=None, token_padding=None, history_encoding=None):
    base, output_root = Path(base).resolve(), Path(output_root).resolve()
    windows = [HistoryWindow(value) for value in steps]
    if not windows or len({window.steps for window in windows}) != len(windows):
        raise ValueError("Provide at least one distinct history window")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be positive")
    if output_root.is_relative_to(base):
        raise ValueError("Use an output root outside the frozen baseline run")
    settings = settings or json.loads((ROOT / "config/original_model.json").read_text())
    map_spec = MapFeatures(settings.get("map_features", "full") if map_features is None else map_features)
    context = ContextLimits(**(settings.get("context_limits", {}) if context_limits is None else context_limits))
    map_construction = settings.get("map_construction", "native") if map_construction is None else map_construction
    token_padding = settings.get("token_padding", "none") if token_padding is None else token_padding
    history_encoding = settings.get("history_encoding", "native") if history_encoding is None else history_encoding
    if map_construction not in {"native", "autoware"} or history_encoding not in {"native", "autoware"}:
        raise ValueError("Invalid map construction or history encoding")
    padding_spec = TokenPadding(token_padding, settings.get("padding_actor_capacity", 50), settings.get("padding_map_capacity", 300))
    if map_construction == "autoware" and map_spec.mode != "geometry-only":
        raise ValueError("Autoware map construction requires --map-features geometry-only")
    definition = {
        "map_construction": map_construction, "token_padding": padding_spec.to_dict(), "history_encoding": history_encoding,
        "context_ablation": context.to_dict(),
        "base_run": str(base), "base_manifest_sha256": file_hash(base / "run_manifest.json"),
        "history_windows": [window.to_dict() for window in windows],
        "map_feature_ablation": map_spec.to_dict(),
        "limit": limit, "device": device, "model_settings": settings,
        "sources": {str(path.relative_to(ROOT)): file_hash(path) for path in (
            ROOT / "benchmark/history_ablation.py", ROOT / "benchmark/history_runner.py",
            ROOT / "benchmark/original_simpl.py", ROOT / "benchmark/original_runner.py", ROOT / "benchmark/map_ablation.py", ROOT / "benchmark/context_ablation.py", ROOT / "benchmark/autoware_map.py",
            ROOT / "benchmark/autoware_audit.py", ROOT / "benchmark/adapters.py", ROOT / "benchmark/token_padding.py",
            ROOT / "benchmark/history_encoding.py")},
        "controls": "fixed scenarios, labels, motion subset, current poses/velocities, selected actor roster, selected map, checkpoint, 0.1 s grid and six modes",
    }
    signature = json_hash(definition)
    with run_lock(output_root):
        path = output_root / "ablation_manifest.json"
        if path.exists() and json.loads(path.read_text())["signature"] != signature:
            raise ValueError("Ablation definition changed; use a new --output-root")
        write_json(path, {"signature": signature, "definition": definition})
        results = []
        for window in windows:
            destination = output_root / f"history_{window.steps:02d}"
            result = run(base, destination, limit=limit, device=device, settings=settings,
                         history_steps=window.steps, map_features=map_spec.mode, context_limits={k: getattr(context, k) for k in ContextLimits.__dataclass_fields__},
                         map_construction=map_construction, token_padding=token_padding, history_encoding=history_encoding)
            results.append({"history_steps": window.steps, **result,
                            "run_manifest_sha256": file_hash(destination / "run_manifest.json")})
        write_json(output_root / "ablation_runs.json", {"signature": signature, "runs": results})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--history-encoding", choices=["native", "autoware"])
    parser.add_argument("--map-construction", choices=["native", "autoware"])
    parser.add_argument("--token-padding", choices=["none", "unmasked", "masked"])
    parser.add_argument("--map-features", choices=["full", "geometry-only"], help="Fixed map feature policy across history windows")
    parser.add_argument("--history-steps", type=int, nargs="+", default=[8, 16, 32, 48])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--model-config", type=Path, default=ROOT / "config/original_model.json")
    add_context_arguments(parser)
    args = parser.parse_args()
    settings = json.loads(args.model_config.read_text())
    print(json.dumps(run_grid(args.base_run, args.output_root, args.history_steps,
                              args.limit, args.device, settings, map_features=args.map_features, context_limits=context_from_args(args), map_construction=args.map_construction,
                              token_padding=args.token_padding, history_encoding=args.history_encoding), indent=2))


if __name__ == "__main__":
    main()
