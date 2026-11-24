"""Run native-history original SIMPL on the same frozen scenarios as a prior benchmark."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
import time

from .runner import ROOT, file_hash, json_hash, run_lock, write_json
from .original_simpl import OriginalSimplPredictor
from .context_ablation import add_context_arguments, context_from_args
from .evaluation.scoring import read_scenario


def verify_base(base, sid, definition):
    read_scenario(base, sid, definition)  # Checks IDs, output schema, and every committed file hash.
    directory = base / "scenarios" / sid
    if not (directory / "completion.json").is_file():
        raise ValueError(f"Base scenario is incomplete: {sid}")
    return directory


def build_definition(base_manifest, base, ids, predictor):
    config = copy.deepcopy(base_manifest["definition"]["config"])
    config["simpl"] = {
        "variant": "simpl_original_av2", "num_past": 50, "encoder_steps": 48,
        "history_dt_s": 0.1, "history_policy": predictor.history_window.to_dict()["policy"],
        "history_ablation": predictor.history_window.to_dict(),
        "context_ablation": predictor.context_limits.to_dict(),
        "history_encoding": predictor.history_encoding,
        "token_padding": predictor.token_padding_spec.to_dict(),
        "map_construction": predictor.map_construction,
        "map_construction_settings": predictor.map_construction_settings,
        "map_features": predictor.map_feature_spec.mode,
        "map_feature_ablation": predictor.map_feature_spec.to_dict(),
        "num_modes": 6, "num_future": 60, "output_dt_s": 0.1,
        "score_threshold": 0, "stationary_override": False, "heading": "dataset_heading",
    }
    config["original_simpl"] = predictor.settings
    source_files = [ROOT / "benchmark/original_simpl.py", ROOT / "benchmark/original_runner.py",
                    ROOT / "benchmark/runner.py", ROOT / "benchmark/evaluation/scoring.py",
                    ROOT / "scripts/run_original_benchmark.py", ROOT / "benchmark/history_ablation.py", ROOT / "benchmark/map_ablation.py", ROOT / "benchmark/context_ablation.py",
                    ROOT / "benchmark/context_runner.py", ROOT / "scripts/run_context_ablation.py", ROOT / "benchmark/autoware_map.py",
                    ROOT / "benchmark/autoware_audit.py", ROOT / "benchmark/adapters.py", ROOT / "benchmark/token_padding.py", ROOT / "benchmark/history_encoding.py"]
    return {
        "schema_version": 1, "config": config, "subset": "base_run", "scenario_ids": ids,
        "source_hashes": {sid: base_manifest["definition"]["source_hashes"][sid] for sid in ids},
        "base_run": str(base.resolve()), "base_run_signature": base_manifest["signature"],
        "base_manifest_sha256": file_hash(base / "run_manifest.json"),
        "base_completion_sha256": {sid: file_hash(base / "scenarios" / sid / "completion.json") for sid in ids},
        "runner_sources": {str(p.relative_to(ROOT)): file_hash(p) for p in source_files},
        "predictors": {"simpl": {"variant": "simpl_original_av2", "upstream": predictor.provenance,
                                  "checkpoint_sha256": predictor.settings["checkpoint_sha256"]},
                       "centerline": {"copied_from_base_run": str(base.resolve())}},
        "environment": {"python": platform.python_version(), "device": str(predictor.device),
                        "packages": {p.metadata["Name"]: p.version for p in importlib.metadata.distributions()}},
        "inference_policy": "one persistent eval-mode PyTorch model; observed-only native preprocessing",
    }


def run(base, destination, *, limit=None, device="cuda", settings=None, history_steps=None, map_features=None, context_limits=None, map_construction=None, token_padding=None, history_encoding=None):
    base, destination = Path(base).resolve(), Path(destination).resolve()
    if base == destination:
        raise ValueError("Use a separate output run; the baseline must remain unchanged")
    base_manifest = json.loads((base / "run_manifest.json").read_text())
    if json_hash(base_manifest["definition"]) != base_manifest["signature"]:
        raise ValueError("Base manifest signature does not match its definition")
    ids = base_manifest["definition"]["scenario_ids"]
    if limit is not None:
        if limit < 1:
            raise ValueError("Limit must be positive")
        ids = ids[:limit]
    if not ids:
        raise ValueError("No scenarios selected")
    for sid in ids:
        verify_base(base, sid, base_manifest["definition"])
    predictor = OriginalSimplPredictor(settings, device, history_steps=history_steps, map_features=map_features, context_limits=context_limits, map_construction=map_construction, token_padding=token_padding, history_encoding=history_encoding)
    definition = build_definition(base_manifest, base, ids, predictor)
    signature = json_hash(definition)
    with run_lock(destination):
        manifest = destination / "run_manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text())["signature"] != signature:
                raise ValueError("Run definition changed; use a new --run-dir")
        else:
            with tempfile.NamedTemporaryFile(mode="w", dir=destination, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"signature": signature, "definition": definition,
                           "created_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2, allow_nan=False)
            temporary.replace(manifest)
        (destination / "scenarios").mkdir(exist_ok=True)
        completed = resumed = 0
        for sid in ids:
            out = destination / "scenarios" / sid
            if out.exists():
                verify_base(destination, sid, definition)
                resumed += 1
                print(json.dumps({"scenario_id": sid, "status": "resumed"}), flush=True)
                continue
            source = verify_base(base, sid, base_manifest["definition"])
            if file_hash(source / "completion.json") != definition["base_completion_sha256"][sid]:
                raise ValueError("Base completion changed during run")
            payload = json.loads((source / "input.json").read_text())
            started = time.perf_counter()
            prediction = predictor.predict(payload)
            artifact = {"prediction": prediction, "wall_latency_ms": (time.perf_counter() - started) * 1000,
                        "stderr": ""}
            with tempfile.TemporaryDirectory(dir=destination / "scenarios", prefix=".staging-") as temporary:
                stage = Path(temporary)
                names = []
                # Preserve common schema so existing scoring and renderers work without changes.
                for name in ("input.json", "reference.json", "prediction_centerline.json", "centerline_map.yaml"):
                    if (source / name).exists():
                        (stage / name).write_bytes((source / name).read_bytes())
                        names.append(name)
                if (source / "prediction_simpl_autoware.json").exists():
                    (stage / "prediction_simpl_autoware.json").write_bytes((source / "prediction_simpl_autoware.json").read_bytes())
                    names.append("prediction_simpl_autoware.json")
                if (source / "prediction_simpl.json").exists():
                    original_base = base_manifest["definition"]["config"]["simpl"].get("variant") == "simpl_original_av2"
                    reference_name = "prediction_simpl_native_reference.json" if original_base else "prediction_simpl_autoware.json"
                    (stage / reference_name).write_bytes((source / "prediction_simpl.json").read_bytes())
                    if reference_name not in names:
                        names.append(reference_name)
                write_json(stage / "adapted_input.json", {
                    "variant": "simpl_original_av2", "native_features": prediction["diagnostics"],
                    "upstream": predictor.provenance, "note": "Features reconstructed from observed-only input.json"})
                names.append("adapted_input.json")
                write_json(stage / "prediction_simpl.json", artifact)
                names.append("prediction_simpl.json")
                write_json(stage / "completion.json", {"run_signature": signature, "status": "predicted",
                                                       "files": {name: file_hash(stage / name) for name in names}})
                stage.rename(out)
            completed += 1
            print(json.dumps({"scenario_id": sid, "status": "completed",
                              "inference_ms": prediction["diagnostics"]["inference_ms"]}), flush=True)
    return {"completed": completed, "resumed": resumed, "run_dir": str(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True,
                        help="Existing completed AV2 run; reuse its observed inputs, targets, and centerline forecasts")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--history-encoding", choices=["native", "autoware"], help="Real-actor temporal feature convention; default native")
    parser.add_argument("--token-padding", choices=["none", "unmasked", "masked"], help="Zero-token padding policy; default none")
    parser.add_argument("--map-construction", choices=["native", "autoware"], help="Original model map geometry construction; default native")
    parser.add_argument("--map-features", choices=["full", "geometry-only"], help="Map information for original SIMPL; default full")
    parser.add_argument("--history-steps", type=int, help="Retain recent 1-47 observations; 48 = native full history")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--model-config", type=Path, default=ROOT / "config/original_model.json")
    add_context_arguments(parser)
    args = parser.parse_args()
    settings = json.loads(args.model_config.read_text())
    print(json.dumps(run(args.base_run, args.run_dir, limit=args.limit, device=args.device, settings=settings,
                         history_steps=args.history_steps, map_features=args.map_features, context_limits=context_from_args(args), map_construction=args.map_construction, token_padding=args.token_padding, history_encoding=args.history_encoding)))


if __name__ == "__main__":
    main()
