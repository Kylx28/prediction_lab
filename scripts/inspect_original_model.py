#!/usr/bin/env python3
"""Audit the pinned original checkpoint, architecture, and Python runtime."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.original_simpl import OriginalSimplPredictor
from benchmark.runner import ROOT, file_hash, write_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/original_model_audit.json")
    parser.add_argument("--map-features", choices=["full", "geometry-only"], default="full")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    predictor = OriginalSimplPredictor(device=args.device, map_features=args.map_features)
    import torch
    audit = {
        "settings": predictor.settings, "upstream": predictor.provenance,
        "checkpoint_epoch": predictor.epoch, "strict_weight_load": True,
        "parameter_count": sum(p.numel() for p in predictor.model.parameters()),
        "network_config": predictor.net_config, "python": platform.python_version(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "adapter_sha256": file_hash(ROOT / "benchmark/original_simpl.py"),
        "history_ablation": predictor.history_window.to_dict(),
        "map_feature_ablation": predictor.map_feature_spec.to_dict(),
        "map_implementation_sha256": file_hash(ROOT / "benchmark/map_ablation.py"),
        "history_implementation_sha256": file_hash(ROOT / "benchmark/history_ablation.py"),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, audit)
    (ROOT / "requirements-original-lock.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    print(json.dumps({"output": str(args.output), "parameter_count": audit["parameter_count"],
                      "checkpoint_epoch": predictor.epoch, "gpu": audit["gpu"]}))
