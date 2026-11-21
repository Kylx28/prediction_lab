#!/usr/bin/env python3
"""Run native adapter regression checks and save a reproducible validation report."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.runner import ROOT, file_hash, write_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/original_adapter_validation.json")
    args = parser.parse_args()
    process = subprocess.run([sys.executable, "-m", "unittest", "tests.test_original_simpl", "tests.test_predictor_adapters", "tests.test_history_ablation", "tests.test_map_ablation", "-v"],
                             cwd=ROOT, capture_output=True, text=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {"passed": process.returncode == 0,
                            "created_utc": datetime.now(timezone.utc).isoformat(),
                            "command": [sys.executable, "-m", "unittest", "tests.test_original_simpl", "tests.test_predictor_adapters", "tests.test_history_ablation", "tests.test_map_ablation", "-v"],
                            "adapter_sha256": file_hash(ROOT / "benchmark/original_simpl.py"),
                            "test_sha256": file_hash(ROOT / "tests/test_original_simpl.py"),
                            "interface_sha256": file_hash(ROOT / "benchmark/predictors.py"),
                            "interface_tests_sha256": file_hash(ROOT / "tests/test_predictor_adapters.py"),
                            "history_ablation_sha256": file_hash(ROOT / "benchmark/history_ablation.py"),
                            "history_tests_sha256": file_hash(ROOT / "tests/test_history_ablation.py"),
                            "map_ablation_sha256": file_hash(ROOT / "benchmark/map_ablation.py"),
                            "map_tests_sha256": file_hash(ROOT / "tests/test_map_ablation.py"),
                            "stdout": process.stdout, "stderr": process.stderr})
    print(json.dumps({"passed": process.returncode == 0, "report": str(args.output)}))
    if process.returncode:
        print(process.stderr, file=sys.stderr)
        raise SystemExit(process.returncode)
