#!/usr/bin/env python3
"""Build standalone wrappers and record exactly which sources were compiled."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.runner import ROOT, file_hash, validate_preflight, write_json
from benchmark.project_paths import cmake_source_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--onnxruntime-dir", type=Path,
                        default=Path("/opt/onnxruntime-gpu/lib/cmake/onnxruntime"))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    config = json.loads((ROOT / "config/experiment.json").read_text())
    preflight = json.loads((ROOT / "reports/preflight.json").read_text())
    validate_preflight(config, preflight)
    build = ROOT / "build"
    source_directory = cmake_source_directory(build)
    build = source_directory / "build"
    subprocess.run(["cmake", "-S", str(source_directory), "-B", str(build),
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DARTEMIS_SOURCE=" + config["paths"]["artemis"],
                    "-Donnxruntime_DIR=" + str(args.onnxruntime_dir)], check=True)
    subprocess.run(["cmake", "--build", str(build), "-j", str(args.jobs)], check=True)
    source_files = [ROOT / "CMakeLists.txt", *sorted(path for path in (ROOT / "cpp").glob("*") if path.is_file())]
    runtime_root = args.onnxruntime_dir.resolve().parents[2]
    manifest = {
        "artemis_source_hashes": preflight["source"]["prediction_file_sha256"],
        "wrapper_sources": {str(path.relative_to(ROOT)): file_hash(path) for path in source_files},
        "binaries": {name: file_hash(build / name)
                     for name in ("centerline_adapter", "simpl_adapter")},
        "onnxruntime_library": str((runtime_root / "lib/libonnxruntime.so").resolve()),
        "onnxruntime_sha256": file_hash(runtime_root / "lib/libonnxruntime.so"),
        "cmake_version": subprocess.check_output(["cmake", "--version"], text=True).splitlines()[0],
    }
    write_json(build / "predictor_build.json", manifest)
    print(f"Built wrappers and recorded {build / 'predictor_build.json'}")


if __name__ == "__main__":
    main()
