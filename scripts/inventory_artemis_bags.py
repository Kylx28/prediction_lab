#!/usr/bin/env python3
"""Inventory all Artemis bags without playback, inference or training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.project_paths import PROJECT_ROOT, project_path
from training.data.inventory import run_inventory, summary_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=PROJECT_ROOT/"config/training/artemis_inventory.json")
    parser.add_argument("--bag-root",type=str)
    parser.add_argument("--output",type=str)
    parser.add_argument("--scan",choices=("metadata","sample","full"))
    parser.add_argument("--max-tracking-messages",type=int)
    parser.add_argument("--hash-mode",choices=("none","sampled","full"))
    parser.add_argument("--overwrite",action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for key,value in (("bag_root",args.bag_root),("output",args.output),("scan_mode",args.scan),
                      ("max_tracking_messages",args.max_tracking_messages),("hash_mode",args.hash_mode)):
        if value is not None: config[key]=value
    output = project_path(config["output"])
    summary = output.with_suffix(".txt")
    if not args.overwrite and (output.exists() or summary.exists()):
        parser.error("Output exists; use --overwrite or a new --output")
    try:
        report = run_inventory(config,progress=lambda text: print(text,flush=True))
    except (ValueError,ImportError) as error:
        parser.exit(2,f"{error}\nSource ROS Jazzy and the Artemis workspace before scanning.\n")
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    summary.write_text(summary_text(report))
    print(f"Wrote {output}\nWrote {summary}")
    if report["status_counts"].get("inspection_error"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
