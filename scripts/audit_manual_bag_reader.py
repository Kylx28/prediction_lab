#!/usr/bin/env python3
"""Read manual-driving bags, audit ROS input parity and save separate label streams."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.project_paths import project_path
from training.data.bag_reader import OfflineBagReader, input_digest, load_config, selected_bags
from training.data.reader_audit import RosCallbackParity, upstream_helpers


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=str)
    parser.add_argument("--bag-pattern",action="append",help="Override default manual-driving patterns")
    parser.add_argument("--overwrite",action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output: config["output"] = args.output
    if args.bag_pattern: config["bag_patterns"] = args.bag_pattern
    output = project_path(config["output"])
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        parser.error("Output directory is not empty; use --overwrite or another --output")
    output.mkdir(parents=True,exist_ok=True)
    # No executor spins. An isolated domain also avoids discovery with a running stack.
    os.environ.setdefault("ROS_DOMAIN_ID","211")
    helper,upstream = upstream_helpers()
    entries = selected_bags(config)
    report = dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),config=config,
                  config_sha256=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
                  upstream=upstream,weights_loaded=False,inference_run=False,training_ready=False,bags=[])
    for i,entry in enumerate(entries,1):
        print(f"[{i}/{len(entries)}] Reading {entry['bag_id']}",flush=True)
        parity = None
        try:
            reader = OfflineBagReader(entry,config)
            parity = RosCallbackParity(config,reader.events.metadata,helper)
            slug = entry["bag_id"].replace("/","__")
            labels_path = output/f"{slug}.label_observations.jsonl"
            examples = []
            reasons = {}
            with labels_path.open("w") as labels:
                def label_sink(value):
                    labels.write(json.dumps(value,allow_nan=False)+"\n")
                for frame in reader.frames(label_sink=label_sink,observer=parity.observe):
                    if frame.status != "ready": reasons[frame.reason] = reasons.get(frame.reason,0)+1
                    if frame.status == "ready" and len(examples) < 1:
                        path = output/f"{slug}.observed_input.json"
                        write_json(path,dict(epoch_ns=frame.epoch_ns,event_index=frame.event_index,
                            available_record_ns=frame.available_record_ns,input_sha256=input_digest(frame.payload),
                            map_metadata=frame.active_map["metadata"],
                            payload={k:v for k,v in frame.payload.items() if k != "map_cache_source"}))
                        examples.append(str(path))
            result = reader.provenance()
            result.update(status=parity.report()["status"],parity=parity.report(),
                          readiness_reasons=reasons,observed_examples=examples,
                          label_observations_path=str(labels_path),
                          labels_sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest())
            write_json(output/f"{slug}.report.json",result)
            report["bags"].append(result)
            print(f"  {result['status']}: {result['parity']['snapshot_matches']} cutoffs, "
                  f"{result['parity']['payload_matches']} payloads, "
                  f"{len(result['parity']['features'])} exact feature matches; "
                  f"{result['label_observations']} separate label observations",flush=True)
        except Exception as error:
            report["bags"].append(dict(bag_id=entry["bag_id"],status="failed",error=str(error)))
            traceback.print_exc()
        finally:
            if parity is not None: parity.close()
    report["status"] = "passed" if all(b["status"] == "passed" for b in report["bags"]) else "failed"
    report["limitations"] = [
        "Only selected manual-driving bags are audited; legacy large bags are deferred.",
        "Reference is callback/input parity, not live executor scheduling or model accuracy.",
        "Input availability uses record receive order; observation grids use tracking-header epochs.",
        "TF is queried at sample time using only transforms received so far; no whole-bag TF preload.",
        "Labels are noisy tracker positions; future joining, quality filtering, splits and training are later stages.",
        "Immediate callback cutoffs are not retried after later ego/map/TF arrival."]
    write_json(output/"summary.json",report)
    print(f"Saved {output/'summary.json'}",flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
