"""Audit in-memory tensors and predictions against the existing AV2 disk adapter."""
import argparse
from copy import deepcopy
import hashlib
import json
import inspect
from pathlib import Path
import time
from unittest.mock import patch

from simpl_original.model_loader import ModelConfig, load_predictor
from simpl_original.preprocessing import InputNotReady, NativePreprocessor
from simpl_original.actor_features import observed_actors


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a,b,path="batch"):
    import numpy as np
    import torch
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.dtype != b.dtype or not torch.equal(a,b):
            raise AssertionError(f"Tensor mismatch: {path}")
    elif isinstance(a,np.ndarray):
        if not isinstance(b,np.ndarray) or a.dtype != b.dtype or not np.array_equal(a,b):
            raise AssertionError(f"Array mismatch: {path}")
    elif isinstance(a,dict):
        if set(a) != set(b):
            raise AssertionError(f"Keys differ: {path}")
        for key in a:
            compare(a[key],b[key],f"{path}.{key}")
    elif isinstance(a,(list,tuple)):
        if len(a) != len(b):
            raise AssertionError(f"Lengths differ: {path}")
        for i,(left,right) in enumerate(zip(a,b)):
            compare(left,right,f"{path}[{i}]")
    elif a != b:
        raise AssertionError(f"Value mismatch: {path}")



def load_external_reference(predictor, benchmark_root, upstream_path):
    """Audit-only oracle; never imported by the ROS node or its model loader."""
    import importlib
    import sys
    root = Path(benchmark_root).resolve()
    sys.path.insert(0, str(root))
    try:
        adapter = importlib.import_module("benchmark.original_simpl")
        expected = (root / "benchmark/original_simpl.py").resolve()
        if Path(adapter.__file__).resolve() != expected:
            raise RuntimeError("A different benchmark module is already loaded")
        settings = dict(predictor.settings, upstream=str(Path(upstream_path).resolve()))
        return adapter.OriginalSimplPredictor(settings=settings, device=str(predictor.device))
    finally:
        sys.path.remove(str(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--reference-run",type=Path,default=root/"runs/original_av2_native_1000")
    parser.add_argument("--benchmark-root",type=Path,default=root)
    parser.add_argument("--upstream-path",type=Path,default=root/"external/SIMPL")
    parser.add_argument("--checkpoint-path",type=Path,default=root/"external/SIMPL/saved_models/simpl_av2_bezier_ckpt-fix.tar")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--scenario-id",action="append")
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    manifest_path = args.reference_run/"run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    ids = args.scenario_id or manifest["definition"]["scenario_ids"][:3]
    if not ids or not set(ids) <= set(manifest["definition"]["scenario_ids"]):
        parser.error("Scenario IDs must belong to the reference run")
    predictor = load_predictor(ModelConfig(checkpoint_path=str(args.checkpoint_path),device=args.device))
    reference_predictor = load_external_reference(predictor, args.benchmark_root, args.upstream_path)
    memory = NativePreprocessor(predictor)
    import torch
    import pandas as pd
    from av2.map.map_api import ArgoverseStaticMap
    results = []
    for sid in ids:
        directory = args.reference_run/"scenarios"/sid
        completion = json.loads((directory/"completion.json").read_text())
        if completion["run_signature"] != manifest["signature"]:
            raise ValueError("Reference completion signature mismatch")
        path = directory/"input.json"
        if sha256(path) != completion["files"]["input.json"]:
            raise ValueError("Reference observation artifact changed")
        payload = json.loads(path.read_text())
        variants = [("native",payload)]
        if sid == ids[0]:
            missing = deepcopy(payload)
            missing["map_geometry"] = payload["map_geometry"]
            for actor in missing["actors"]:
                for index in list(range(12))+[19,20,21,35]:
                    actor["states"][index] = None
            variants.append(("missing_history",missing))
            newborn = deepcopy(payload)
            newborn["map_geometry"] = payload["map_geometry"]
            focal = next(a for a in newborn["actors"] if a["track_id"] == newborn["target_track_id"])
            focal["states"][:49] = [None]*49
            variants.append(("new_track_one_observation",newborn))
            rotated = deepcopy(payload)
            rotated["map_geometry"] = payload["map_geometry"]
            focal = next(a for a in rotated["actors"] if a["track_id"] == rotated["target_track_id"])
            for state in focal["states"]:
                if state is not None:
                    state["heading_rad"] += .37
                    state["x"] += 1.234
                    state["y"] -= 2.345
            variants.append(("changed_focal_pose_cached_map",rotated))
            source_lanes = payload["map_geometry"]["lane_segments"]
            if len(source_lanes) > 1:
                cropped = dict(payload,map_cache_source=source_lanes,
                               map_geometry=dict(payload["map_geometry"],
                                   lane_segments=dict(list(source_lanes.items())[:-1])))
                variants.append(("overlapping_map_crop",cropped))
                variants.append(("restored_map_crop",dict(payload,map_cache_source=source_lanes)))
        for variant,payload in variants:
            reference = reference_predictor.prepare(payload)
            started = time.perf_counter()
            forbidden = AssertionError("Disk access attempted by in-memory preprocessing")
            with patch("builtins.open",side_effect=forbidden), \
                 patch("tempfile.TemporaryDirectory",side_effect=forbidden), \
                 patch.object(pd,"read_pickle",side_effect=forbidden), \
                 patch.object(ArgoverseStaticMap,"from_json",side_effect=forbidden):
                prepared = memory.prepare(payload)
            elapsed = (time.perf_counter()-started)*1000
            batch = prepared.batch
            for key in ("BATCH_SIZE","SEQ_ID","CITY_NAME","ORIG","ROT","TRAJS","LANE_GRAPH",
                        "RPE","ACTORS","ACTOR_IDCS","LANES","LANE_IDCS"):
                compare(reference[key],batch[key],key)
            def forward(value):
                with torch.inference_mode():
                    return predictor.model.post_process(predictor.model(predictor.model.pre_process(value)))
            left,right = forward(reference),forward(batch)
            for key in ("traj_pred","prob_pred"):
                compare(left[key],right[key],key)
            result = dict(scenario_id=sid,variant=variant,tensor_parity="bit_exact",
                          prediction_parity="bit_exact",filesystem_access="forbidden_and_not_used",
                          actors_shape=list(batch["ACTORS"].shape),lanes_shape=list(batch["LANES"].shape),
                          actor_track_ids=prepared.actor_track_ids,in_memory_prepare_ms=elapsed)
            result.update(map_cache_builds=memory.lane_cache.builds,map_cache_hits=memory.lane_cache.hits)
            result.update(lane_cache_builds=memory.lane_cache.lane_builds,lane_cache_hits=memory.lane_cache.lane_hits)
            results.append(result)
            print(f"PASS {sid}/{variant}: exact tensors and six-mode predictions; no disk access",flush=True)
    future = deepcopy(payload)
    focal = next(a for a in future["actors"] if a["track_id"] == future["target_track_id"])
    focal["states"][-1]["time_s"] = .1
    try:
        observed_actors(future)
    except ValueError:
        pass
    else:
        raise AssertionError("Future observation was not rejected")
    try:
        NativePreprocessor(predictor,max_scene_tokens=2).prepare(payload)
    except InputNotReady:
        pass
    else:
        raise AssertionError("Scene resource guard was not enforced")
    report = dict(status="passed",reference_run=str(args.reference_run),
                  reference_manifest_sha256=sha256(manifest_path),device=args.device,
                  checkpoint_sha256=predictor.settings["checkpoint_sha256"],
                  preprocessing_sha256=sha256(Path(inspect.getfile(NativePreprocessor))),
                  map_features_sha256=sha256(Path(inspect.getfile(NativePreprocessor)).with_name("map_features.py")),
                  validator_sha256=sha256(Path(__file__)),
                  reference_adapter_sha256=sha256(args.benchmark_root/"benchmark/original_simpl.py"),
                  guards=dict(future_observation_rejected=True,scene_token_limit_enforced=True),cases=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(report=str(args.output),cases=len(results),status="passed")))


if __name__ == "__main__":
    main()
