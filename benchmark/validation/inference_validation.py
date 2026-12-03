"""Validate focal parity, independent nonfocal transforms, and ROS wire output."""
import argparse
import json
import inspect
from pathlib import Path

from rclpy.serialization import deserialize_message,serialize_message
from autoronto_msgs.msg import PredictedObjectArray

from simpl_original.inference import NativeInference
from simpl_original.model_loader import ModelConfig,load_predictor
from simpl_original.output import prediction_message
from simpl_original.preprocessing import NativePreprocessor
from .preprocessing_validation import sha256


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run",type=Path,default=root/"runs/original_av2_native_1000")
    parser.add_argument("--benchmark-root",type=Path,default=root)
    parser.add_argument("--upstream-path",type=Path,default=root/"external/SIMPL")
    parser.add_argument("--checkpoint-path",type=Path,default=root/"external/SIMPL/saved_models/simpl_av2_bezier_ckpt-fix.tar")
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    import numpy as np
    import torch
    manifest_path = args.reference_run/"run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    predictor = load_predictor(ModelConfig(checkpoint_path=str(args.checkpoint_path),device=args.device))
    from .preprocessing_validation import load_external_reference
    reference_predictor = load_external_reference(predictor, args.benchmark_root, args.upstream_path)
    preprocessor,engine = NativePreprocessor(predictor),NativeInference(predictor)
    rows = []
    labels = dict(vehicle="car",bus="bus",pedestrian="pedestrian",cyclist="bicycle",motorcyclist="motorcycle")
    for sid in manifest["definition"]["scenario_ids"][:3]:
        directory = args.reference_run/"scenarios"/sid
        completion = json.loads((directory/"completion.json").read_text())
        input_path = directory/"input.json"
        if completion["run_signature"] != manifest["signature"] or sha256(input_path) != completion["files"]["input.json"]:
            raise ValueError("Reference artifact integrity check failed")
        payload = json.loads(input_path.read_text())
        scene = preprocessor.prepare(payload)
        forecast = engine.infer(scene)
        reference = reference_predictor.predict(payload)
        order = np.argsort(-forecast.probabilities[0],kind="stable")
        focal_xy = forecast.xy_m[0][order]
        reference_xy = np.asarray([m["xy_m"] for m in reference["modes"]])
        np.testing.assert_array_equal(forecast.probabilities[0][order],
                                      np.asarray([m["probability"] for m in reference["modes"]]))
        np.testing.assert_allclose(focal_xy,reference_xy,rtol=0,atol=1e-5)
        # Independent CPU Torch transform, as used by upstream av2_visualizer.py.
        batch = scene.batch
        with torch.inference_mode():
            raw = predictor.model(predictor.model.pre_process(batch))
        np.testing.assert_array_equal(forecast.probabilities,raw[0][0].detach().cpu().numpy())
        local = raw[1][0].detach().cpu()
        trajs = batch["TRAJS"][0]
        independent = []
        for paths,center,vector in zip(local,trajs["TRAJS_CTRS"],trajs["TRAJS_VECS"]):
            theta = np.arctan2(vector[1].item(),vector[0].item())
            rotation = torch.tensor([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]],dtype=paths.dtype)
            world = (paths @ rotation.T + center) @ batch["ROT"][0].T + batch["ORIG"][0]
            independent.append(world.numpy())
        independent = np.stack(independent)
        np.testing.assert_allclose(forecast.xy_m,independent,rtol=1e-6,atol=1e-4)
        snapshot = dict(epoch_ns=5_000_000_000,frame_id=payload["frame_id"],actors=[])
        for actor in payload["actors"]:
            if actor["track_id"] == "AV":
                continue
            snapshot["actors"].append(dict(track_id=actor["track_id"],class_id=labels.get(actor["object_type"],"unknown"),
                                            size=[1.,1.,1.],states=actor["states"],
                                            active_at_cutoff=actor["states"][-1] is not None))
        message,omitted = prediction_message(forecast,snapshot,target_track_id=payload["target_track_id"])
        wire = deserialize_message(serialize_message(message),PredictedObjectArray)
        assert wire.header.frame_id == payload["frame_id"] and wire.header.stamp.sec == 5
        for obj in wire.objects:
            index = forecast.actor_track_ids.index(str(obj.track_id))
            ranks = np.argsort(-forecast.probabilities[index],kind="stable")
            assert len(obj.trajectories) == 6
            for trajectory,mode in zip(obj.trajectories,ranks):
                assert len(trajectory.states) == 61 and abs(trajectory.dt-.1) < 1e-7
                np.testing.assert_array_equal(np.asarray([[s.x,s.y] for s in trajectory.states[1:]],dtype=np.float32),
                                              forecast.xy_m[index,mode].astype(np.float32))
        row = dict(scenario_id=sid,raw_actor_count=len(scene.actor_track_ids),
                   focal_position_max_abs_m=float(np.max(np.abs(focal_xy-reference_xy))),
                   all_actor_coordinate_max_abs_m=float(np.max(np.abs(forecast.xy_m-independent))),
                   published_ids=[o.track_id for o in wire.objects],omitted=omitted,
                   input_sha256=sha256(input_path),
                   six_modes_per_object=True,states_per_mode=61,dt_s=.1,wire_roundtrip="passed")
        rows.append(row)
        print(f"PASS {sid}: focal parity; {len(scene.actor_track_ids)} actor transforms; {len(wire.objects)} ROS objects",flush=True)
    base = Path(inspect.getfile(NativeInference)).parent
    report = dict(status="passed",checkpoint_sha256=predictor.settings["checkpoint_sha256"],device=args.device,
                  reference_run=str(args.reference_run),reference_manifest_sha256=sha256(manifest_path),
                  sources={**{name:sha256(base/name) for name in ("inference.py","output.py","preprocessing.py")},
                           "inference_validation.py":sha256(Path(__file__))},
                  cases=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(status="passed",report=str(args.output))))


if __name__ == "__main__":
    main()
