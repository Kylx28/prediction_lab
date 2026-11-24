"""Experiment 6: checkpoint provenance and architecture evidence, without retraining."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .runner import ROOT, file_hash, write_json


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def canonical_parameter(name):
    if name.startswith("encoder."):
        return name[len("encoder."):]
    if name.startswith("decoder."):
        return "pred_net." + name[len("decoder."):]
    return name.removeprefix("module.")


def node_module(name):
    parts = name.strip("/").split("/")[:-1]
    if parts and parts[0] == "encoder":
        parts = parts[1:]
    if parts and parts[0] == "decoder":
        parts[0] = "pred_net"
    result = []
    for part in parts:
        if result and part.startswith(result[-1] + "."):
            result[-1] = part
        else:
            result.append(part)
    return ".".join(result)


def export_inventory(path):
    import onnx
    from onnx import numpy_helper
    model = onnx.load(path)
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
              for v in [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]}
    consumers = defaultdict(list)
    producers = {}
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            consumers[name].append((node, i))
        for name in node.output:
            producers[name] = node
    items = []
    for tensor in model.graph.initializer:
        array = numpy_helper.to_array(tensor)
        candidates = []
        if tensor.name.startswith(("encoder.", "decoder.")):
            candidates.append({"name": canonical_parameter(tensor.name), "transpose": False})
        for node, i in consumers[tensor.name]:
            if node.op_type in {"MatMul", "Gemm", "Conv", "LayerNormalization"} and i > 0:
                candidates.append({"name": node_module(node.name) + (".weight" if i == 1 else ".bias"),
                                   "transpose": node.op_type == "MatMul" and array.ndim == 2})
        items.append({"name": tensor.name, "shape": list(array.shape), "dtype": str(array.dtype),
                      "elements": int(array.size), "sha256": array_hash(array),
                      "transpose_sha256": array_hash(array.T) if array.ndim == 2 else None,
                      "nonconstant": bool(array.size > 1 and np.std(array.astype(float)) > 1e-8),
                      "candidates": candidates,
                      "consumers": [{"name": n.name, "op": n.op_type, "input_index": i}
                                    for n, i in consumers[tensor.name]]})
    attention = []
    for node in model.graph.node:
        if node.op_type == "Softmax" and "fusion" in node.name:
            parent = producers[node.input[0]]
            attention.append({"name": node.name, "logits_shape": shapes.get(node.input[0]),
                              "query_shape": shapes.get(parent.input[0]),
                              "key_shape": shapes.get(parent.input[1]), "logits_producer": parent.op_type})
    return {"model_sha256": file_hash(Path(path)),
            "producer": {"name": model.producer_name, "version": model.producer_version},
            "metadata": {v.key: v.value for v in model.metadata_props},
            "inputs": {v.name: shapes[v.name] for v in model.graph.input},
            "outputs": {v.name: shapes[v.name] for v in model.graph.output},
            "opsets": [{"domain": v.domain, "version": v.version} for v in model.opset_import],
            "initializers": items, "initializer_elements": sum(v["elements"] for v in items),
            "attention": attention,
            "fpn_levels": sorted({n.name.split("actor_net/groups.")[1].split("/")[0]
                                   for n in model.graph.node if "actor_net/groups." in n.name})}


def compare_state(inventory, state):
    """Compare learned tensors; exclude constant buffers and constant-valued weights."""
    fingerprints = defaultdict(list)
    arrays = {canonical_parameter(name): t.detach().cpu().numpy() for name, t in state.items()}
    for name, array in arrays.items():
        if name.endswith(("weight", "bias")) and array.size > 1 and np.std(array.astype(float)) > 1e-8:
            fingerprints[(tuple(array.shape), array_hash(array))].append(name)
    compatible, exact_named, exact_any, incompatible = set(), set(), [], []
    for item in inventory["initializers"]:
        if not item["nonconstant"]:
            continue
        matches = list(fingerprints.get((tuple(item["shape"]), item["sha256"]), []))
        if len(item["shape"]) == 2:
            matches.extend(fingerprints.get((tuple(reversed(item["shape"])), item["transpose_sha256"]), []))
        if matches:
            exact_any.append({"onnx_name": item["name"], "checkpoint_names": sorted(set(matches))})
        for candidate in item["candidates"]:
            name = candidate["name"]
            if name not in arrays or not name.endswith(("weight", "bias")):
                continue
            expected = tuple(reversed(item["shape"])) if candidate["transpose"] else tuple(item["shape"])
            if tuple(arrays[name].shape) != expected:
                incompatible.append({"name": name, "checkpoint_shape": list(arrays[name].shape),
                                     "onnx_parameter_shape": list(expected)})
                continue
            compatible.add(name)
            digest = item["transpose_sha256"] if candidate["transpose"] else item["sha256"]
            if array_hash(arrays[name]) == digest:
                exact_named.add(name)
    return {"compatible_named_nonconstant_tensors": len(compatible),
            "exact_named_nonconstant_matches": len(exact_named),
            "exact_matches_any_name_or_linear_transpose": exact_any,
            "exact_named_matches": sorted(exact_named),
            "shape_incompatibilities": incompatible,
            "comparable_names": sorted(compatible),
            "interpretation": "Weight identity check, not a measure of model quality or proof of training data."}


def public_evidence(source_dir, output_dir):
    sources = json.loads((source_dir / "public_sources.json").read_text())
    snapshot_dir = output_dir / "sources"
    snapshot_dir.mkdir(exist_ok=True)
    result = {}
    for name, source in sources.items():
        if "error" in source:
            result[name] = source
            continue
        path = Path(source["snapshot"])
        if file_hash(path) != source["sha256"]:
            raise ValueError(f"Public evidence snapshot changed: {name}")
        destination = snapshot_dir / path.name
        destination.write_bytes(path.read_bytes())
        result[name] = {**source, "snapshot": str(destination)}
    return result


def run(output_dir, public_sources, onnx_python):
    import torch
    from .original_simpl import OriginalSimplPredictor
    output_dir = Path(output_dir).resolve()
    if (output_dir / "report.json").exists():
        raise ValueError("Audit report exists; use a new --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(json.loads((ROOT / "config/experiment.json").read_text())["paths"]["onnx"])
    subprocess.run([str(onnx_python), str(ROOT / "scripts/audit_training_provenance.py"),
                    "--export-only", "--output-dir", str(output_dir)], check=True)
    inventory = json.loads((output_dir / "onnx_inventory.json").read_text())
    sources = public_evidence(Path(public_sources).resolve(), output_dir)
    predictor = OriginalSimplPredictor(device="cpu")
    config = sys.modules["_original_av2_config"].AdvCfg()
    checkpoint = torch.load(predictor.checkpoint, map_location="cpu", weights_only=False)
    opt = checkpoint.get("opt_state", {})
    optimizer_steps = sorted({float(v["step"]) for v in opt.get("state", {}).values() if "step" in v})
    optimizer_groups = [{k: v for k, v in g.items() if k != "params"} | {"parameter_tensors": len(g.get("params", []))}
                        for g in opt.get("param_groups", [])]
    checkpoints = []
    for path in sorted(predictor.checkpoint.parent.glob("*.tar")):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        checkpoints.append({"path": str(path), "sha256": file_hash(path), "saved_epoch": saved.get("epoch"),
                            "comparison": compare_state(inventory, saved["state_dict"])})
    tensors = {v["name"]: v for v in inventory["initializers"]}
    basis = tensors.get("decoder.mat_T")
    if not basis:
        raise ValueError("Expected identifiable Bezier basis in Autoware export")
    auto_arch = {"actor_channels": inventory["inputs"]["actor"][1],
                 "history_slots": inventory["inputs"]["actor"][2],
                 "map_channels": inventory["inputs"]["lane"][2],
                 "map_point_slots": inventory["inputs"]["lane"][1],
                 "future_slots": inventory["outputs"]["pred_trajs"][2],
                 "modes": inventory["outputs"]["pred_scores"][1],
                 "fpn_scales": len(inventory["fpn_levels"]),
                 "fusion_layers": len(inventory["attention"]),
                 "attention_heads": inventory["attention"][0]["query_shape"][-3],
                 "head_width": inventory["attention"][0]["query_shape"][-1],
                 "embedding_width": inventory["attention"][0]["query_shape"][-3] * inventory["attention"][0]["query_shape"][-1],
                 "bezier_order": basis["shape"][1] - 1,
                 "evidence": "direct input/output shapes, weight shapes and inferred ONNX attention shapes; not training configuration"}
    # A weight-only experiment requires compatible parameter shapes. Demonstrate
    # the incompatibility without changing any checkpoint or evaluated model.
    candidate_config = dict(predictor.net_config, in_actor=auto_arch["actor_channels"],
                            in_lane=auto_arch["map_channels"], g_obs_len=auto_arch["history_slots"],
                            g_pred_len=auto_arch["future_slots"])
    candidate = predictor.network_class(candidate_config, torch.device("cpu"))
    errors = []
    for name, value in checkpoint["state_dict"].items():
        if name in candidate.state_dict() and value.shape != candidate.state_dict()[name].shape:
            errors.append({"parameter": name, "original_shape": list(value.shape),
                           "export_width_configuration_shape": list(candidate.state_dict()[name].shape)})
    try:
        candidate.load_state_dict(checkpoint["state_dict"], strict=True)
        compatible = True
    except RuntimeError:
        compatible = False
    local_dir = model_path.parent
    local_checkpoints = [str(p) for p in local_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".ckpt", ".tar"}]
    hub = json.loads(Path(sources["huggingface_pinned"]["snapshot"]).read_text())
    published_files = [p["rfilename"] for p in hub["siblings"]]
    public_checkpoints = [p for p in published_files if Path(p).suffix.lower() in {".pt", ".pth", ".ckpt", ".tar"}]
    report = {
        "experiment": "training_checkpoint_and_export_provenance",
        "status": "audit_complete_with_unavailable_controls",
        "public_sources": sources,
        "autoware": {"model_path": str(model_path), "model_sha256": inventory["model_sha256"],
                     "published_revision": hub["sha"], "published_files": published_files,
                     "local_preexport_checkpoints": local_checkpoints,
                     "published_preexport_checkpoints": public_checkpoints,
                     "architecture": auto_arch, "export_producer": inventory["producer"],
                     "embedded_metadata": inventory["metadata"],
                     "training_data": {"status": "not_publicly_documented", "source": "model_card"},
                     "training_configuration": {"status": "not_publicly_documented", "source": "model_card"},
                     "training_cadence": {"status": "unverified", "note": "Deployment output dt is not proof of training cadence."},
                     "export_training_version_note": "ONNX producer version identifies export tooling, not the training framework version."},
        "original": {"checkpoint": str(predictor.checkpoint), "sha256": file_hash(predictor.checkpoint),
                     "checkpoint_keys": list(checkpoint), "saved_epoch": checkpoint.get("epoch"),
                     "optimizer_step_values": optimizer_steps, "optimizer_groups": optimizer_groups,
                     "parameter_count": sum(p.numel() for p in predictor.model.parameters()),
                     "strict_load_with_reference_config": True, "upstream": predictor.provenance,
                     "architecture": predictor.net_config, "reference_loss_config": config.get_loss_cfg(),
                     "reference_optimizer_config": config.get_opt_cfg(),
                     "training_data_evidence": "Released AV2-specific checkpoint and AV2 reference pipeline; exact training data snapshot not embedded.",
                     "actual_training_arguments": "not embedded; public single-GPU and DDP scripts differ",
                     "reference_config_warning": "Reference loss/augmentation/scripts are available, but exact run settings are not stored in this checkpoint."},
        "weight_fingerprints": checkpoints,
        "weight_only_control": {"compatible": compatible, "shape_mismatches": errors,
                                "status": "unavailable_without_matching_model_definition_and_checkpoint"},
        "autoware_pytorch_to_onnx_parity": {"status": "not_run", "reason": "No original pre-export Autoware checkpoint/model definition among inspected local/published artifacts."},
        "retraining": {"status": "not_run", "reason": "Exact Autoware training configuration and dataset provenance are unavailable; this audit does not substitute uncontrolled retraining."},
        "conclusion": "Checkpoints and feature interfaces differ; the remaining evaluation gap cannot be attributed to training quality alone from the available artifacts.",
        "needed_to_finish_controlled_comparison": ["Autoware pre-export PyTorch checkpoint", "Exact model definition and export script", "Training dataset/version, cadence, preprocessing, loss, augmentation and optimization configuration"],
        "audit_sources": {str(p.relative_to(ROOT)): file_hash(p) for p in [ROOT / "benchmark/training_provenance.py", ROOT / "scripts/audit_training_provenance.py"]},
    }
    write_json(output_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--public-sources", type=Path, default=ROOT / "reports/training_experiment_6")
    parser.add_argument("--onnx-python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--export-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        config = json.loads((ROOT / "config/experiment.json").read_text())
        write_json(args.output_dir / "onnx_inventory.json", export_inventory(config["paths"]["onnx"]))
        return
    report = run(args.output_dir, args.public_sources, args.onnx_python)
    print(json.dumps({"report": str(args.output_dir.resolve() / "report.json"), "status": report["status"],
                      "same_shape_weight_control": report["weight_only_control"]["compatible"],
                      "autoware_export_parity": report["autoware_pytorch_to_onnx_parity"]["status"]}, indent=2))


if __name__ == "__main__":
    main()
