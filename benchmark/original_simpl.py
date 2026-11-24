"""Original SIMPL AV2 checkpoint, using the pinned upstream feature pipeline."""
from contextlib import redirect_stdout
import importlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from .runner import ROOT, file_hash, validate_prediction
from .history_ablation import HistoryWindow, apply_history_window
from .map_ablation import MapFeatures, apply_map_features
from .context_ablation import ContextLimits, apply_context_limits
from .autoware_map import apply_autoware_map, construction_settings
from .token_padding import TokenPadding, apply_token_padding
from .history_encoding import apply_history_encoding
from .project_paths import model_settings

PINNED_COMMIT = "2a33314c92f42feee2b1b1b863f394672cd23eca"
COMPATIBILITY_PATCHES = {
    "utils/utils.py": {"import imp\n": "# Unused imp import removed for Python 3.12.\n"},
    "simpl/simpl.py": {"from fractions import gcd": "from math import gcd"},
    "data_av2/av2_preprocess.py": {"import init_path": "# Upstream root is configured by the adapter."},
}


def source_manifest(upstream):
    upstream = Path(upstream).resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != PINNED_COMMIT:
        raise ValueError(f"Expected upstream revision {PINNED_COMMIT}; found {revision}")
    files = subprocess.check_output(["git", "-C", str(upstream), "ls-files", "*.py"], text=True).splitlines()
    dirty = subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty.strip():
        raise ValueError("Upstream checkout has tracked modifications; use the pinned clean checkout")
    return {"path": str(upstream), "commit": revision,
            "python_sha256": {name: file_hash(upstream / name) for name in files},
            "compatibility_patches": COMPATIBILITY_PATCHES}


def load_module(name, path, replacements=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    source = path.read_text()
    for old, new in (replacements or {}).items():
        if source.count(old) != 1:
            raise ValueError(f"Compatibility patch no longer matches {path}: {old!r}")
        source = source.replace(old, new)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def load_upstream(upstream):
    upstream = Path(upstream).resolve()
    sys.path.insert(0, str(upstream))
    importlib.import_module("utils")
    load_module("utils.utils", upstream / "utils/utils.py", COMPATIBILITY_PATCHES["utils/utils.py"])
    importlib.import_module("simpl")
    network = load_module("simpl.simpl", upstream / "simpl/simpl.py", COMPATIBILITY_PATCHES["simpl/simpl.py"])
    dataset = importlib.import_module("simpl.av2_dataset")
    preproc = load_module("_original_av2_preprocess", upstream / "data_av2/av2_preprocess.py",
                          COMPATIBILITY_PATCHES["data_av2/av2_preprocess.py"])
    config = load_module("_original_av2_config", upstream / "config/simpl_av2_cfg.py")
    return network.Simpl, dataset.AV2Dataset, preproc.ArgoPreprocAV2, config.AdvCfg().get_net_cfg()


def observed_scenario(payload):
    """Construct upstream records from observed-only canonical input, never a dataset path."""
    from av2.datasets.motion_forecasting.data_schema import ObjectType, TrackCategory
    if payload["cutoff_timestep"] != 49 or len(payload["observed_times_s"]) != 50 or payload["dt_s"] != 0.1:
        raise ValueError("Original AV2 checkpoint requires 50 observed slots at 0.1 s")
    tracks = []
    for actor in payload["actors"]:
        if len(actor["states"]) != 50:
            raise ValueError("Actor history must have exactly 50 slots")
        states = []
        for i, state in enumerate(actor["states"]):
            if state is None:
                continue
            if state["timestep"] != i or state["time_s"] > 0:
                raise ValueError("Future or misaligned observation supplied to original predictor")
            values = [state[k] for k in ("x", "y", "heading_rad", "vx_mps", "vy_mps")]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite observed state")
            states.append(SimpleNamespace(timestep=i, position=(values[0], values[1]),
                                          heading=values[2], velocity=(values[3], values[4]), observed=True))
        tracks.append(SimpleNamespace(track_id=actor["track_id"], object_type=ObjectType(actor["object_type"]),
                                      category=TrackCategory(actor["category"]), object_states=states))
    return SimpleNamespace(scenario_id=payload["scenario_id"], city_name=payload["city"],
                           focal_track_id=payload["target_track_id"], tracks=tracks,
                           timestamps_ns=np.arange(50, dtype=np.int64) * 100_000_000)


class OriginalSimplPredictor:
    def __init__(self, settings=None, device="cuda", history_steps=None, map_features=None, context_limits=None, map_construction=None, token_padding=None, history_encoding=None):
        import torch
        settings = model_settings(settings or json.loads((ROOT / "config/original_model.json").read_text()))
        self.history_window = HistoryWindow(settings.get("history_steps", 48) if history_steps is None else history_steps)
        self.map_feature_spec = MapFeatures(settings.get("map_features", "full") if map_features is None else map_features)
        self.context_limits = ContextLimits(**(settings.get("context_limits", {}) if context_limits is None else context_limits))
        self.map_construction = settings.get("map_construction", "native") if map_construction is None else map_construction
        if self.map_construction not in {"native", "autoware"}:
            raise ValueError("map_construction must be native or autoware")
        if self.map_construction == "autoware" and self.map_feature_spec.mode != "geometry-only":
            raise ValueError("Autoware map construction requires --map-features geometry-only")
        self.map_construction_settings = construction_settings() if self.map_construction == "autoware" else None
        self.token_padding_spec = TokenPadding(settings.get("token_padding", "none") if token_padding is None else token_padding,
                                               settings.get("padding_actor_capacity", 50), settings.get("padding_map_capacity", 300))
        self.history_encoding = settings.get("history_encoding", "native") if history_encoding is None else history_encoding
        if self.history_encoding not in {"native", "autoware"}:
            raise ValueError("history_encoding must be native or autoware")
        self.settings = dict(settings, history_encoding=self.history_encoding, token_padding=self.token_padding_spec.mode, token_padding_policy=self.token_padding_spec.to_dict(), map_construction=self.map_construction, map_construction_settings=self.map_construction_settings, context_limits={k: getattr(self.context_limits, k) for k in ContextLimits.__dataclass_fields__}, history_steps=self.history_window.steps, map_features=self.map_feature_spec.mode,
                             history_ablation=not self.history_window.native)
        self.upstream = Path(settings["upstream"])
        self.provenance = source_manifest(self.upstream)
        self.checkpoint = Path(settings["checkpoint"])
        if file_hash(self.checkpoint) != settings["checkpoint_sha256"]:
            raise ValueError("Original checkpoint hash mismatch")
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; pass --device cpu for CPU execution")
        self.device = torch.device(device)
        torch.set_num_threads(1)
        torch.manual_seed(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.network_class, self.dataset_class, self.preproc_class, self.net_config = load_upstream(self.upstream)
        self.model = self.network_class(self.net_config, self.device).to(self.device)
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.eval()
        self.epoch = checkpoint.get("epoch")
        self.calls = 0

    def prepare(self, payload):
        import pandas as pd
        from av2.map.map_api import ArgoverseStaticMap
        scenario = observed_scenario(payload)
        # Run upstream preprocessing in test mode: it never receives future annotations.
        args = SimpleNamespace(debug=False, viz=False, mode="test", obs_len=50, pred_len=60)
        with tempfile.TemporaryDirectory(prefix="original-simpl-features-") as directory:
            directory = Path(directory)
            map_path = directory / f"log_map_archive_{payload['scenario_id']}.json"
            map_path.write_text(json.dumps(payload["map_geometry"]))
            static_map = ArgoverseStaticMap.from_json(map_path)
            rows, headers = self.preproc_class(args).process(payload["scenario_id"], scenario, static_map)
            dataframe = pd.DataFrame(rows, columns=headers)
            feature_dir = directory / "features"
            feature_dir.mkdir()
            dataframe.to_pickle(feature_dir / "scenario.pkl")
            with redirect_stdout(io.StringIO()):
                dataset = self.dataset_class(str(feature_dir), mode="test", obs_len=50, pred_len=60, aug=False)
                sample = dataset[0]
                construction_metadata = {"mode": "native"}
                if self.map_construction == "autoware":
                    sample, construction_metadata = apply_autoware_map(sample, payload, dataset, self.map_construction_settings)
                sample, context_metadata = apply_context_limits(sample, self.context_limits)
                sample, history_metadata = apply_history_window(sample, self.history_window)
                batch = dataset.collate_fn([sample])
                batch["HISTORY_ABLATION"] = history_metadata
                batch["CONTEXT_ABLATION"] = context_metadata
                batch["MAP_CONSTRUCTION"] = construction_metadata
        if sample["TRAJS"]["TRAJS_TID"][0] != payload["target_track_id"]:
            raise ValueError("Upstream focal actor does not match requested target")
        if tuple(batch["ACTORS"].shape[1:]) != (14, 48) or tuple(batch["LANES"].shape[1:]) != (10, 16):
            raise ValueError("Unexpected upstream feature shapes")
        batch, map_metadata = apply_map_features(batch, self.map_feature_spec)
        batch["MAP_FEATURE_ABLATION"] = map_metadata
        batch, encoding_metadata = apply_history_encoding(batch, payload, self.history_window, self.history_encoding)
        batch["HISTORY_ENCODING"] = encoding_metadata
        batch, padding_metadata = apply_token_padding(batch, self.token_padding_spec)
        batch["TOKEN_PADDING"] = padding_metadata
        return batch

    def predict(self, payload):
        import torch
        started = time.perf_counter()
        batch = self.prepare(payload)
        prepared = time.perf_counter()
        model_input = self.model.pre_process(batch)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        transferred = time.perf_counter()
        with torch.inference_mode():
            output = self.model.post_process(self.model(model_input))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        inferred = time.perf_counter()
        local = output["traj_pred"][0].detach().cpu().numpy()
        probabilities = output["prob_pred"][0].detach().cpu().numpy()
        rotation = batch["ROT"][0].numpy()
        origin = batch["ORIG"][0].numpy()
        world = local @ rotation.T + origin
        order = np.argsort(-probabilities, kind="stable")
        result = {
            "scenario_id": payload["scenario_id"], "target_track_id": payload["target_track_id"],
            "frame_id": payload["frame_id"], "dt_s": 0.1, "start_offset_s": 0.1, "status": "ok",
            "modes": [{"probability": float(probabilities[i]), "xy_m": world[i].tolist()} for i in order],
            "diagnostics": {"variant": "simpl_original_av2", "upstream_commit": PINNED_COMMIT,
                            "checkpoint_sha256": self.settings["checkpoint_sha256"], "device": str(self.device),
                            "actor_tensor_shape": list(batch["ACTORS"].shape),
                            "lane_tensor_shape": list(batch["LANES"].shape),
                            "observed_steps": 50, "encoder_steps": 48, "encoder_history_span_s": 4.7,
                            "history_ablation": batch["HISTORY_ABLATION"],
                            "context_ablation": batch["CONTEXT_ABLATION"],
                            "history_encoding": batch["HISTORY_ENCODING"],
                            "token_padding": batch["TOKEN_PADDING"],
                            "map_construction": batch["MAP_CONSTRUCTION"],
                            "map_features": self.map_feature_spec.mode,
                            "map_feature_ablation": batch["MAP_FEATURE_ABLATION"],
                            "preprocess_ms": (prepared - started) * 1000,
                            "transfer_ms": (transferred - prepared) * 1000,
                            "inference_ms": (inferred - transferred) * 1000,
                            "callback_ms": (time.perf_counter() - started) * 1000,
                            "first_inference": self.calls == 0},
        }
        self.calls += 1
        validate_prediction(result, SimpleNamespace(**{k: payload[k] for k in (
            "scenario_id", "target_track_id", "frame_id", "dt_s")}),
            {"protocol": {"forecast_steps": 60}})
        if not np.isclose(sum(m["probability"] for m in result["modes"]), 1, atol=1e-5):
            raise ValueError("Original mode probabilities do not sum to one")
        return result
