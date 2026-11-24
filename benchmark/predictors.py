"""Named predictor adapters sharing the observed-scenario / forecast interface."""
import copy
import json
import math
from pathlib import Path

from .adapters import adapt_scenario
from .runner import ROOT, execute_predictor, file_hash, predictor_provenance
from .scenario import ActorHistory, ActorState, ScenarioInput

PREDICTOR_NAMES = ("simpl_original", "simpl_autoware", "centerline")


def scenario_from_dict(value):
    """Validate observed canonical records without reading any future reference."""
    payload = value.to_dict() if isinstance(value, ScenarioInput) else copy.deepcopy(value)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Expected a schema_version=1 canonical observed scenario")
    sid = payload["scenario_id"]
    if not isinstance(sid, str) or not sid or Path(sid).name != sid or sid in {".", ".."}:
        raise ValueError("Scenario ID must be a directory name")
    if not isinstance(payload["frame_id"], str) or not payload["frame_id"]:
        raise ValueError("Scenario frame must be nonempty")
    count = len(payload["observed_times_s"])
    dt = payload["dt_s"]
    if (not math.isfinite(dt) or dt <= 0 or count < 1 or
            payload["cutoff_timestep"] != count - 1):
        raise ValueError("Invalid observation grid")
    for i, time_s in enumerate(payload["observed_times_s"]):
        if not math.isclose(time_s, (i - count + 1) * dt, abs_tol=1e-8):
            raise ValueError("Observation times must end at zero on the declared grid")
    actors = []
    ids = set()
    for value in payload["actors"]:
        actor = dict(value)
        if actor["track_id"] in ids:
            raise ValueError("Duplicate actor track ID")
        ids.add(actor["track_id"])
        if len(actor["states"]) != count or len(actor["availability"]) != count:
            raise ValueError("Actor history must match the observation grid")
        states = []
        for i, value in enumerate(actor["states"]):
            if bool(actor["availability"][i]) != (value is not None):
                raise ValueError("Observation availability does not match actor states")
            if value is None:
                states.append(None)
                continue
            state = ActorState(**value)
            if state.timestep != i or not math.isclose(state.time_s, payload["observed_times_s"][i], abs_tol=1e-8):
                raise ValueError("Future or misaligned observation")
            if not all(math.isfinite(getattr(state, name)) for name in
                       ("x", "y", "heading_rad", "vx_mps", "vy_mps", "time_s")):
                raise ValueError("Nonfinite observed actor state")
            states.append(state)
        if bool(actor["active_at_cutoff"]) != (states[-1] is not None):
            raise ValueError("active_at_cutoff does not match actor history")
        actor["states"] = tuple(states)
        actor["availability"] = tuple(actor["availability"])
        actors.append(ActorHistory(**actor))
    targets = [actor for actor in actors if actor.is_target]
    egos = [actor for actor in actors if actor.is_ego]
    if (len(targets) != 1 or len(egos) != 1 or
            targets[0].track_id != payload["target_track_id"] or
            egos[0].track_id != payload["ego_track_id"] or
            not targets[0].active_at_cutoff or not egos[0].active_at_cutoff):
        raise ValueError("Expected one active focal target and ego with matching IDs")
    payload["actors"] = tuple(actors)
    payload["observed_times_s"] = tuple(payload["observed_times_s"])
    return ScenarioInput(**payload)


class OriginalPredictorAdapter:
    name = "simpl_original"

    def __init__(self, settings=None, device="cuda", history_steps=None, map_features=None, context_limits=None, map_construction=None, token_padding=None, history_encoding=None):
        from .original_simpl import OriginalSimplPredictor
        self.engine = OriginalSimplPredictor(settings, device, history_steps=history_steps, map_features=map_features, context_limits=context_limits, map_construction=map_construction, token_padding=token_padding, history_encoding=history_encoding)
        self.provenance = {
            "predictor": self.name, "backend": "pytorch", "persistent_model": True,
            "model_settings": self.engine.settings, "upstream": self.engine.provenance,
            "history_ablation": self.engine.history_window.to_dict(),
            "context_ablation": self.engine.context_limits.to_dict(),
            "map_feature_ablation": self.engine.map_feature_spec.to_dict(),
            "history_encoding": self.engine.history_encoding,
            "token_padding": self.engine.token_padding_spec.to_dict(),
            "map_construction": self.engine.map_construction,
            "map_construction_settings": self.engine.map_construction_settings,
            "adapter_sha256": file_hash(ROOT / "benchmark/original_simpl.py"),
            "interface_sha256": file_hash(Path(__file__)), "device": str(self.engine.device),
        }

    def predict(self, scenario):
        scenario = scenario_from_dict(scenario)
        result = self.engine.predict(scenario.to_dict())
        result["diagnostics"]["predictor_name"] = self.name
        return result


class ExecutablePredictorAdapter:
    """Use a verified frozen C++ build, independently of later ROS source edits."""
    def __init__(self, name, config=None, timeout=120):
        if name not in {"simpl_autoware", "centerline"}:
            raise ValueError(f"Unknown C++ predictor: {name}")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Predictor timeout must be positive and finite")
        self.name = name
        self.timeout = timeout
        audit = json.loads((ROOT / "reports/preflight.json").read_text())
        self.config = copy.deepcopy(config if config is not None else audit["config"])
        self.source_parameters = audit["source"]["simpl_ros_parameters"]
        self.executable = ROOT / "build" / ("simpl_adapter" if name == "simpl_autoware" else "centerline_adapter")
        build = predictor_provenance({name: self.executable}, audit)[name]
        if name == "simpl_autoware":
            if file_hash(Path(self.config["paths"]["onnx"])) != audit["checkpoint"]["sha256"]:
                raise ValueError("ONNX checkpoint changed; refresh the checkpoint audit")
        self.provenance = {
            "predictor": name, "backend": "cpp_onnx" if name == "simpl_autoware" else "cpp",
            "persistent_model": False, "build": build, "config": self.config,
            "interface_sha256": file_hash(Path(__file__)),
            "source_policy": "verified compiled snapshot; not rebuilt from current ROS sources",
        }

    def predict(self, scenario):
        scenario = scenario_from_dict(scenario)
        adapted = adapt_scenario(scenario, self.config, self.source_parameters)
        artifact = execute_predictor(self.executable, scenario, self.config, self.timeout, adapted)
        result = artifact["prediction"]
        result["modes"].sort(key=lambda mode: mode["probability"], reverse=True)
        result.setdefault("diagnostics", {}).update(
            predictor_name=self.name, process_wall_ms=artifact["wall_latency_ms"])
        return result


def create_predictor(name, *, config=None, original_settings=None, device="cuda", timeout=120, history_steps=None, map_features=None, context_limits=None, map_construction=None, token_padding=None, history_encoding=None):
    if name == "simpl_original":
        return OriginalPredictorAdapter(original_settings, device, history_steps=history_steps, map_features=map_features, context_limits=context_limits, map_construction=map_construction, token_padding=token_padding, history_encoding=history_encoding)
    if history_encoding is not None:
        raise ValueError("history_encoding applies to simpl_original only")
    if token_padding is not None:
        raise ValueError("token_padding applies to simpl_original only")
    if map_construction is not None:
        raise ValueError("map_construction applies to simpl_original only")
    if context_limits is not None:
        raise ValueError("context_limits applies to simpl_original only")
    if map_features is not None:
        raise ValueError("map_features applies to simpl_original only")
    if history_steps is not None:
        raise ValueError("history_steps applies to simpl_original only")
    if name in {"simpl_autoware", "centerline"}:
        return ExecutablePredictorAdapter(name, config, timeout)
    raise ValueError(f"Unknown predictor {name!r}; choose from {', '.join(PREDICTOR_NAMES)}")


def request_scenario(request):
    """Accept a canonical input.json or the runner's schema_version=1 envelope."""
    if not isinstance(request, dict):
        raise ValueError("Predictor input must be a JSON object")
    if "scenario" in request:
        if request.get("schema_version") != 1:
            raise ValueError("Unsupported predictor request schema_version")
        request = request["scenario"]
    return scenario_from_dict(request)
