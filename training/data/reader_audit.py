"""Compare the offline stream with production ROS callbacks, without inference."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from .bag_reader import input_digest, ros_modules


def upstream_helpers():
    from benchmark.original_simpl import load_upstream, source_manifest
    from benchmark.project_paths import PROJECT_ROOT
    upstream = PROJECT_ROOT/"external/SIMPL"
    provenance = source_manifest(upstream)
    _,dataset,preprocess,_ = load_upstream(upstream)
    return SimpleNamespace(epoch=-1,settings={"checkpoint_sha256":"not_loaded_input_audit_only"},
                           dataset_class=dataset,preproc_class=preprocess),provenance


class RosCallbackParity:
    """A real node, fed synchronously without spinning or publishing forecasts.

    Model loading is replaced with upstream preprocessing helpers, not weights.
    Snapshot capture and worker preparation take the production ROS code paths.
    """
    def __init__(self,config,metadata,helper):
        import rclpy
        import importlib
        self.config,self.modules = config,ros_modules(config)
        node_module = importlib.import_module("simpl_original.node")
        self.compare = importlib.import_module("benchmark.validation.preprocessing_validation").compare
        self.process_request = importlib.import_module("simpl_original.pipeline").process_request
        parameters = {
            "working_frame":config["working_frame"],"inference.enabled":False,
            "preprocess.trigger":"timer","preprocess.map_radius_m":config["map_radius_m"],
            "preprocess.target_track_id":config["target_track_id"],
            "preprocess.max_scene_tokens":config["max_scene_tokens"],
            "preprocess.predict_all_supported_tracks":config["predict_all_supported_tracks"],
            "odometry.twist_in_child_frame":config["odometry_twist_in_child_frame"],
            "map.decoded_cache_size":config["map_cache_size"],
            "map.max_payload_bytes":config["max_map_payload_bytes"],
            "input.tracked_objects_topic":config["topics"]["tracking"],
            "input.odometry_topic":config["topics"]["odometry"],"input.map_topic":config["topics"]["map"]}
        seconds = {"max_gap_ns":"max_interpolation_gap_sec","hold_ns":"max_hold_sec",
                   "retention_ns":"retention_sec","stale_ns":"stale_track_sec",
                   "reuse_gap_ns":"reuse_gap_sec","rewind_ns":"rewind_threshold_sec",
                   "timestamp_tolerance_ns":"timestamp_tolerance_sec"}
        for key,value in config["history"].items():
            parameter = seconds.get(key,{"max_samples":"max_samples_per_track","max_tracks":"max_tracks"}.get(key,key))
            parameters["history."+parameter] = value/1e9 if key in seconds else value
        args = ["--ros-args","--log-level","error","-r","__node:=offline_reader_parity"]
        for key,value in parameters.items():
            args += ["-p",f"{key}:={str(value).lower() if isinstance(value,bool) else value}"]
        rclpy.init(args=args)
        self.node = None
        try:
            with patch.object(node_module,"load_predictor",return_value=helper):
                self.node = node_module.SimplOriginalNode()
            self.offline_features = self.modules["preprocessing"].NativePreprocessor(
                helper,max_scene_tokens=config["max_scene_tokens"],cache_map_features=True)
        except BaseException:
            self.close()
            raise
        n = config["parity_features_per_bag"]
        self.thresholds = [metadata["start_ns"]+int(metadata["duration_ns"]*((i+.5)/n)) for i in range(n)]
        self.snapshots = self.payloads = 0
        self.features = []
        self.feature_not_ready = []

    def close(self):
        import rclpy
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
        if rclpy.ok(): rclpy.shutdown()

    def observe(self,event,frame,processor):
        if event.role in {"tf","tf_static"}:
            for transform in event.message.transforms:
                if event.role == "tf_static": self.node.tf_buffer.set_transform_static(transform,"reference_bag")
                else: self.node.tf_buffer.set_transform(transform,"reference_bag")
        elif event.role == "odometry": self.node.on_odometry(event.message)
        elif event.role == "map": self.node.on_map(event.message)
        elif event.role == "tracking": self.node.on_tracking(event.message)
        if frame is None: return
        snapshot = self.modules["history"].resample_capture(self.node.latest_snapshot)
        self.compare(frame.snapshot,snapshot,"snapshot")
        self.snapshots += 1
        active = self.node.update_map_frame()
        self.compare(frame.active_map,active,"active_map")
        try:
            payload = self.modules["preprocessing"].build_payload(
                snapshot,active,self.config["target_track_id"],self.config["map_radius_m"],
                self.config["predict_all_supported_tracks"])
        except self.modules["preprocessing"].InputNotReady as error:
            if frame.status != "not_ready" or frame.reason != str(error):
                raise AssertionError("Readiness differs from the ROS callback path")
            return
        if frame.status != "ready" or input_digest(payload) != input_digest(frame.payload):
            raise AssertionError("Observed payload differs from the ROS callback path")
        self.payloads += 1
        if len(self.features) >= len(self.thresholds) or event.record_ns < self.thresholds[len(self.features)]:
            return
        request = SimpleNamespace(payload=dict(snapshot=self.node.latest_snapshot,
            active_map=deepcopy(active),inference_enabled=False,
            predict_all_supported_tracks=self.config["predict_all_supported_tracks"]),metrics={})
        reference = self.process_request(request,self.node.feature_preprocessor,None,
            current=lambda request:True,fresh=lambda stamp:True,
            target_id=self.config["target_track_id"],map_radius=self.config["map_radius_m"],publish_all=True)
        try:
            offline = self.offline_features.prepare(frame.payload)
        except self.modules["preprocessing"].InputNotReady as error:
            if reference["status"] != "not_ready" or reference["error"] != str(error):
                raise AssertionError("Feature preparation readiness differs")
            self.feature_not_ready.append(dict(epoch_ns=frame.epoch_ns,reason=str(error)))
            return
        if reference["status"] != "prepared_only":
            raise AssertionError(f"Reference did not prepare inputs: {reference}")
        self.compare(offline.batch,reference["prepared"]["scene"].batch,"batch")
        self.features.append(dict(epoch_ns=frame.epoch_ns,event_index=event.index,
                                  available_record_ns=event.record_ns,input_sha256=input_digest(frame.payload),
                                  actor_shape=list(offline.batch["ACTORS"].shape),
                                  lane_shape=list(offline.batch["LANES"].shape),
                                  actor_track_ids=offline.actor_track_ids,
                                  result="exact_tensor_and_metadata_match"))

    def report(self):
        complete = len(self.features) == len(self.thresholds) and self.payloads > 0
        return dict(status="passed" if complete else "insufficient_prepared_samples",
                    snapshot_matches=self.snapshots,payload_matches=self.payloads,
                    requested_feature_samples=len(self.thresholds),features=self.features,
                    feature_not_ready=self.feature_not_ready,
                    scope="Production ROS callbacks and worker preprocessing, fed the same recorded order without executor scheduling; no weights, inference or DDS replay")
