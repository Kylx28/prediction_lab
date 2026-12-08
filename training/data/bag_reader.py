"""Causal offline original-SIMPL inputs, separate from future label observations.

Events are consumed once in recorded receive-time order. No future TF/map scan,
callback delay, history repair, or model inference is performed. ROS adapters
remain an external dependency from the checked Artemis checkout.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from fnmatch import fnmatch
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

from benchmark.project_paths import PROJECT_ROOT, project_path
from .inventory import discover_bags, fingerprint, metadata_report, schema_check

EXPECTED_TYPES = dict(tracking="autoronto_msgs/msg/TrackedObjectArray",
                      odometry="nav_msgs/msg/Odometry", map="autoronto_msgs/msg/LaneletMapBin",
                      tf="tf2_msgs/msg/TFMessage",tf_static="tf2_msgs/msg/TFMessage")
COMPATIBLE = {"field_layout_match", "compatible_bound_widening", "type_hash_match"}


def load_config(path=None):
    config = json.loads(Path(path or PROJECT_ROOT/"config/training/manual_reader.json").read_text())
    validate_config(config)
    return config


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported reader configuration version")
    if not config.get("bag_patterns") or not all(isinstance(x,str) and x for x in config["bag_patterns"]):
        raise ValueError("Explicit bag_patterns are required")
    if set(config["topics"]) != set(EXPECTED_TYPES) or len(set(config["topics"].values())) != 5:
        raise ValueError("Five distinct tracking/odometry/map/TF topics are required")
    if not config["working_frame"].strip():
        raise ValueError("working_frame cannot be empty")
    if not all(isinstance(topic,str) and topic.startswith("/") for topic in config["topics"].values()):
        raise ValueError("Topic names must be nonempty absolute ROS topics")
    for key in ("origin_stride_ns", "map_cache_size", "max_map_payload_bytes", "max_scene_tokens"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["parity_features_per_bag"]) is not int or config["parity_features_per_bag"] < 1:
        raise ValueError("At least one feature parity sample per bag is required")
    if not math.isfinite(config["map_radius_m"]) or config["map_radius_m"] <= 0:
        raise ValueError("map_radius_m must be finite and positive")
    if config["max_scene_tokens"] < 2:
        raise ValueError("max_scene_tokens must be at least two")
    if type(config["target_track_id"]) is not int or config["target_track_id"] < -1:
        raise ValueError("target_track_id must be -1 or a nonnegative integer")
    for key in ("odometry_twist_in_child_frame","predict_all_supported_tracks"):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")


def ros_modules(config):
    """Reject an accidentally imported second copy of the ROS preprocessing code."""
    root = project_path(config["ros_package"]).resolve(strict=True)
    sys.path.insert(0,str(root))
    package = importlib.import_module("simpl_original")
    if Path(package.__file__).resolve().parent != root/"simpl_original":
        raise ValueError("Another simpl_original package is imported; use a fresh interpreter")
    return {name: importlib.import_module("simpl_original."+name)
            for name in ("history","ros_history","lanelet_map","preprocessing")}


def selected_bags(config):
    selected = [bag for bag in discover_bags(project_path(config["bag_root"]))
                if any(fnmatch(bag["bag_id"],pattern) for pattern in config["bag_patterns"])]
    if not selected:
        raise ValueError("No bags match the configured selection")
    return selected


def input_digest(payload):
    """Cache-only map source aliases are not part of the model input contract."""
    canonical = {k:v for k,v in payload.items() if k != "map_cache_source"}
    return hashlib.sha256(json.dumps(canonical,sort_keys=True,allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class BagEvent:
    index: int
    record_ns: int
    role: str
    message: object


@dataclass(frozen=True)
class CutoffFrame:
    bag_id: str
    event_index: int
    available_record_ns: int
    epoch_ns: int
    reset_index: int
    status: str
    reason: str
    snapshot: dict
    active_map: dict | None
    payload: dict | None


class BagEvents:
    """Streaming, typed messages with schema guards; never preload transforms."""
    def __init__(self, entry, config, *, prediction_topic=None, progress=None):
        import rosbag2_py
        from rosidl_runtime_py.utilities import get_message

        def report(message):
            if progress is not None:
                progress(message)

        validate_config(config)
        self.entry,self.config = entry,deepcopy(config)
        report('Reading bag metadata')
        self.metadata = metadata_report(entry)
        topics = {t["name"]:t for t in self.metadata["topics"]}
        inputs = dict(config["topics"])
        expected = dict(EXPECTED_TYPES)
        if prediction_topic is not None:
            if not prediction_topic.startswith("/") or prediction_topic in inputs.values():
                raise ValueError("The prediction topic must be a distinct absolute ROS topic")
            inputs["prediction"] = prediction_topic
            expected["prediction"] = "autoronto_msgs/msg/PredictedObjectArray"
        missing = [topic for topic in inputs.values()
                   if topic not in topics or not topics[topic]["message_count"]]
        # Some odom-frame bags legitimately have no dynamic TF; static TF is
        # optional too. Required transforms are still checked by sample-time lookup.
        required = [t for role,t in inputs.items() if role in {"tracking","odometry","map","prediction"}]
        if any(t in missing for t in required):
            raise ValueError(f"Bag lacks required nonempty topics: {missing}")
        report('Opening the bag reader')
        self.reader = rosbag2_py.SequentialReader()
        self.reader.open(rosbag2_py.StorageOptions(uri=entry["uri"],storage_id=entry["storage_id"]),
                         rosbag2_py.ConverterOptions("",""))
        report('Checking recorded message schemas')
        definitions = {d.topic_type:d for d in self.reader.get_all_message_definitions()}
        self.schemas,self.message_types,self.roles = {},{},{}
        for role,topic in inputs.items():
            if topic in missing: continue
            declared = topics[topic]["type"]
            if declared != expected[role] or topics[topic]["serialization_format"] != "cdr":
                raise ValueError(f"Unexpected type/serialization for {topic}: {declared}")
            check = schema_check(definitions.get(declared),declared,get_message,
                                 recorded_hash=topics[topic].get("type_hash"),reference_bags=config.get("schema_reference_bags",[]))
            if check["status"] not in COMPATIBLE:
                raise ValueError(f"{topic}: {check['status']}; legacy adapters are deferred")
            self.schemas[role] = check
            self.message_types[topic] = get_message(declared)
            self.roles[topic] = role
        order = rosbag2_py.ReadOrder()
        order.sort_by = rosbag2_py.ReadOrderSortBy.ReceivedTimestamp
        order.reverse = False
        report('Configuring receive order and topic filter')
        self.receive_order_supported = self.reader.set_read_order(order)
        self.reader.set_filter(rosbag2_py.StorageFilter(topics=list(self.roles)))
        self._used = False

    def __iter__(self):
        from rclpy.serialization import deserialize_message
        if self._used: raise ValueError("BagEvents is single-use; create a new reader for another pass")
        self._used = True
        previous = None
        index = 0
        while self.reader.has_next():
            topic,data,record_ns = self.reader.read_next()
            if previous is not None and record_ns < previous:
                raise ValueError("Recorded receive times decreased; refusing noncausal storage order")
            previous = record_ns
            yield BagEvent(index,int(record_ns),self.roles[topic],
                           deserialize_message(data,self.message_types[topic]))
            index += 1


class CausalProcessor:
    """Receive-order ROS adapter state; no labels are ever passed to preprocessing."""
    def __init__(self, bag_id, config, *, prepare_model_input=True):
        from rclpy.duration import Duration
        from tf2_ros import Buffer
        self.config = deepcopy(config)
        validate_config(self.config)
        self.modules = ros_modules(config)
        history = self.modules["history"]
        self.store = history.HistoryStore(history.HistoryConfig(**config["history"]))
        self.buffer = Buffer(cache_time=Duration(nanoseconds=self.store.config.retention_ns+1_000_000_000))
        self.adapter = self.modules["ros_history"].RosHistoryAdapter(
            self.store,self.buffer,config["working_frame"],timeout_sec=0.,
            twist_in_child_frame=config["odometry_twist_in_child_frame"])
        self.map_adapter = self.modules["lanelet_map"].LaneletMapAdapter(
            self.buffer,config["working_frame"],config["map_cache_size"],config["max_map_payload_bytes"])
        self.bag_id = bag_id
        self.prepare_model_input = prepare_model_input
        self.counts = Counter()
        self.errors = Counter()
        self.last_selected_epoch = None
        self.previous_record_ns = None
        self.previous_event_index = -1
        self._label_seen = {}

    def consume(self,event):
        if event.index <= self.previous_event_index or (self.previous_record_ns is not None and
                                                        event.record_ns < self.previous_record_ns):
            raise ValueError("Events must have increasing indices and nondecreasing receive times")
        self.previous_event_index,self.previous_record_ns = event.index,event.record_ns
        self.counts[event.role] += 1
        role,message = event.role,event.message
        labels = []
        if role in {"tf","tf_static"}:
            for transform in message.transforms:
                if role == "tf_static": self.buffer.set_transform_static(transform,"offline_bag")
                else: self.buffer.set_transform(transform,"offline_bag")
        elif role == "odometry":
            self.adapter.odometry(message)
        elif role == "map":
            try:
                self.map_adapter.accept(message)
            except ValueError as error:
                self.errors[str(error)] += 1
            self.map_adapter.update_frame(self.store.epoch_ns)
        elif role == "tracking":
            before = self.store.stats["history_resets"]
            if not self.adapter.tracking(message): return None,labels
            if self.store.stats["history_resets"] != before:
                self.map_adapter.clear_active()
                self.last_selected_epoch = None
                self._label_seen.clear()
            self.map_adapter.update_frame(self.store.epoch_ns)
            labels = self._labels(message,event)
            epoch = self.store.epoch_ns
            if self.last_selected_epoch is not None and epoch-self.last_selected_epoch < self.config["origin_stride_ns"]:
                return None,labels
            self.last_selected_epoch = epoch
            return self._frame(event),labels
        else:
            raise ValueError(f"Unknown event role: {role}")
        return None,labels

    def _labels(self,message,event):
        """A separate stream of first-seen newest accepted tracker positions.

        Repeated historical states do not become extra targets. Future joining,
        discontinuity/quality filtering and six-second availability masks belong
        to scene generation, not this reader.
        """
        labels = []
        for track_message in message.objects:
            key = str(track_message.track_id)
            track = self.store.tracks.get(key)
            if not track or not track.samples: continue
            sample = track.samples[max(track.samples)]
            generation = (self.store.stats["history_resets"],track.floor_ns,key)
            if sample.stamp_ns <= self._label_seen.get(generation,-1): continue
            self._label_seen[generation] = sample.stamp_ns
            labels.append(dict(bag_id=self.bag_id,track_id=key,class_id=track.class_id,
                               frame_id=self.config["working_frame"],observation_time_ns=sample.stamp_ns,
                               available_record_ns=event.record_ns,available_event_index=event.index,
                               tracking_epoch_ns=self.store.epoch_ns,reset_index=generation[0],
                               generation_start_ns=track.floor_ns,x=sample.x,y=sample.y,z=sample.z))
        return labels

    def _frame(self,event):
        if not self.prepare_model_input:
            snapshot = self.store.capture(self.config["working_frame"])
            snapshot.pop("raw_history")
            active = self.map_adapter.active
            if active is not None:
                active = dict(active, metadata=deepcopy(active["metadata"]))
            return CutoffFrame(self.bag_id,event.index,event.record_ns,self.store.epoch_ns,
                               self.store.stats["history_resets"],"observed","",snapshot,active,None)
        snapshot = self.store.snapshot(self.config["working_frame"])
        active = deepcopy(self.map_adapter.active)
        payload,status,reason = None,"ready",""
        try:
            payload = self.modules["preprocessing"].build_payload(
                snapshot,active,self.config["target_track_id"],self.config["map_radius_m"],
                self.config["predict_all_supported_tracks"])
        except self.modules["preprocessing"].InputNotReady as error:
            status,reason = "not_ready",str(error)
        self.counts["selected_cutoffs"] += 1
        self.counts[status] += 1
        return CutoffFrame(self.bag_id,event.index,event.record_ns,self.store.epoch_ns,
                           self.store.stats["history_resets"],status,reason,snapshot,active,payload)

    def report(self):
        return dict(events=dict(self.counts),history=dict(self.store.stats),map=dict(self.map_adapter.stats),
                    errors=dict(self.errors),map_last_error=self.map_adapter.last_error)


class OfflineBagReader:
    def __init__(self,entry,config):
        self.entry,self.config = entry,deepcopy(config)
        self._source_stats = {str(Path(path).resolve()):(Path(path).stat().st_size,Path(path).stat().st_mtime_ns)
                              for path in entry["files"]}
        self.events = BagEvents(entry,config)
        self.processor = CausalProcessor(entry["bag_id"],config)
        self.label_observations = 0

    def frames(self,*,label_sink=None,observer=None):
        """Yield detached inputs; labels go to a distinct optional sink only."""
        for event in self.events:
            frame,labels = self.processor.consume(event)
            if label_sink:
                for label in labels: label_sink(label)
            self.label_observations += len(labels)
            if observer: observer(event,frame,self.processor)
            if frame is not None: yield frame

    def provenance(self):
        root = project_path(self.config["ros_package"])
        source = [Path(__file__),Path(__file__).with_name("inventory.py"),
                  PROJECT_ROOT/"benchmark/project_paths.py",
                  PROJECT_ROOT/"benchmark/validation/preprocessing_validation.py"]
        source += [Path(__file__).with_name("reader_audit.py"),PROJECT_ROOT/"scripts/audit_manual_bag_reader.py"]
        source += [root/"simpl_original"/(name+".py") for name in (
            "geometry","history","ros_history","lanelet_map","preprocessing","map_features",
            "pipeline","node")]
        fingerprints = [fingerprint(path,"full") for path in self.entry["files"]]
        for value in fingerprints:
            path = Path(value["path"])
            actual = path.stat()
            if self._source_stats[str(path.resolve())] != (actual.st_size,actual.st_mtime_ns):
                raise ValueError(f"Source bag changed during reading/hashing: {path}")
        return dict(bag_id=self.entry["bag_id"],bag_uri=self.entry["uri"],
                    source_files=fingerprints,source_unchanged_during_read=True,
                    source_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in source},
                    schemas=self.events.schemas,metadata=self.events.metadata,
                    receive_order_supported=self.events.receive_order_supported,
                    input_policy="Immediate tracking callback; stable recorded receive order; only previously received messages; source-time history sampling with ROS tolerance; no retrospective updates",
                    label_policy="Separate first-seen newest accepted tracker positions; not joined to inputs",
                    training_ready=False,statistics=self.processor.report(),label_observations=self.label_observations)
