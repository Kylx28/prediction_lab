"""Read-only bag inventory with explicitly preliminary tracking statistics.

No scene extraction, model inference, splitting, or training happens here. ROS
imports are deferred so discovery and statistics can be tested without ROS.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fnmatch import fnmatch
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

import yaml

from benchmark.project_paths import PROJECT_ROOT, project_path

NSEC = 1_000_000_000


def discover_bags(root):
    """Group metadata-managed split files and deduplicate standalone MCAPs."""
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Bag root is not a directory: {root}")
    entries, consumed = [], set()
    for metadata in sorted(root.rglob("metadata.yaml")):
        info = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]
        files = [(metadata.parent / p).resolve() for p in info.get("relative_file_paths", [])]
        if not files:
            files = sorted(p.resolve() for p in metadata.parent.glob("*.mcap"))
        if any(p in consumed for p in files):
            raise ValueError(f"Overlapping bag metadata: {metadata}")
        entries.append(dict(uri=str(metadata.parent.resolve()), metadata=str(metadata.resolve()),
                            files=[str(p) for p in files], storage_id=info.get("storage_identifier", "mcap")))
        consumed.update(files)
    for file in sorted(root.rglob("*.mcap")):
        file = file.resolve()
        if file not in consumed:
            entries.append(dict(uri=str(file), metadata=None, files=[str(file)], storage_id="mcap"))
            consumed.add(file)
    for entry in entries:
        uri = Path(entry["uri"])
        # A raw file and a metadata directory have the same stable relative bag ID.
        relative = uri.relative_to(root)
        entry["bag_id"] = str(relative.with_suffix("") if uri.suffix == ".mcap" else relative)
    return sorted(entries, key=lambda e: e["bag_id"])


def fingerprint(path, mode="sampled"):
    """Full SHA is opt-in; a bounded fingerprint must never be called a full hash."""
    path = Path(path)
    stat = path.stat()
    result = dict(path=str(path), size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, hash_mode=mode)
    if mode == "none":
        return result
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if mode == "full":
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
            result["sha256"] = digest.hexdigest()
        elif mode == "sampled":
            size = 1024*1024
            offsets = sorted({0, max(0, stat.st_size//2-size//2), max(0, stat.st_size-size)})
            digest.update(str(stat.st_size).encode())
            for offset in offsets:
                stream.seek(offset)
                digest.update(str(offset).encode()+b":")
                digest.update(stream.read(size))
            result.update(sampled_sha256=digest.hexdigest(), sampled_offsets_bytes=offsets,
                          sample_block_bytes=size)
        else:
            raise ValueError(f"Unknown hash mode: {mode}")
    return result


def collection_group(bag_id, config):
    matches = [group for pattern, group in config["grouping"].get("overrides", {}).items()
               if fnmatch(bag_id, pattern)]
    if len(set(matches)) > 1:
        raise ValueError(f"Conflicting collection groups: {bag_id}")
    if matches:
        return matches[0]
    match = re.search(r"\d{4}-\d{2}-\d{2}", bag_id)
    return match.group() if match else "unreviewed:" + bag_id


def metadata_report(entry):
    if entry["metadata"]:
        info = yaml.safe_load(Path(entry["metadata"]).read_text())["rosbag2_bagfile_information"]
        return dict(start_ns=int(info["starting_time"]["nanoseconds_since_epoch"]),
                    duration_ns=int(info["duration"]["nanoseconds"]), message_count=int(info["message_count"]),
                    topics=[dict(name=t["topic_metadata"]["name"], type=t["topic_metadata"]["type"],
                                 serialization_format=t["topic_metadata"].get("serialization_format", ""),
                                 type_hash=t["topic_metadata"].get("type_description_hash", ""),
                                 message_count=int(t["message_count"])) for t in info["topics_with_message_count"]])
    import rosbag2_py
    info = rosbag2_py.Info().read_metadata(entry["uri"], entry["storage_id"])
    return dict(start_ns=info.starting_time.nanoseconds, duration_ns=info.duration.nanoseconds,
                message_count=info.message_count,
                topics=[dict(name=t.topic_metadata.name, type=t.topic_metadata.type,
                             serialization_format=t.topic_metadata.serialization_format,
                             type_hash=getattr(t.topic_metadata, "type_description_hash", ""),
                             message_count=t.message_count) for t in info.topics_with_message_count])


def select_topics(topics, config):
    available = {t["name"]: t for t in topics if t["message_count"] > 0}
    selected = {role: next((name for name in names if name in available), None)
                for role, names in config["topics"].items()}
    reasons = [f"missing_{role}_topic" for role in ("tracking", "odometry", "map") if not selected[role]]
    for role, name in selected.items():
        if name and available[name]["type"] != config["expected_types"][role]:
            reasons.append(f"unexpected_{role}_type:{available[name]['type']}")
    return selected, reasons


def _type_name(value, package=None):
    """Normalize ros2msg field types to rosidl_runtime_py's spelling."""
    value = value.strip()
    value = {"float64": "double", "float32": "float", "byte": "octet"}.get(value,value)
    value = re.sub(r"^(w?string)<=([0-9]+)$", r"\1<\2>", value)
    value = re.sub(r"(?<!/)/(?!msg/)", "/msg/", value) if "/" in value and "/msg/" not in value else value
    array = re.fullmatch(r"(.+)\[(.*?)\]", value)
    if array:
        base, length = array.groups()
        base = _type_name(base,package)
        if not length:
            return f"sequence<{base}>"
        if length.startswith("<="):
            return f"sequence<{base}, {length[2:]}>"
        return f"{base}[{length}]"
    if package and re.fullmatch(r"[A-Z][A-Za-z0-9_]*",value):
        return f"{package}/msg/{value}"
    return value


def definition_fields(definition, topic_type):
    blocks = re.split(r"={10,}\s*\nMSG:\s*([^\n]+)\n", definition)
    types = {topic_type: blocks[0]}
    types.update({_type_name(blocks[i].strip()): blocks[i+1] for i in range(1, len(blocks), 2)})
    result = {}
    for name, body in types.items():
        fields = []
        for line in body.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or "=" in line.split(maxsplit=1)[-1]:
                continue  # Constants have no serialized field.
            parts = line.split()
            if len(parts) >= 2:
                fields.append((parts[1], _type_name(parts[0],name.split('/')[0])))
        result[name] = fields
    return result


def _bound_widening(recorded, installed):
    """Length-prefixed sequences/strings keep their wire layout when bounds grow."""
    seq = re.fullmatch(r"sequence<(.+), ([0-9]+)>",recorded)
    if seq:
        base, bound = seq.groups()
        if installed == f"sequence<{base}>": return True
        other = re.fullmatch(r"sequence<(.+), ([0-9]+)>",installed)
        return bool(other and other[1] == base and int(other[2]) >= int(bound))
    string = re.fullmatch(r"(w?string)<([0-9]+)>",recorded)
    if string:
        if installed == string[1]: return True
        other = re.fullmatch(r"(w?string)<([0-9]+)>",installed)
        return bool(other and other[1] == string[1] and int(other[2]) >= int(string[2]))
    return False


@lru_cache(maxsize=16)
def _reference_schemas(path,size,mtime_ns):
    """Trust definitions only when tied to the SAME recorded RIHS hash."""
    import rosbag2_py
    reader=rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path,storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
    definitions={d.topic_type:d for d in reader.get_all_message_definitions() if d.encoding=='ros2msg' and d.encoded_message_definition}
    result={}
    for topic in reader.get_all_topics_and_types():
        if topic.type in definitions and topic.type_description_hash:
            result[topic.type,str(topic.type_description_hash)]=definitions[topic.type]
    return result,fingerprint(path,'full')['sha256']


def _installed_type_hash(topic_type):
    from ament_index_python.packages import get_package_share_directory
    package,kind,name=topic_type.split('/')
    path=Path(get_package_share_directory(package))/kind/(name+'.json')
    value=json.loads(path.read_text())
    return next(h['hash_string'] for h in value['type_hashes'] if h['type_name']==topic_type),str(path)


def schema_check(definition, topic_type, resolve_message, *, recorded_hash=None, reference_bags=()):
    if definition is None or definition.encoding != "ros2msg" or not definition.encoded_message_definition:
        if recorded_hash and re.fullmatch(r'RIHS01_[0-9a-f]{64}',str(recorded_hash)) and str(recorded_hash)!='RIHS01_'+'0'*64:
            try:
                installed,path=_installed_type_hash(topic_type)
                if installed==str(recorded_hash):
                    resolve_message(topic_type)
                    return dict(status='type_hash_match',recorded_hash=str(recorded_hash),installed_hash=installed,
                                installed_type_description=path,note='Exact recursive RIHS schema hash match; no guessed deserialization')
            except (ImportError,LookupError,OSError,ValueError,KeyError,StopIteration):
                pass
            for candidate in reference_bags:
                path=project_path(candidate).resolve(strict=True);stat=path.stat()
                schemas,sha=_reference_schemas(str(path),stat.st_size,stat.st_mtime_ns)
                historical=schemas.get((topic_type,str(recorded_hash)))
                if historical is not None:
                    checked=schema_check(historical,topic_type,resolve_message)
                    checked.update(recorded_hash=str(recorded_hash),schema_reference_bag=str(path),schema_reference_sha256=sha,
                        schema_reference_policy='Embedded definition from an explicitly configured bag with an identical recorded recursive type hash')
                    return checked
        return dict(status="unverified", reason="No verified embedded definition or exact type-hash schema reference",recorded_hash=str(recorded_hash or ''))
    mismatches, widened_bounds = [], []
    for name, recorded in definition_fields(definition.encoded_message_definition, topic_type).items():
        try:
            current = [(field,_type_name(kind)) for field,kind in
                       resolve_message(name).get_fields_and_field_types().items()]
        except (ImportError, ModuleNotFoundError, AttributeError, ValueError) as error:
            return dict(status="unavailable", reason=f"{name}: {error}")
        if recorded != current and len(recorded) == len(current) and all(
                a[0] == b[0] and (a[1] == b[1] or _bound_widening(a[1],b[1]))
                for a,b in zip(recorded,current)):
            widened_bounds.append(dict(type=name,recorded_fields=recorded,installed_fields=current))
        elif recorded != current:
            mismatches.append(dict(type=name, recorded_fields=recorded, installed_fields=current))
    return dict(status="incompatible" if mismatches else "compatible_bound_widening" if widened_bounds else "field_layout_match",
                mismatches=mismatches, widened_bounds=widened_bounds,
                note="Compares embedded field order/types including nested messages; not a semantic or TF validation.")


def stamp_ns(stamp):
    if not 0 <= stamp.nanosec < NSEC or stamp.sec < 0:
        raise ValueError("Invalid timestamp")
    return int(stamp.sec)*NSEC+int(stamp.nanosec)


class TrackStatistics:
    """First-seen newest states only; no historical backfill or future access."""
    def __init__(self, estimates):
        self.estimates = estimates
        self.observations = defaultdict(dict)
        self.header_times = []
        self.class_observations = Counter()
        self.diagnostics = Counter()
        self.frames = Counter()

    def update(self, message):
        epoch = stamp_ns(message.header.stamp)
        self.header_times.append(epoch)
        frame = message.header.frame_id
        self.frames[frame] += 1
        for track in message.objects:
            if not track.history:
                self.diagnostics["empty_history"] += 1
                continue
            try:
                valid = [(stamp_ns(s.stamp), s) for s in track.history]
                t, state = max(valid, key=lambda pair: pair[0])
                if t > epoch+1000:
                    self.diagnostics["future_observations"] += 1
                    continue
                point = state.center.position
                if not all(math.isfinite(v) for v in (point.x, point.y)) or not frame:
                    self.diagnostics["invalid_position_or_frame"] += 1
                    continue
            except (ValueError, AttributeError):
                self.diagnostics["invalid_observations"] += 1
                continue
            key = str(track.track_id)
            if t in self.observations[key]:
                self.diagnostics["duplicate_observations"] += 1
                continue
            self.observations[key][t] = (str(track.class_id), point.x, point.y, frame)
            self.class_observations[str(track.class_id)] += 1

    def report(self):
        gaps, durations, segment_durations = [], [], []
        class_tracks = defaultdict(set)
        diagnostics = self.diagnostics.copy()
        for key, by_time in self.observations.items():
            ordered = sorted(by_time.items())
            durations.append((ordered[-1][0]-ordered[0][0])/NSEC)
            start = previous = ordered[0]
            for t, value in ordered:
                class_tracks[value[0]].add(key)
            for current in ordered[1:]:
                t, value = current
                prev_t, prev = previous
                dt = (t-prev_t)/NSEC
                gaps.append(dt)
                reason = None
                if value[0] != prev[0]: reason = "class_changes"
                elif value[3] != prev[3]: reason = "frame_changes"
                elif dt > self.estimates["max_gap_s"]: reason = "long_gaps"
                elif math.hypot(value[1]-prev[1], value[2]-prev[2]) > max(
                        self.estimates["jump_floor_m"], self.estimates["max_speed_mps"]*dt):
                    reason = "position_jumps"
                if reason:
                    diagnostics[reason] += 1
                    segment_durations.append((prev_t-start[0])/NSEC)
                    start = current
                previous = current
            segment_durations.append((previous[0]-start[0])/NSEC)
        times = sorted(set(self.header_times))
        intervals = [(b-a)/NSEC for a,b in zip(times,times[1:]) if b>a]
        history_s = (self.estimates["observed_steps"]-1)*self.estimates["dt_s"]
        future_s = self.estimates["future_steps"]*self.estimates["dt_s"]
        required_s = history_s+future_s
        windows = sum(max(0, math.floor((d-required_s+1e-9)/self.estimates["origin_stride_s"])+1)
                      for d in segment_durations)
        return dict(tracking_messages=len(self.header_times), unique_tracks=len(self.observations),
                    classes=dict(sorted(self.class_observations.items())),
                    unique_tracks_by_class={k: len(v) for k,v in sorted(class_tracks.items())},
                    frames=dict(self.frames), diagnostics=dict(diagnostics),
                    scanned_header_span_s=(times[-1]-times[0])/NSEC if len(times)>1 else 0,
                    header_period_median_s=median(intervals) if intervals else None,
                    header_frequency_median_hz=1/median(intervals) if intervals else None,
                    header_frequency_mean_hz=(len(times)-1)/((times[-1]-times[0])/NSEC) if len(times)>1 else None,
                    track_duration_median_s=median(durations) if durations else None,
                    track_duration_max_s=max(durations, default=0), segments=len(segment_durations),
                    short_segments=sum(d<required_s for d in segment_durations),
                    preliminary_complete_target_windows=windows, required_span_s=required_s,
                    window_estimate_policy="Within scanned newest-state segments, in source coordinates; not TF/map/input-ready validation, not scene count, no extrapolation to full bag")


def scan_tracking(entry, selected, metadata, config):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=entry["uri"], storage_id=entry["storage_id"]),
                rosbag2_py.ConverterOptions("", ""))
    definitions = {d.topic_type: d for d in reader.get_all_message_definitions()}
    topics = {t["name"]: t for t in metadata["topics"]}
    schemas = {role: schema_check(definitions.get(topics[name]["type"]), topics[name]["type"], get_message,
                        recorded_hash=topics[name].get("type_hash"),reference_bags=config.get("schema_reference_bags",[]))
               for role,name in selected.items() if name}
    tracking = selected["tracking"]
    compatible = {"field_layout_match", "compatible_bound_widening", "type_hash_match"}
    if not tracking or schemas["tracking"]["status"] not in compatible:
        return dict(status="tracking_not_decodable", schemas=schemas)
    if config["scan_mode"] == "metadata":
        return dict(status="metadata_only", schemas=schemas)
    message_type = get_message(topics[tracking]["type"])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[tracking]))
    stats, errors = TrackStatistics(config["estimates"]), Counter()
    attempted = 0
    first_error = None
    while reader.has_next():
        _, data, _ = reader.read_next()
        attempted += 1
        try:
            stats.update(deserialize_message(data, message_type))
        except Exception as error:
            errors[type(error).__name__] += 1
            first_error = first_error or str(error)
        if config["scan_mode"] == "sample" and attempted >= config["max_tracking_messages"]:
            break
    expected = topics[tracking]["message_count"]
    return dict(status="scanned" if not errors else "decode_errors", schemas=schemas,
                scan_complete=attempted >= expected, attempted_messages=attempted,
                total_recorded_tracking_messages=expected, decode_errors=dict(errors), first_error=first_error,
                statistics=stats.report())


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported inventory configuration version")
    if config["scan_mode"] not in {"metadata", "sample", "full"}:
        raise ValueError("scan_mode must be metadata, sample or full")
    if config["hash_mode"] not in {"none", "sampled", "full"}:
        raise ValueError("hash_mode must be none, sampled or full")
    if type(config["max_tracking_messages"]) is not int or config["max_tracking_messages"] < 1:
        raise ValueError("max_tracking_messages must be a positive integer")
    if config["grouping"]["policy"] != "collection_date":
        raise ValueError("Only conservative collection_date grouping is implemented")
    for role in ("tracking", "odometry", "map", "tf", "tf_static"):
        if not config["topics"].get(role) or role not in config["expected_types"]:
            raise ValueError(f"Topic candidates and type required for {role}")
    for key,value in config["estimates"].items():
        if not isinstance(value, (int,float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid estimate setting: {key}")
    for key in ("observed_steps", "future_steps"):
        if type(config["estimates"][key]) is not int:
            raise ValueError(f"{key} must be an integer")


def inspect_bag(entry, config):
    result = dict(entry, collection_group=collection_group(entry["bag_id"],config),
                  group_review_required=True, training_ready=False)
    try:
        result["source_files"] = [fingerprint(p,config["hash_mode"]) for p in entry["files"]]
        if entry["metadata"]:
            result["metadata_fingerprint"] = fingerprint(entry["metadata"],"full")
        metadata = metadata_report(entry)
        result["metadata_summary"] = metadata
        selected, reasons = select_topics(metadata["topics"],config)
        result.update(selected_topics=selected, blockers=reasons)
        result["tracking_scan"] = scan_tracking(entry,selected,metadata,config)
        for role, check in result["tracking_scan"]["schemas"].items():
            if check["status"] not in {"field_layout_match", "compatible_bound_widening", "type_hash_match"}:
                reasons.append(f"{role}_schema_{check['status']}")
        if result["tracking_scan"]["status"] in {"decode_errors", "tracking_not_decodable"}:
            reasons.append(result["tracking_scan"]["status"])
        stats = result["tracking_scan"].get("statistics",{})
        frames = set(stats.get("frames",{}))
        if frames and frames != {config["working_frame"]}:
            result["transform_review"] = "Sample-time TF to working frame must be validated in scene extraction"
            if not selected["tf"] and not selected["tf_static"]:
                reasons.append("tracking_frame_requires_missing_tf")
        result["status"] = "blocked" if reasons else "needs_scene_preparation_validation"
    except Exception as error:
        result.update(status="inspection_error", error=f"{type(error).__name__}: {error}")
    return result


def run_inventory(config, progress=print):
    validate_config(config)
    entries = discover_bags(project_path(config["bag_root"]))
    if not entries:
        raise ValueError("No bags found")
    results = []
    for i,entry in enumerate(entries,1):
        progress(f"[{i}/{len(entries)}] Inspecting {entry['bag_id']}")
        result = inspect_bag(entry,config)
        results.append(result)
        progress(f"  {result['status']}: {', '.join(result.get('blockers',[])) or 'preliminary checks only'}")
    signature = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    return dict(schema_version=1, project="prediction_lab", created_utc=datetime.now(timezone.utc).isoformat(),
                config=config, config_sha256=signature, bag_count=len(results),
                collection_groups=sorted({r["collection_group"] for r in results}),
                status_counts=dict(Counter(r["status"] for r in results)),
                limitations=["No training examples or split assignments are created in step 1.",
                             "Sampled hashes are not full-file SHA-256 hashes.",
                             "Bounded scans cover only a chronological prefix; never extrapolated to a full bag.",
                             "TF, ego/map availability, semantic compatibility and causal scene parity are not validated yet.",
                             "Window estimates use newest tracking states in source coordinates and can overestimate usable labels.",
                             "Collection-date groups are conservative provisional labels requiring review."], bags=results)


def summary_text(report):
    lines = ["Prediction Lab Artemis bag inventory", "",
             f"Bags: {report['bag_count']}; provisional collection groups: {len(report['collection_groups'])}",
             f"Scan: {report['config']['scan_mode']}; hashes: {report['config']['hash_mode']}", ""]
    for bag in report["bags"]:
        meta = bag.get("metadata_summary",{})
        stats = bag.get("tracking_scan",{}).get("statistics",{})
        lines += [bag["bag_id"],f"  Group: {bag['collection_group']}; {bag['status']}",
                  f"  Duration: {meta.get('duration_ns',0)/NSEC:.1f}s; sampled tracking messages: {stats.get('tracking_messages',0)}; tracks: {stats.get('unique_tracks',0)}",
                  f"  Preliminary complete target windows in scan: {stats.get('preliminary_complete_target_windows','not available')}"]
        if bag.get("blockers"): lines.append("  Blockers: "+", ".join(bag["blockers"]))
        if bag.get("error"): lines.append("  Error: "+bag["error"])
    lines += ["", *report["limitations"]]
    return "\n".join(lines)+"\n"
