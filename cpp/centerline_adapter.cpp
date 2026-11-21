#include "common.hpp"
#include "centerline_predictor.hpp"
#include "constant_velocity_predictor.hpp"
#include "lane_associator.hpp"
#include "vehicle_motion_filter.hpp"
#include <fstream>

using benchmark::Json;
namespace mp = motion_prediction;

mp::TrackState read_track(const Json &value) {
  mp::TrackState track;
  track.valid = value.at("valid");
  track.id = value.at("id");
  track.classification = value.at("classification");
  track.frame_id = value.at("frame_id");
  track.stamp_sec = value.at("stamp_sec");
  track.prediction_stamp_sec = value.at("prediction_stamp_sec");
  track.position = {value.at("position").at(0), value.at("position").at(1)};
  track.yaw = value.at("yaw");
  track.velocity = {value.at("velocity").at(0), value.at("velocity").at(1)};
  track.speed = value.at("speed");
  const auto &position = value.at("center").at("position");
  const auto &quaternion = value.at("center").at("orientation_xyzw");
  track.center.position.x = position.at(0);
  track.center.position.y = position.at(1);
  track.center.position.z = position.at(2);
  track.center.orientation.x = quaternion.at(0);
  track.center.orientation.y = quaternion.at(1);
  track.center.orientation.z = quaternion.at(2);
  track.center.orientation.w = quaternion.at(3);
  track.velocity_3d.x = track.velocity.x;
  track.velocity_3d.y = track.velocity.y;
  track.velocity_3d.z = value.at("velocity_3d").at(2);
  track.size.x = value.at("size").at(0);
  track.size.y = value.at("size").at(1);
  track.size.z = value.at("size").at(2);
  return track;
}

bool vehicle_class(const std::string &classification) {
  return classification == "car" || classification == "bus" ||
    classification == "truck" || classification == "trailer" ||
    classification == "motorcycle" || classification == "vehicle";
}

int main() {
  try {
    const auto started = benchmark::Clock::now();
    const Json request = benchmark::read_request();
    const auto &data = request.at("adapted").at("centerline");
    const auto &configuration = request.at("parameters").at("centerline");
    mp::PredictionParams parameters;
    parameters.horizon_s = configuration.at("horizon_s");
    parameters.dt_s = configuration.at("dt_s");
    mp::LaneMap map;
    const bool has_lanes = !data.at("lane_map").at("lanes").empty();
    if (has_lanes) {
      // JSON is a YAML subset, accepted by the existing LaneMap loader.
      std::ofstream file("lane_map.json");
      file << data.at("lane_map").dump();
      file.close();
      map.loadFromYaml("lane_map.json");
    }
    mp::LaneAssociator associator(map, {});
    mp::CenterlinePredictor centerline(map, parameters);
    mp::ConstantVelocityPredictor cv(
      {parameters.horizon_s, parameters.dt_s, parameters.min_speed_mps});
    mp::VehicleMotionFilter filter(mp::VehicleMotionFilterParams{});
    const auto target_id = data.at("target_numeric_id").get<std::uint64_t>();
    mp::TrackState target;
    bool target_moving = false;
    std::size_t target_observations = 0;
    const auto warmup_start = benchmark::Clock::now();
    for (const auto &frame : data.at("frames")) {
      for (const auto &value : frame.at("tracks")) {
        auto track = read_track(value);
        const bool moving = !vehicle_class(track.classification) || filter.apply(track);
        if (track.id == target_id) {
          target = track;
          target_moving = moving;
          ++target_observations;
        }
      }
    }
    const double warmup_ms = benchmark::elapsed_ms(warmup_start);
    if (!target.valid) throw std::runtime_error("Target is missing from observed frames");
    const auto prediction_start = benchmark::Clock::now();
    mp::PredictedTrajectory trajectory;
    std::string method = "constant_velocity";
    std::string reason;
    mp::LaneProjection association;
    if (!vehicle_class(target.classification)) reason = "non_vehicle";
    else if (!target_moving) reason = "stationary";
    else if (!has_lanes) reason = "no_lane_map";
    else {
      association = associator.associate(target);
      if (!association.valid) reason = "no_lane_association";
      else {
        trajectory = centerline.predict(target, association);
        bool has_lane_states = false;
        for (const auto &state : trajectory.states) {
          has_lane_states = has_lane_states || state.lane_id >= 0;
        }
        if (has_lane_states) method = "centerline";
        else reason = "internal_cv_fallback";
      }
    }
    if (trajectory.states.empty()) trajectory = cv.predict(target);
    Json xy = Json::array();
    for (const auto &state : trajectory.states) {
      if (state.t > 1e-9) xy.push_back({state.pose.position.x, state.pose.position.y});
    }
    Json output = benchmark::response(request);
    output["modes"].push_back({{"probability", 1.0}, {"xy_m", xy}});
    output["diagnostics"] = {
      {"method", method}, {"fallback_reason", reason}, {"lane_count", map.lanes().size()},
      {"association_valid", association.valid}, {"association_lane_id", association.lane_id},
      {"target_observations", target_observations}, {"filtered_speed_mps", target.speed},
      {"filtered_yaw_rad", target.yaw}, {"start_xy_m", {target.position.x, target.position.y}},
      {"warmup_ms", warmup_ms}, {"prediction_ms", benchmark::elapsed_ms(prediction_start)},
      {"total_ms", benchmark::elapsed_ms(started)}};
    std::cout << output.dump() << '\n';
    return 0;
  } catch (const std::exception &error) { return benchmark::fail(error); }
}
