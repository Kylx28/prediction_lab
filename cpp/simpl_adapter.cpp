#include "common.hpp"
#include "simpl_prediction/archetype/agent.hpp"
#include "simpl_prediction/archetype/polyline.hpp"
#include "simpl_prediction/inference/onnx_runtime_engine.hpp"
#include "simpl_prediction/processing/preprocessor.hpp"
#include "simpl_prediction/processing/postprocessor.hpp"

namespace sa = simpl_prediction::archetype;
namespace sp = simpl_prediction::processing;
using benchmark::Json;

sa::AgentState read_state(const Json &value) {
  return {value.at("x"), value.at("y"), value.at("z"), value.at("yaw"),
    value.at("vx"), value.at("vy"), value.at("is_valid")};
}

sp::PostProcessor::TrackedObject tracked_object(const Json &history) {
  sp::PostProcessor::TrackedObject object;
  object.track_id = history.at("numeric_id");
  const auto state = read_state(history.at("states").back());
  decltype(object.history)::value_type instance;
  instance.center.position.x = state.x;
  instance.center.position.y = state.y;
  instance.center.position.z = state.z;
  instance.center.orientation.w = std::cos(state.yaw / 2.0);
  instance.center.orientation.z = std::sin(state.yaw / 2.0);
  instance.velocity.x = state.vx;
  instance.velocity.y = state.vy;
  object.history.push_back(instance);
  return object;
}

int main() {
  try {
    const auto started = benchmark::Clock::now();
    const Json request = benchmark::read_request();
    const auto &data = request.at("adapted").at("simpl");
    const auto &parameters = request.at("parameters").at("simpl");
    const auto &preprocess = data.at("preprocess");
    Json output = benchmark::response(request);
    if (data.at("target_status") != "ready") {
      output["status"] = "excluded";
      output["reason"] = data.at("target_status");
      std::cout << output.dump() << '\n';
      return 0;
    }
    const auto history_length = parameters.at("num_past").get<std::size_t>();
    std::vector<sa::AgentHistory> histories;
    sp::PostProcessor::TrackedObjectMap objects;
    int target_numeric_id = -1;
    const std::string target_id = request.at("scenario").at("target_track_id");
    for (const auto &value : data.at("agent_histories")) {
      const std::string id = value.at("agent_id");
      sa::AgentHistory history(id, static_cast<sa::AgentLabel>(
        value.at("label_id").get<int>()), history_length);
      if (value.at("states").size() != history_length) {
        throw std::runtime_error("Unexpected SIMPL history length");
      }
      for (const auto &state : value.at("states")) history.update(read_state(state));
      histories.push_back(history);
      objects.emplace(id, tracked_object(value));
      if (id == target_id) target_numeric_id = value.at("numeric_id");
    }
    if (target_numeric_id < 0) throw std::runtime_error("Target is absent from ready histories");
    std::vector<sa::Polyline> polylines;
    for (const auto &value : data.at("polylines")) {
      std::vector<sa::MapPoint> points;
      const auto label = static_cast<sa::MapLabel>(value.at("label_id").get<int>());
      for (const auto &point : value.at("points")) {
        points.emplace_back(point.at(0), point.at(1), point.at(2), label);
      }
      polylines.emplace_back(value.at("id").get<std::int64_t>(), points);
    }
    const auto labels = sa::to_label_ids(preprocess.at("labels").get<std::vector<std::string>>());
    sp::PreProcessor processor(labels, preprocess.at("max_num_agent"),
      preprocess.at("num_past"), preprocess.at("max_num_polyline"),
      preprocess.at("max_num_point"), preprocess.at("polyline_range_distance"),
      preprocess.at("polyline_break_distance"));
    const auto preprocessing_start = benchmark::Clock::now();
    auto [agents, map, rpe] = processor.process(histories, polylines,
      read_state(data.at("current_ego")));
    const double preprocessing_ms = benchmark::elapsed_ms(preprocessing_start);
    const auto initialization_start = benchmark::Clock::now();
    simpl_prediction::inference::OnnxRuntimeEngine engine(
      request.at("parameters").at("model_path"), parameters.value("cuda_device_id", 0));
    const double initialization_ms = benchmark::elapsed_ms(initialization_start);
    const auto inference_start = benchmark::Clock::now();
    auto [scores, trajectories] = engine.do_inference(agents.tensor, map.tensor, rpe).unwrap();
    const double inference_ms = benchmark::elapsed_ms(inference_start);
    const auto postprocessing_start = benchmark::Clock::now();
    sp::PostProcessor postprocessor(parameters.at("num_modes"),
      parameters.at("num_future"), parameters.at("score_threshold"));
    sp::PostProcessor::Header header;
    header.frame_id = request.at("scenario").at("frame_id");
    const auto predicted = postprocessor.process(scores, trajectories, agents.agent_ids, header, objects);
    const auto crop = parameters.at("output_crop_steps").get<std::size_t>();
    bool found = false;
    for (const auto &object : predicted.objects) {
      if (object.track_id != target_numeric_id) continue;
      found = true;
      for (const auto &trajectory : object.trajectories) {
        if (trajectory.states.size() < crop + 1) throw std::runtime_error("Short SIMPL output");
        if (std::abs(trajectory.dt - parameters.at("output_dt_s").get<double>()) > 1e-6) {
          throw std::runtime_error("Unexpected postprocessor output sampling");
        }
        Json xy = Json::array();
        for (std::size_t i = 1; i <= crop; ++i) {
          xy.push_back({trajectory.states[i].x, trajectory.states[i].y});
        }
        output["modes"].push_back({{"probability", trajectory.probability}, {"xy_m", xy}});
      }
    }
    if (!found) throw std::runtime_error("Target omitted by SIMPL preprocessing");
    if (output.at("modes").empty()) {
      output["status"] = "excluded";
      output["reason"] = "score_filter_removed_all_modes";
    }
    const auto &current = objects.at(target_id).history.back().center.position;
    output["diagnostics"] = {
      {"actors", agents.agent_ids.size()}, {"source_polylines", polylines.size()},
      {"actor_tensor_shape", {agents.tensor.num_agent, agents.tensor.num_attribute,
        agents.tensor.num_past}},
      {"lane_tensor_shape", {map.tensor.num_polyline, map.tensor.num_point,
        map.tensor.num_attribute}},
      {"start_xy_m", {current.x, current.y}}, {"preprocessing_ms", preprocessing_ms},
      {"session_initialization_ms", initialization_ms}, {"inference_ms", inference_ms},
      {"postprocessing_ms", benchmark::elapsed_ms(postprocessing_start)},
      {"total_ms", benchmark::elapsed_ms(started)}};
    std::cout << output.dump() << '\n';
    return 0;
  } catch (const std::exception &error) { return benchmark::fail(error); }
}
