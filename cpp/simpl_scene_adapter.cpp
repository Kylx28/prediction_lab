#include "common.hpp"
#include <memory>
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
  std::unique_ptr<simpl_prediction::inference::OnnxRuntimeEngine> engine;
  std::string line, model_path;
  while (std::getline(std::cin,line)) {
  try {
    const auto started = benchmark::Clock::now();
    const Json request = Json::parse(line);
    if (request.at("schema_version") != 1) throw std::runtime_error("Invalid schema");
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
    const std::string requested_path=request.at("parameters").at("model_path");
    if (!engine) {
      model_path=requested_path;
      engine=std::make_unique<simpl_prediction::inference::OnnxRuntimeEngine>(
        model_path,parameters.value("cuda_device_id",0));
    } else if (model_path!=requested_path) throw std::runtime_error("Model changed within stream");
    const double initialization_ms = benchmark::elapsed_ms(initialization_start);
    const auto inference_start = benchmark::Clock::now();
    auto [scores, trajectories] = engine->do_inference(agents.tensor, map.tensor, rpe).unwrap();
    const double inference_ms = benchmark::elapsed_ms(inference_start);
    const auto postprocessing_start = benchmark::Clock::now();
    sp::PostProcessor postprocessor(parameters.at("num_modes"),
      parameters.at("num_future"), parameters.at("score_threshold"));
    sp::PostProcessor::Header header;
    header.frame_id = request.at("scenario").at("frame_id");
    const auto predicted = postprocessor.process(scores, trajectories, agents.agent_ids, header, objects);
    const auto crop = parameters.at("output_crop_steps").get<std::size_t>();
    output["objects"]=Json::array();
    for (const auto &object : predicted.objects) {
      std::string id;
      for (const auto &value : data.at("agent_histories")) {
        if (value.at("numeric_id").get<std::uint64_t>()==object.track_id) {
          id=value.at("agent_id").get<std::string>(); break;
        }
      }
      if (id.empty()) throw std::runtime_error("Unknown published ID");
      Json item={{"track_id",id},{"modes",Json::array()}};
      for (const auto &trajectory : object.trajectories) {
        if (trajectory.states.size()<crop+1) throw std::runtime_error("Short trajectory");
        if (std::abs(trajectory.dt-.1)>1e-6) throw std::runtime_error("Invalid output cadence");
        Json xy=Json::array();
        for (std::size_t i=1;i<=crop;++i) xy.push_back({trajectory.states[i].x,trajectory.states[i].y});
        item["modes"].push_back({{"probability",trajectory.probability},{"xy_m",xy}});
      }
      output["objects"].push_back(item);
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
    std::cout << output.dump() << std::endl;
  } catch (const std::exception &error) { return benchmark::fail(error); }
  }
  return 0;
}
