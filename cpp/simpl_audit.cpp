// Instrument the frozen benchmark core without rebuilding the evaluation adapters.
#include "common.hpp"
#include "simpl_prediction/archetype/agent.hpp"
#include "simpl_prediction/archetype/polyline.hpp"
#include "simpl_prediction/inference/onnx_runtime_engine.hpp"
#include "simpl_prediction/processing/preprocessor.hpp"
#include "simpl_prediction/processing/postprocessor.hpp"

namespace sa = simpl_prediction::archetype;
namespace sp = simpl_prediction::processing;
using benchmark::Json;

sa::AgentState state_from(const Json &s) {
  return {s.at("x"), s.at("y"), s.at("z"), s.at("yaw"),
          s.at("vx"), s.at("vy"), s.at("is_valid")};
}

Json paths(const sp::PostProcessor::Output &predicted) {
  Json output = Json::object();
  for (const auto &o : predicted.objects) {
    Json modes = Json::array();
    for (const auto &t : o.trajectories) {
      Json states = Json::array();
      for (const auto &s : t.states) states.push_back({s.x, s.y, s.yaw});
      modes.push_back({{"probability", t.probability}, {"dt", t.dt}, {"states", states}});
    }
    output[std::to_string(o.track_id)] = modes;
  }
  return output;
}

int main() {
  try {
    const auto request = benchmark::read_request();
    const auto &data = request.at("adapted").at("simpl");
    const auto &p = data.at("preprocess");
    const auto &config = request.at("parameters").at("simpl");
    std::vector<sa::AgentHistory> histories;
    sp::PostProcessor::TrackedObjectMap objects;
    for (const auto &h : data.at("agent_histories")) {
      const std::string id = h.at("agent_id");
      sa::AgentHistory history(id, static_cast<sa::AgentLabel>(h.at("label_id").get<int>()),
                               p.at("num_past"));
      for (const auto &s : h.at("states")) history.update(state_from(s));
      histories.push_back(history);
      const auto current = state_from(h.at("states").back());
      sp::PostProcessor::TrackedObject object;
      object.track_id = h.at("numeric_id");
      decltype(object.history)::value_type instance;
      instance.center.position.x = current.x;
      instance.center.position.y = current.y;
      instance.center.orientation.z = std::sin(current.yaw / 2);
      instance.center.orientation.w = std::cos(current.yaw / 2);
      instance.velocity.x = current.vx;
      instance.velocity.y = current.vy;
      object.history.push_back(instance);
      objects.emplace(id, object);
    }
    std::vector<sa::Polyline> polylines;
    for (const auto &poly : data.at("polylines")) {
      std::vector<sa::MapPoint> points;
      for (const auto &pt : poly.at("points")) points.emplace_back(
          pt.at(0), pt.at(1), pt.at(2), static_cast<sa::MapLabel>(poly.at("label_id").get<int>()));
      polylines.emplace_back(poly.at("id").get<int64_t>(), points);
    }
    sp::PreProcessor processor(sa::to_label_ids(p.at("labels").get<std::vector<std::string>>()),
        p.at("max_num_agent"), p.at("num_past"), p.at("max_num_polyline"),
        p.at("max_num_point"), p.at("polyline_range_distance"), p.at("polyline_break_distance"));
    const auto [agents, map, rpe] = processor.process(histories, polylines, state_from(data.at("current_ego")));
    simpl_prediction::inference::OnnxRuntimeEngine engine(
        request.at("parameters").at("model_path"), config.value("cuda_device_id", 0));
    const auto [scores, trajectories] = engine.do_inference(agents.tensor, map.tensor, rpe).unwrap();
    sp::PostProcessor post(config.at("num_modes"), config.at("num_future"), 0.0);
    sp::PostProcessor::Header header;
    header.frame_id = request.at("scenario").at("frame_id");
    // Known local output proves time/index conversion independently of learned behavior.
    std::vector<float> canned_scores(scores.size(), 0.0F), canned(trajectories.size(), 0.0F);
    const size_t modes = config.at("num_modes"), future = config.at("num_future");
    for (size_t a = 0; a < agents.agent_ids.size(); ++a) {
      canned_scores[a * modes] = 1.0F;
      for (size_t t = 0; t < future; ++t) {
        canned[((a * modes) * future + t) * 4] = static_cast<float>((t + 1) * 0.5);
      }
    }
    Json output = {
      {"actor_shape", {agents.tensor.num_agent, agents.tensor.num_attribute, agents.tensor.num_past}},
      {"lane_shape", {map.tensor.num_polyline, map.tensor.num_point, map.tensor.num_attribute}},
      {"agent_ids", agents.agent_ids},
      {"actor", std::vector<float>(agents.tensor.data(), agents.tensor.data() + agents.tensor.size())},
      {"lane", std::vector<float>(map.tensor.data(), map.tensor.data() + map.tensor.size())},
      {"rpe", rpe}, {"scores", scores}, {"raw_trajectories", trajectories},
      {"postprocessed", paths(post.process(scores, trajectories, agents.agent_ids, header, objects))},
      {"canned", paths(post.process(canned_scores, canned, agents.agent_ids, header, objects))}
    };
    std::cout << output.dump() << '\n';
    return 0;
  } catch (const std::exception &error) { return benchmark::fail(error); }
}
