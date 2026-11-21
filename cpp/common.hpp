#pragma once
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

namespace benchmark {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline Json response(const Json &request) {
  const auto &scenario = request.at("scenario");
  const double dt = scenario.at("dt_s");
  return {{"schema_version", 1}, {"scenario_id", scenario.at("scenario_id")},
    {"target_track_id", scenario.at("target_track_id")}, {"frame_id", scenario.at("frame_id")},
    {"dt_s", dt}, {"start_offset_s", dt}, {"status", "ok"}, {"modes", Json::array()}};
}

inline Json read_request() {
  Json request;
  std::cin >> request;
  if (request.at("schema_version") != 1 || request.at("adapted").is_null()) {
    throw std::invalid_argument("Expected a version-1 request with adapted inputs");
  }
  if (request.at("scenario").at("scenario_id") != request.at("adapted").at("scenario_id")) {
    throw std::invalid_argument("Adapted scenario identity mismatch");
  }
  return request;
}

inline int fail(const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
}  // namespace benchmark
