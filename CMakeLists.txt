cmake_minimum_required(VERSION 3.16)
project(prediction_benchmark LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic)
set(ARTEMIS_SOURCE "/home/kyle/aUToronto/artemis_ws/src/artemis" CACHE PATH "External Artemis source")
find_package(ament_cmake REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(autoronto_msgs REQUIRED)
find_package(lanelet2_core REQUIRED)
find_package(lanelet2_routing REQUIRED)
find_package(lanelet2_traffic_rules REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(onnxruntime REQUIRED CONFIG)
set(PREDICTION "${ARTEMIS_SOURCE}/prediction")
set(SIMPL "${PREDICTION}/simpl_prediction")
add_library(centerline_core STATIC
  ${PREDICTION}/src/constant_velocity_predictor.cpp
  ${PREDICTION}/src/lane_map.cpp
  ${PREDICTION}/src/lane_associator.cpp
  ${PREDICTION}/src/centerline_predictor.cpp
  ${PREDICTION}/src/vehicle_motion_filter.cpp)
target_include_directories(centerline_core PUBLIC ${PREDICTION}/include)
target_link_libraries(centerline_core yaml-cpp lanelet2_core::lanelet2_core
  lanelet2_routing::lanelet2_routing lanelet2_traffic_rules::lanelet2_traffic_rules)
ament_target_dependencies(centerline_core geometry_msgs)
add_library(simpl_core STATIC
  ${SIMPL}/src/archetype/agent.cpp
  ${SIMPL}/src/archetype/polyline.cpp
  ${SIMPL}/src/processing/preprocessor.cpp
  ${SIMPL}/src/processing/postprocessor.cpp
  ${SIMPL}/src/inference/onnx_runtime_engine.cpp)
target_include_directories(simpl_core PUBLIC ${SIMPL}/include)
target_link_libraries(simpl_core onnxruntime::onnxruntime lanelet2_core::lanelet2_core)
ament_target_dependencies(simpl_core autoronto_msgs geometry_msgs std_msgs)
add_executable(centerline_adapter cpp/centerline_adapter.cpp)
target_link_libraries(centerline_adapter PRIVATE centerline_core nlohmann_json::nlohmann_json)
add_executable(simpl_adapter cpp/simpl_adapter.cpp)
target_link_libraries(simpl_adapter PRIVATE simpl_core nlohmann_json::nlohmann_json)
set_target_properties(simpl_adapter PROPERTIES BUILD_RPATH "/opt/onnxruntime-gpu/lib")

# Persistent all-actor adapter for saved Artemis training/test scenes.
add_executable(simpl_scene_adapter cpp/simpl_scene_adapter.cpp)
target_link_libraries(simpl_scene_adapter PRIVATE simpl_core nlohmann_json::nlohmann_json)
set_target_properties(simpl_scene_adapter PROPERTIES BUILD_RPATH "/opt/onnxruntime-gpu/lib")
