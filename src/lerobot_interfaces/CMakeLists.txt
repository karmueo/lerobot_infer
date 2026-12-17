cmake_minimum_required(VERSION 3.10)
project(lerobot_interfaces)
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/PredictedAction.msg"
  "msg/PublishedAction.msg"
  "msg/InferenceStatus.msg"
  "srv/SetSession.srv"
  DEPENDENCIES builtin_interfaces
)
ament_export_dependencies(rosidl_default_runtime)
ament_package()
