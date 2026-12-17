# 仅生成推理端与 RM75 和 Dex1 驱动通信所需的消息。
cmake_minimum_required(VERSION 3.8)
project(rm_ros_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Dex1Opening.msg"
  "msg/Jointpos.msg"
  "msg/Movej.msg"
)
ament_export_dependencies(rosidl_default_runtime)
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})
ament_package()
