cmake_minimum_required(VERSION 3.16)
project(fusion_ros2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(vision_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)

# The core library lives at the repository root, two levels up.
set(CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_library(fusion_core STATIC
  ${CORE_DIR}/src/sensor_models.cpp
  ${CORE_DIR}/src/ekf.cpp
  ${CORE_DIR}/src/association.cpp
  ${CORE_DIR}/src/tracker.cpp)
target_include_directories(fusion_core PUBLIC ${CORE_DIR}/include)
target_link_libraries(fusion_core PUBLIC Eigen3::Eigen)

add_executable(fusion_node src/fusion_node.cpp)
target_link_libraries(fusion_node fusion_core)
ament_target_dependencies(fusion_node rclcpp sensor_msgs vision_msgs visualization_msgs)

install(TARGETS fusion_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

ament_package()
