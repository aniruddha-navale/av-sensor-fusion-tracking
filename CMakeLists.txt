cmake_minimum_required(VERSION 3.16)
project(av_sensor_fusion_tracking LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(fusion
  src/sensor_models.cpp
  src/ekf.cpp
  src/association.cpp
  src/tracker.cpp
  src/scenario.cpp
  src/metrics.cpp)
target_include_directories(fusion PUBLIC include)
target_link_libraries(fusion PUBLIC Eigen3::Eigen)
target_compile_options(fusion PRIVATE -Wall -Wextra -Wpedantic)

add_executable(run_scenario apps/run_scenario.cpp)
target_link_libraries(run_scenario PRIVATE fusion)

option(BUILD_TESTING "Build unit tests" ON)
if(BUILD_TESTING)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(unit_tests
    tests/test_sensor_models.cpp
    tests/test_ekf.cpp
    tests/test_association.cpp
    tests/test_tracker.cpp)
  target_link_libraries(unit_tests PRIVATE fusion GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(unit_tests)
endif()
