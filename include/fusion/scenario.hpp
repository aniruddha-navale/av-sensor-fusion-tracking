#pragma once

#include <vector>

#include "fusion/sensor_models.hpp"

namespace fusion {

struct ScenarioConfig {
  unsigned seed = 7;
  double duration = 30.0;  // s
  int n_cars = 4;
  int n_pedestrians = 3;
  int n_cyclists = 2;
  double lidar_rate = 10.0;   // Hz
  double radar_rate = 20.0;   // Hz
  double camera_rate = 15.0;  // Hz
  double pd_lidar = 0.85;
  double pd_radar = 0.90;
  double pd_camera = 0.90;
  double camera_label_accuracy = 0.85;
  double clutter_lidar = 1.5;  // mean false alarms per scan (Poisson)
  double clutter_radar = 3.0;
  SensorNoise noise{};
  SensorLayout layout{};  // fields of view (lidar 360 deg, radar and camera forward)
};

struct ScenarioData {
  std::vector<Scan> scans;                    // time ordered, one sensor per scan
  std::vector<double> eval_times;             // lidar scan times
  std::vector<std::vector<GroundTruth>> truth_at_eval;
};

/// Synthetic urban scene in the ego frame: cars, pedestrians and cyclists moving with constant
/// velocity or constant turn rate, observed by a 360 deg lidar, a forward radar and a forward camera.
ScenarioData generate_scenario(const ScenarioConfig& cfg);

}  // namespace fusion
