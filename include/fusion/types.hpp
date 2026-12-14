#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <vector>

namespace fusion {

enum class SensorType { Lidar, Radar, Camera };
enum class ObjectClass { Unknown = 0, Car = 1, Pedestrian = 2, Cyclist = 3 };

std::string to_string(SensorType s);
std::string to_string(ObjectClass c);

/// One detection from one sensor, expressed in the ego (vehicle) frame.
///  Lidar : z = [x, y]                       (cluster centroid, metres)
///  Radar : z = [range, azimuth, range_rate] (m, rad, m/s)
///  Camera: z = [azimuth]                    (bearing of the box centre, rad)
struct Detection {
  double t = 0.0;
  SensorType sensor = SensorType::Lidar;
  Eigen::VectorXd z;
  ObjectClass label = ObjectClass::Unknown;  // only cameras classify
  double score = 1.0;
  int truth_id = -1;  // -1 for clutter; used only for evaluation
};

/// Everything one sensor reported at one timestamp. An empty scan still matters: it tells the
/// tracker that objects inside this sensor's field of view were missed.
struct Scan {
  double t = 0.0;
  SensorType sensor = SensorType::Lidar;
  std::vector<Detection> detections;
};

struct GroundTruth {
  double t = 0.0;
  int id = 0;
  ObjectClass cls = ObjectClass::Unknown;
  Eigen::Vector4d x = Eigen::Vector4d::Zero();  // [x, y, vx, vy]
};

inline double wrap_angle(double a) {
  while (a > M_PI) a -= 2.0 * M_PI;
  while (a < -M_PI) a += 2.0 * M_PI;
  return a;
}

inline double deg2rad(double d) { return d * M_PI / 180.0; }

}  // namespace fusion
