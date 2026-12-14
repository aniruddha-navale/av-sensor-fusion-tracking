#include "fusion/sensor_models.hpp"

#include <algorithm>
#include <stdexcept>

namespace fusion {

std::string to_string(SensorType s) {
  switch (s) {
    case SensorType::Lidar: return "lidar";
    case SensorType::Radar: return "radar";
    case SensorType::Camera: return "camera";
  }
  return "?";
}

std::string to_string(ObjectClass c) {
  switch (c) {
    case ObjectClass::Car: return "car";
    case ObjectClass::Pedestrian: return "pedestrian";
    case ObjectClass::Cyclist: return "cyclist";
    default: return "unknown";
  }
}

// ---------------- Lidar: linear position measurement ----------------
Eigen::VectorXd LidarModel::h(const Eigen::Vector4d& x) const { return x.head<2>(); }

Eigen::MatrixXd LidarModel::H(const Eigen::Vector4d&) const {
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(2, 4);
  H(0, 0) = 1.0;
  H(1, 1) = 1.0;
  return H;
}

Eigen::MatrixXd LidarModel::R() const {
  return Eigen::MatrixXd::Identity(2, 2) * sigma_ * sigma_;
}

// ---------------- Radar: range, azimuth, range rate (Doppler) ----------------
Eigen::VectorXd RadarModel::h(const Eigen::Vector4d& x) const {
  const double px = x(0), py = x(1), vx = x(2), vy = x(3);
  const double r = std::max(std::hypot(px, py), 1e-6);
  Eigen::VectorXd z(3);
  z << r, std::atan2(py, px), (px * vx + py * vy) / r;
  return z;
}

Eigen::MatrixXd RadarModel::H(const Eigen::Vector4d& x) const {
  const double px = x(0), py = x(1), vx = x(2), vy = x(3);
  const double r2 = std::max(px * px + py * py, 1e-9);
  const double r = std::sqrt(r2);
  const double r3 = r2 * r;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 4);
  H(0, 0) = px / r;
  H(0, 1) = py / r;
  H(1, 0) = -py / r2;
  H(1, 1) = px / r2;
  H(2, 0) = py * (vx * py - vy * px) / r3;
  H(2, 1) = px * (vy * px - vx * py) / r3;
  H(2, 2) = px / r;
  H(2, 3) = py / r;
  return H;
}

Eigen::MatrixXd RadarModel::R() const {
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(3, 3);
  R(0, 0) = sr_ * sr_;
  R(1, 1) = sa_ * sa_;
  R(2, 2) = srr_ * srr_;
  return R;
}

Eigen::VectorXd RadarModel::residual(const Eigen::VectorXd& z, const Eigen::VectorXd& zhat) const {
  Eigen::VectorXd y = z - zhat;
  y(1) = wrap_angle(y(1));
  return y;
}

// ---------------- Camera: bearing only ----------------
Eigen::VectorXd CameraModel::h(const Eigen::Vector4d& x) const {
  Eigen::VectorXd z(1);
  z << std::atan2(x(1), x(0));
  return z;
}

Eigen::MatrixXd CameraModel::H(const Eigen::Vector4d& x) const {
  const double r2 = std::max(x(0) * x(0) + x(1) * x(1), 1e-9);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, 4);
  H(0, 0) = -x(1) / r2;
  H(0, 1) = x(0) / r2;
  return H;
}

Eigen::MatrixXd CameraModel::R() const { return Eigen::MatrixXd::Identity(1, 1) * sa_ * sa_; }

Eigen::VectorXd CameraModel::residual(const Eigen::VectorXd& z, const Eigen::VectorXd& zhat) const {
  Eigen::VectorXd y = z - zhat;
  y(0) = wrap_angle(y(0));
  return y;
}

// ---------------- Suite ----------------
SensorSuite::SensorSuite(const SensorNoise& n, const SensorLayout& l)
    : noise_(n),
      layout_(l),
      lidar_(n.lidar_pos),
      radar_(n.radar_range, n.radar_azimuth, n.radar_range_rate),
      camera_(n.camera_azimuth) {}

const MeasurementModel& SensorSuite::model(SensorType s) const {
  switch (s) {
    case SensorType::Lidar: return lidar_;
    case SensorType::Radar: return radar_;
    case SensorType::Camera: return camera_;
  }
  throw std::invalid_argument("unknown sensor");
}

const FieldOfView& SensorSuite::fov(SensorType s) const {
  switch (s) {
    case SensorType::Lidar: return layout_.lidar;
    case SensorType::Radar: return layout_.radar;
    case SensorType::Camera: return layout_.camera;
  }
  throw std::invalid_argument("unknown sensor");
}

}  // namespace fusion
