#pragma once

#include "fusion/types.hpp"

namespace fusion {

/// Measurement model z = h(x) + v, v ~ N(0, R), for a constant-velocity state [x, y, vx, vy].
class MeasurementModel {
 public:
  virtual ~MeasurementModel() = default;
  virtual int dim() const = 0;
  virtual Eigen::VectorXd h(const Eigen::Vector4d& x) const = 0;
  virtual Eigen::MatrixXd H(const Eigen::Vector4d& x) const = 0;  // Jacobian of h
  virtual Eigen::MatrixXd R() const = 0;
  /// Innovation z - h(x); angle components are wrapped to [-pi, pi].
  virtual Eigen::VectorXd residual(const Eigen::VectorXd& z, const Eigen::VectorXd& zhat) const {
    return z - zhat;
  }
};

struct SensorNoise {
  double lidar_pos = 0.15;                   // m
  double radar_range = 0.40;                 // m
  double radar_azimuth = deg2rad(1.5);       // rad
  double radar_range_rate = 0.15;            // m/s
  double camera_azimuth = deg2rad(0.3);      // rad
};

class LidarModel : public MeasurementModel {
 public:
  explicit LidarModel(double sigma) : sigma_(sigma) {}
  int dim() const override { return 2; }
  Eigen::VectorXd h(const Eigen::Vector4d& x) const override;
  Eigen::MatrixXd H(const Eigen::Vector4d& x) const override;
  Eigen::MatrixXd R() const override;

 private:
  double sigma_;
};

class RadarModel : public MeasurementModel {
 public:
  RadarModel(double s_range, double s_az, double s_rr) : sr_(s_range), sa_(s_az), srr_(s_rr) {}
  int dim() const override { return 3; }
  Eigen::VectorXd h(const Eigen::Vector4d& x) const override;
  Eigen::MatrixXd H(const Eigen::Vector4d& x) const override;
  Eigen::MatrixXd R() const override;
  Eigen::VectorXd residual(const Eigen::VectorXd& z, const Eigen::VectorXd& zhat) const override;

 private:
  double sr_, sa_, srr_;
};

/// Monocular camera treated as a bearing-only sensor (azimuth of the box centre).
class CameraModel : public MeasurementModel {
 public:
  explicit CameraModel(double s_az) : sa_(s_az) {}
  int dim() const override { return 1; }
  Eigen::VectorXd h(const Eigen::Vector4d& x) const override;
  Eigen::MatrixXd H(const Eigen::Vector4d& x) const override;
  Eigen::MatrixXd R() const override;
  Eigen::VectorXd residual(const Eigen::VectorXd& z, const Eigen::VectorXd& zhat) const override;

 private:
  double sa_;
};

/// Where each sensor can see (ego frame, azimuth measured from the vehicle x axis).
struct FieldOfView {
  double max_range = 70.0;
  double half_angle = M_PI;  // pi = full 360 deg
  bool contains(double x, double y) const {
    return std::hypot(x, y) < max_range && std::abs(std::atan2(y, x)) <= half_angle;
  }
};

struct SensorLayout {
  FieldOfView lidar{70.0, M_PI};
  FieldOfView radar{70.0, deg2rad(60.0)};
  FieldOfView camera{70.0, deg2rad(50.0)};
};

class SensorSuite {
 public:
  explicit SensorSuite(const SensorNoise& n = SensorNoise{}, const SensorLayout& l = SensorLayout{});
  const MeasurementModel& model(SensorType s) const;
  const FieldOfView& fov(SensorType s) const;
  const SensorNoise& noise() const { return noise_; }

 private:
  SensorNoise noise_;
  SensorLayout layout_;
  LidarModel lidar_;
  RadarModel radar_;
  CameraModel camera_;
};

}  // namespace fusion
