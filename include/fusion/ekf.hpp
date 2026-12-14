#pragma once

#include "fusion/sensor_models.hpp"

namespace fusion {

/// Extended Kalman filter with a constant-velocity motion model and white-noise acceleration.
class ConstantVelocityEKF {
 public:
  ConstantVelocityEKF(const Eigen::Vector4d& x0, const Eigen::Matrix4d& P0, double accel_noise_std);

  void predict(double dt);

  /// Innovation covariance S = H P H^T + R for a model.
  Eigen::MatrixXd innovation_covariance(const MeasurementModel& m) const;

  /// Normalised innovation squared (squared Mahalanobis distance), used for gating and association.
  double nis(const Eigen::VectorXd& z, const MeasurementModel& m) const;

  /// Measurement update (Joseph form, keeps P symmetric and positive definite).
  void update(const Eigen::VectorXd& z, const MeasurementModel& m);

  const Eigen::Vector4d& x() const { return x_; }
  const Eigen::Matrix4d& P() const { return P_; }

 private:
  Eigen::Vector4d x_;
  Eigen::Matrix4d P_;
  double q_;  // acceleration noise variance
};

}  // namespace fusion
