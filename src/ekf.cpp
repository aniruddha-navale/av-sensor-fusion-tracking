#include "fusion/ekf.hpp"

namespace fusion {

ConstantVelocityEKF::ConstantVelocityEKF(const Eigen::Vector4d& x0, const Eigen::Matrix4d& P0,
                                         double accel_noise_std)
    : x_(x0), P_(P0), q_(accel_noise_std * accel_noise_std) {}

void ConstantVelocityEKF::predict(double dt) {
  if (dt <= 0.0) return;
  Eigen::Matrix4d F = Eigen::Matrix4d::Identity();
  F(0, 2) = dt;
  F(1, 3) = dt;

  const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt3 * dt;
  Eigen::Matrix4d Q = Eigen::Matrix4d::Zero();
  Q(0, 0) = Q(1, 1) = dt4 / 4.0;
  Q(0, 2) = Q(2, 0) = Q(1, 3) = Q(3, 1) = dt3 / 2.0;
  Q(2, 2) = Q(3, 3) = dt2;
  Q *= q_;

  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;
}

Eigen::MatrixXd ConstantVelocityEKF::innovation_covariance(const MeasurementModel& m) const {
  const Eigen::MatrixXd H = m.H(x_);
  return H * P_ * H.transpose() + m.R();
}

double ConstantVelocityEKF::nis(const Eigen::VectorXd& z, const MeasurementModel& m) const {
  const Eigen::VectorXd y = m.residual(z, m.h(x_));
  const Eigen::MatrixXd S = innovation_covariance(m);
  return y.dot(S.ldlt().solve(y));
}

void ConstantVelocityEKF::update(const Eigen::VectorXd& z, const MeasurementModel& m) {
  const Eigen::MatrixXd H = m.H(x_);
  const Eigen::MatrixXd S = H * P_ * H.transpose() + m.R();
  const Eigen::MatrixXd K = P_ * H.transpose() * S.inverse();
  const Eigen::VectorXd y = m.residual(z, m.h(x_));
  x_ = x_ + K * y;
  const Eigen::Matrix4d I_KH = Eigen::Matrix4d::Identity() - K * H;
  P_ = I_KH * P_ * I_KH.transpose() + K * m.R() * K.transpose();
}

}  // namespace fusion
