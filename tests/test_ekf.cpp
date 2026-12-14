#include <gtest/gtest.h>

#include <random>

#include "fusion/ekf.hpp"

using namespace fusion;

TEST(EKF, PredictMovesWithVelocityAndGrowsCovariance) {
  Eigen::Vector4d x0(0, 0, 2, -1);
  Eigen::Matrix4d P0 = Eigen::Matrix4d::Identity();
  ConstantVelocityEKF ekf(x0, P0, 1.0);
  ekf.predict(0.5);
  EXPECT_NEAR(ekf.x()(0), 1.0, 1e-12);
  EXPECT_NEAR(ekf.x()(1), -0.5, 1e-12);
  EXPECT_GT(ekf.P()(0, 0), 1.0);
}

TEST(EKF, LidarUpdatesConvergeToTruth) {
  std::mt19937 rng(1);
  std::normal_distribution<double> n(0, 0.15);
  LidarModel lidar(0.15);
  ConstantVelocityEKF ekf(Eigen::Vector4d(0, 0, 0, 0), Eigen::Matrix4d::Identity() * 25.0, 0.5);
  const Eigen::Vector2d v(4.0, 1.0);
  for (int k = 1; k <= 100; ++k) {
    ekf.predict(0.1);
    const Eigen::Vector2d p = v * (0.1 * k);
    ekf.update(Eigen::Vector2d(p(0) + n(rng), p(1) + n(rng)), lidar);
  }
  EXPECT_NEAR(ekf.x()(2), 4.0, 0.3);
  EXPECT_NEAR(ekf.x()(3), 1.0, 0.3);
}

TEST(EKF, RadarDopplerSpeedsUpVelocityConvergence) {
  // With identical position noise, adding the range-rate measurement should give a better
  // radial velocity estimate after only a few updates.
  LidarModel lidar(0.4);
  RadarModel radar(0.4, 0.004, 0.1);
  const Eigen::Vector4d truth0(30, 0, -8, 0);
  ConstantVelocityEKF a(Eigen::Vector4d(30, 0, 0, 0), Eigen::Matrix4d::Identity() * 25.0, 0.5);
  ConstantVelocityEKF b = a;
  for (int k = 1; k <= 3; ++k) {
    a.predict(0.1);
    b.predict(0.1);
    const Eigen::Vector4d s(30 - 0.8 * k, 0, -8, 0);
    a.update(s.head<2>(), lidar);
    b.update(radar.h(s), radar);
  }
  EXPECT_LT(std::abs(b.x()(2) - truth0(2)), std::abs(a.x()(2) - truth0(2)));
}

TEST(EKF, CovarianceStaysSymmetricPositiveDefinite) {
  RadarModel radar(0.4, 0.02, 0.2);
  ConstantVelocityEKF ekf(Eigen::Vector4d(10, 5, 1, 1), Eigen::Matrix4d::Identity() * 10.0, 2.0);
  for (int k = 0; k < 200; ++k) {
    ekf.predict(0.05);
    ekf.update(radar.h(Eigen::Vector4d(10 + 0.05 * k, 5 + 0.05 * k, 1, 1)), radar);
  }
  const Eigen::Matrix4d P = ekf.P();
  EXPECT_LT((P - P.transpose()).norm(), 1e-9);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> es(P);
  EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);
}
