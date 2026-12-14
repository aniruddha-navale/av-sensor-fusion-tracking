#include <gtest/gtest.h>

#include "fusion/sensor_models.hpp"

using namespace fusion;

// Compare an analytic Jacobian with central finite differences.
static void expect_jacobian_matches(const MeasurementModel& m, const Eigen::Vector4d& x) {
  const Eigen::MatrixXd H = m.H(x);
  const double eps = 1e-6;
  for (int k = 0; k < 4; ++k) {
    Eigen::Vector4d xp = x, xm = x;
    xp(k) += eps;
    xm(k) -= eps;
    const Eigen::VectorXd num = m.residual(m.h(xp), m.h(xm)) / (2 * eps);
    for (int r = 0; r < m.dim(); ++r) EXPECT_NEAR(H(r, k), num(r), 1e-5) << "row " << r << " col " << k;
  }
}

TEST(SensorModels, RadarJacobianMatchesFiniteDifferences) {
  RadarModel radar(0.3, 0.01, 0.1);
  expect_jacobian_matches(radar, Eigen::Vector4d(12.0, -5.0, 3.0, 1.5));
  expect_jacobian_matches(radar, Eigen::Vector4d(-8.0, 20.0, -4.0, 0.2));
}

TEST(SensorModels, CameraJacobianMatchesFiniteDifferences) {
  CameraModel cam(0.005);
  expect_jacobian_matches(cam, Eigen::Vector4d(15.0, 3.0, 1.0, 0.0));
}

TEST(SensorModels, RadarRangeRateIsRadialVelocity) {
  RadarModel radar(0.3, 0.01, 0.1);
  // Target straight ahead, closing at 5 m/s.
  const Eigen::VectorXd z = radar.h(Eigen::Vector4d(20.0, 0.0, -5.0, 2.0));
  EXPECT_NEAR(z(0), 20.0, 1e-9);
  EXPECT_NEAR(z(1), 0.0, 1e-9);
  EXPECT_NEAR(z(2), -5.0, 1e-9);  // lateral velocity is invisible to Doppler here
}

TEST(SensorModels, AngleResidualWraps) {
  CameraModel cam(0.005);
  Eigen::VectorXd z(1), zh(1);
  z << M_PI - 0.01;
  zh << -M_PI + 0.01;
  EXPECT_NEAR(cam.residual(z, zh)(0), -0.02, 1e-9);
}
