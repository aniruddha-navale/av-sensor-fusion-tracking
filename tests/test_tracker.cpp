#include <gtest/gtest.h>

#include "fusion/metrics.hpp"
#include "fusion/scenario.hpp"
#include "fusion/tracker.hpp"

using namespace fusion;

static Detection lidar_det(double t, double x, double y) {
  return Detection{t, SensorType::Lidar, Eigen::Vector2d(x, y)};
}

TEST(Tracker, ConfirmsAfterMOfNAndDeletesAfterMisses) {
  MultiSensorTracker tracker;
  for (int k = 0; k < 3; ++k) tracker.process({lidar_det(0.1 * k, 10.0 + 0.5 * k, 2.0)});
  ASSERT_EQ(tracker.confirmed().size(), 1u);

  // The lidar keeps scanning but no longer sees the object.
  for (int k = 3; k < 12; ++k) tracker.process(Scan{0.1 * k, SensorType::Lidar, {}});
  EXPECT_TRUE(tracker.confirmed().empty());
}

TEST(Tracker, CameraCannotSpawnTracksButClassifies) {
  MultiSensorTracker tracker;
  Eigen::VectorXd az(1);
  az << 0.0;
  Detection cam{0.0, SensorType::Camera, az, ObjectClass::Pedestrian, 0.9};
  tracker.process({cam});
  EXPECT_TRUE(tracker.tracks().empty());

  for (int k = 0; k < 4; ++k) tracker.process({lidar_det(0.1 * k, 12.0, 0.0)});
  cam.t = 0.35;
  tracker.process({cam});
  ASSERT_EQ(tracker.confirmed().size(), 1u);
  EXPECT_EQ(tracker.confirmed().front().cls(), ObjectClass::Pedestrian);
}

TEST(Tracker, TwoCrossingTargetsKeepTheirIds) {
  MultiSensorTracker tracker;
  std::vector<int> ids_at_start;
  for (int k = 0; k <= 40; ++k) {
    const double t = 0.1 * k;
    tracker.process({lidar_det(t, 20.0, -6.0 + 3.0 * t), lidar_det(t, 20.0 + 0.0, 6.0 - 3.0 * t)});
    if (k == 5) {
      for (const auto& trk : tracker.confirmed()) ids_at_start.push_back(trk.id);
    }
  }
  ASSERT_EQ(ids_at_start.size(), 2u);
  for (const auto& trk : tracker.confirmed()) {
    EXPECT_NE(std::find(ids_at_start.begin(), ids_at_start.end(), trk.id), ids_at_start.end());
  }
}

TEST(Tracker, TrackOutsideRadarFieldOfViewSurvivesRadarScans) {
  MultiSensorTracker tracker;
  for (int k = 0; k < 4; ++k) tracker.process({lidar_det(0.1 * k, -15.0, 0.0)});  // behind the car
  for (int k = 0; k < 20; ++k) tracker.process(Scan{0.4 + 0.01 * k, SensorType::Radar, {}});
  EXPECT_EQ(tracker.confirmed().size(), 1u);
}

TEST(Tracker, FusionBeatsLidarOnlyOnVelocity) {
  double vel_lidar = 0, vel_fused = 0;
  for (unsigned seed = 1; seed <= 5; ++seed) {
    ScenarioConfig sc;
    sc.seed = seed;
    const auto data = generate_scenario(sc);
    for (int variant = 0; variant < 2; ++variant) {
      TrackerConfig tc;
      tc.use_radar = variant == 1;
      tc.use_camera = variant == 1;
      MultiSensorTracker tracker(tc);
      TrackingEvaluator eval;
      size_t e = 0;
      for (const auto& scan : data.scans) {
        tracker.process(scan);
        if (scan.sensor == SensorType::Lidar) {
          eval.add_frame(data.truth_at_eval[e++], tracker.confirmed());
        }
      }
      (variant == 0 ? vel_lidar : vel_fused) += eval.summary().vel_rmse;
    }
  }
  EXPECT_LT(vel_fused, vel_lidar);
}
