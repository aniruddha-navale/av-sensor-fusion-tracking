#pragma once

#include <array>
#include <deque>
#include <vector>

#include "fusion/ekf.hpp"

namespace fusion {

enum class TrackStatus { Tentative, Confirmed };

struct Track {
  int id = 0;
  ConstantVelocityEKF ekf;
  TrackStatus status = TrackStatus::Tentative;
  int consecutive_misses = 0;
  double last_update = 0.0;
  std::deque<bool> history;                  // hit/miss over the last N position-sensor scans
  std::array<double, 4> class_votes{};       // camera evidence per ObjectClass
  std::array<int, 3> updates_by_sensor{};    // lidar, radar, camera

  ObjectClass cls() const;
};

struct TrackerConfig {
  double accel_noise_std = 2.0;   // m/s^2, process noise of the CV model
  double init_pos_std = 1.0;      // m
  double init_vel_std = 6.0;      // m/s
  int confirm_hits = 3;           // M ...
  int confirm_window = 5;         // ... out of N scans
  int max_misses_tentative = 2;
  int max_misses_confirmed = 6;
  bool use_lidar = true;
  bool use_radar = true;
  bool use_camera = true;
  bool spawn_from_radar = false;  // radar clutter is dense; by default only lidar starts tracks
};

/// Asynchronous multi-sensor tracker: each scan (one sensor, one timestamp) is processed as it
/// arrives. Tracks are predicted to the scan time, associated with global nearest neighbour
/// (Hungarian on Mahalanobis distance with chi-square gating) and updated with the EKF.
class MultiSensorTracker {
 public:
  explicit MultiSensorTracker(const TrackerConfig& cfg = TrackerConfig{},
                              const SensorSuite& sensors = SensorSuite{});

  /// Process one sensor scan (possibly empty).
  void process(const Scan& scan);

  /// Convenience overload: all detections must come from the same sensor and timestamp.
  void process(const std::vector<Detection>& detections);

  /// Predict every track to time t without a measurement (for output / evaluation).
  void predict_to(double t);

  const std::vector<Track>& tracks() const { return tracks_; }
  std::vector<Track> confirmed() const;

 private:
  bool sensor_enabled(SensorType s) const;
  void spawn_track(const Detection& d);

  TrackerConfig cfg_;
  SensorSuite sensors_;
  std::vector<Track> tracks_;
  double time_ = 0.0;
  bool started_ = false;
  int next_id_ = 1;
};

}  // namespace fusion
