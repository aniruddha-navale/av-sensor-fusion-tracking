#include "fusion/tracker.hpp"

#include <algorithm>

#include "fusion/association.hpp"

namespace fusion {

ObjectClass Track::cls() const {
  int best = 0;
  for (int c = 1; c < 4; ++c) {
    if (class_votes[c] > class_votes[best]) best = c;
  }
  return class_votes[best] > 0.0 ? static_cast<ObjectClass>(best) : ObjectClass::Unknown;
}

MultiSensorTracker::MultiSensorTracker(const TrackerConfig& cfg, const SensorSuite& sensors)
    : cfg_(cfg), sensors_(sensors) {}

bool MultiSensorTracker::sensor_enabled(SensorType s) const {
  switch (s) {
    case SensorType::Lidar: return cfg_.use_lidar;
    case SensorType::Radar: return cfg_.use_radar;
    case SensorType::Camera: return cfg_.use_camera;
  }
  return false;
}

void MultiSensorTracker::predict_to(double t) {
  if (!started_) {
    time_ = t;
    started_ = true;
    return;
  }
  const double dt = t - time_;
  if (dt <= 0.0) return;
  for (auto& trk : tracks_) trk.ekf.predict(dt);
  time_ = t;
}

void MultiSensorTracker::spawn_track(const Detection& d) {
  Eigen::Vector4d x0 = Eigen::Vector4d::Zero();
  Eigen::Matrix4d P0 = Eigen::Matrix4d::Zero();
  const double pv = cfg_.init_pos_std * cfg_.init_pos_std;
  const double vv = cfg_.init_vel_std * cfg_.init_vel_std;

  if (d.sensor == SensorType::Lidar) {
    x0.head<2>() = d.z.head<2>();
    P0.diagonal() << pv, pv, vv, vv;
  } else if (d.sensor == SensorType::Radar) {
    if (!cfg_.spawn_from_radar) return;
    const double r = d.z(0), az = d.z(1), rr = d.z(2);
    x0 << r * std::cos(az), r * std::sin(az), rr * std::cos(az), rr * std::sin(az);
    P0.diagonal() << pv, pv, vv, vv;
  } else {
    return;  // a bearing-only camera detection cannot initialise a 2D track
  }

  Track trk{next_id_++, ConstantVelocityEKF(x0, P0, cfg_.accel_noise_std), TrackStatus::Tentative,
            0, d.t, {}, {}, {}};
  trk.history.push_back(true);
  trk.updates_by_sensor[static_cast<int>(d.sensor)]++;
  tracks_.push_back(std::move(trk));
}

void MultiSensorTracker::process(const std::vector<Detection>& detections) {
  if (detections.empty()) return;
  process(Scan{detections.front().t, detections.front().sensor, detections});
}

void MultiSensorTracker::process(const Scan& scan) {
  const SensorType sensor = scan.sensor;
  if (!sensor_enabled(sensor)) return;
  const double t = scan.t;
  const std::vector<Detection>& dets = scan.detections;
  predict_to(t);

  const MeasurementModel& model = sensors_.model(sensor);
  const FieldOfView& fov = sensors_.fov(sensor);
  const double gate = chi2_gate_99(model.dim());
  const double BIG = 1e6;

  const int nt = static_cast<int>(tracks_.size());
  const int nd = static_cast<int>(dets.size());
  std::vector<int> track_for_det(nd, -1);

  if (nt > 0 && nd > 0) {
    Eigen::MatrixXd cost(nt, nd);
    for (int i = 0; i < nt; ++i) {
      for (int j = 0; j < nd; ++j) {
        const double d2 = tracks_[i].ekf.nis(dets[j].z, model);
        cost(i, j) = d2 < gate ? d2 : BIG;
      }
    }
    const std::vector<int> assign = hungarian(cost);
    for (int i = 0; i < nt; ++i) {
      const int j = assign[i];
      if (j >= 0 && cost(i, j) < BIG) track_for_det[j] = i;
    }
  }

  std::vector<bool> track_hit(nt, false);
  for (int j = 0; j < nd; ++j) {
    const int i = track_for_det[j];
    if (i < 0) continue;
    Track& trk = tracks_[i];
    trk.ekf.update(dets[j].z, model);
    trk.last_update = t;
    trk.updates_by_sensor[static_cast<int>(sensor)]++;
    if (sensor == SensorType::Camera && dets[j].label != ObjectClass::Unknown) {
      trk.class_votes[static_cast<int>(dets[j].label)] += dets[j].score;
    }
    track_hit[i] = true;
  }

  // Track management runs on position sensors only (a bearing-only camera cannot confirm or
  // kill tracks), and a miss only counts if the track is inside this sensor's field of view.
  if (sensor != SensorType::Camera) {
    for (int i = 0; i < nt; ++i) {
      Track& trk = tracks_[i];
      const bool visible = fov.contains(trk.ekf.x()(0), trk.ekf.x()(1));
      if (!track_hit[i] && !visible) continue;
      trk.history.push_back(track_hit[i]);
      while (static_cast<int>(trk.history.size()) > cfg_.confirm_window) trk.history.pop_front();
      trk.consecutive_misses = track_hit[i] ? 0 : trk.consecutive_misses + 1;
      const int hits = static_cast<int>(std::count(trk.history.begin(), trk.history.end(), true));
      if (trk.status == TrackStatus::Tentative && hits >= cfg_.confirm_hits) {
        trk.status = TrackStatus::Confirmed;
      }
    }
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                 [&](const Track& trk) {
                                   const int limit = trk.status == TrackStatus::Confirmed
                                                         ? cfg_.max_misses_confirmed
                                                         : cfg_.max_misses_tentative;
                                   // Tracks that leave the coverage of every position
                                   // sensor can no longer be maintained: drop them.
                                   const double px = trk.ekf.x()(0), py = trk.ekf.x()(1);
                                   const bool covered =
                                       (cfg_.use_lidar && sensors_.fov(SensorType::Lidar).contains(px, py)) ||
                                       (cfg_.use_radar && sensors_.fov(SensorType::Radar).contains(px, py));
                                   return trk.consecutive_misses > limit || !covered;
                                 }),
                  tracks_.end());

    for (int j = 0; j < nd; ++j) {
      if (track_for_det[j] < 0) spawn_track(dets[j]);
    }
  }
}

std::vector<Track> MultiSensorTracker::confirmed() const {
  std::vector<Track> out;
  for (const auto& trk : tracks_) {
    if (trk.status == TrackStatus::Confirmed) out.push_back(trk);
  }
  return out;
}

}  // namespace fusion
