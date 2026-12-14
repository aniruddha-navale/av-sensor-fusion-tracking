#include "fusion/metrics.hpp"

#include <cmath>

#include "fusion/association.hpp"

namespace fusion {

void TrackingEvaluator::add_frame(const std::vector<GroundTruth>& truth,
                                  const std::vector<Track>& tracks) {
  s_.frames++;
  s_.gt_objects += static_cast<int>(truth.size());
  const int ng = static_cast<int>(truth.size());
  const int nt = static_cast<int>(tracks.size());
  std::vector<int> assign(ng, -1);

  if (ng > 0 && nt > 0) {
    Eigen::MatrixXd cost(ng, nt);
    for (int i = 0; i < ng; ++i) {
      for (int j = 0; j < nt; ++j) {
        const double d = (truth[i].x.head<2>() - tracks[j].ekf.x().head<2>()).norm();
        cost(i, j) = d < match_dist_ ? d : 1e6;
      }
    }
    assign = hungarian(cost);
    for (int i = 0; i < ng; ++i) {
      if (assign[i] >= 0 && cost(i, assign[i]) >= 1e6) assign[i] = -1;
    }
  }

  int matched = 0;
  for (int i = 0; i < ng; ++i) {
    const int j = assign[i];
    if (j < 0) {
      s_.misses++;
      continue;
    }
    matched++;
    const Eigen::Vector4d e = truth[i].x - tracks[j].ekf.x();
    pos_sq_ += e.head<2>().squaredNorm();
    vel_sq_ += e.tail<2>().squaredNorm();

    const int tid = tracks[j].id;
    auto it = last_track_for_truth_.find(truth[i].id);
    if (it != last_track_for_truth_.end() && it->second != tid) s_.id_switches++;
    last_track_for_truth_[truth[i].id] = tid;

    const ObjectClass c = tracks[j].cls();
    if (c != ObjectClass::Unknown) {
      classified_++;
      if (c == truth[i].cls) correct_class_++;
    }
  }
  s_.matches += matched;
  s_.false_tracks += nt - matched;
}

TrackingEvaluator::Summary TrackingEvaluator::summary() const {
  Summary out = s_;
  if (out.matches > 0) {
    out.pos_rmse = std::sqrt(pos_sq_ / out.matches);
    out.vel_rmse = std::sqrt(vel_sq_ / out.matches);
  }
  if (out.gt_objects > 0) {
    out.mota = 1.0 - static_cast<double>(out.misses + out.false_tracks + out.id_switches) /
                         out.gt_objects;
  }
  out.class_accuracy = classified_ > 0 ? static_cast<double>(correct_class_) / classified_ : 0.0;
  return out;
}

}  // namespace fusion
