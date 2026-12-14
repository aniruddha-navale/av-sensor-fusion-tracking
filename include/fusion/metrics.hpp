#pragma once

#include <map>
#include <vector>

#include "fusion/tracker.hpp"

namespace fusion {

/// CLEAR-MOT style evaluation: each frame, confirmed tracks are matched to ground truth with the
/// Hungarian algorithm on Euclidean distance (match if closer than `match_dist`).
class TrackingEvaluator {
 public:
  explicit TrackingEvaluator(double match_dist = 2.0) : match_dist_(match_dist) {}

  void add_frame(const std::vector<GroundTruth>& truth, const std::vector<Track>& tracks);

  struct Summary {
    int frames = 0;
    int gt_objects = 0;
    int matches = 0;
    int misses = 0;
    int false_tracks = 0;
    int id_switches = 0;
    double pos_rmse = 0.0;
    double vel_rmse = 0.0;
    double mota = 0.0;
    double class_accuracy = 0.0;  // over matches whose track has a class
  };
  Summary summary() const;

 private:
  double match_dist_;
  Summary s_;
  double pos_sq_ = 0.0, vel_sq_ = 0.0;
  int classified_ = 0, correct_class_ = 0;
  std::map<int, int> last_track_for_truth_;
};

}  // namespace fusion
