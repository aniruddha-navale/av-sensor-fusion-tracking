// Runs the synthetic scene through three sensor configurations and prints CLEAR-MOT metrics.
// Usage: run_scenario [num_seeds=20] [csv_out=tracks.csv]
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "fusion/metrics.hpp"
#include "fusion/scenario.hpp"
#include "fusion/tracker.hpp"

using namespace fusion;

struct Totals {
  double pos = 0, vel = 0, mota = 0, cls = 0;
  int idsw = 0, fp = 0, fn = 0;
};

static TrackingEvaluator::Summary run(const ScenarioData& data, const TrackerConfig& cfg,
                                      std::ofstream* csv) {
  MultiSensorTracker tracker(cfg);
  TrackingEvaluator eval;
  size_t next_eval = 0;
  for (const auto& scan : data.scans) {
    tracker.process(scan);
    if (scan.sensor != SensorType::Lidar) continue;
    // Evaluate on every lidar frame; all configurations are scored at the same timestamps.
    while (next_eval < data.eval_times.size() && data.eval_times[next_eval] <= scan.t + 1e-9) {
      tracker.predict_to(data.eval_times[next_eval]);
      const auto tracks = tracker.confirmed();
      eval.add_frame(data.truth_at_eval[next_eval], tracks);
      if (csv) {
        for (const auto& g : data.truth_at_eval[next_eval]) {
          *csv << "truth," << g.t << ',' << g.id << ',' << g.x(0) << ',' << g.x(1) << ','
               << g.x(2) << ',' << g.x(3) << ',' << to_string(g.cls) << '\n';
        }
        for (const auto& trk : tracks) {
          const auto& x = trk.ekf.x();
          *csv << "track," << data.eval_times[next_eval] << ',' << trk.id << ',' << x(0) << ','
               << x(1) << ',' << x(2) << ',' << x(3) << ',' << to_string(trk.cls()) << '\n';
        }
      }
      ++next_eval;
    }
  }
  return eval.summary();
}

int main(int argc, char** argv) {
  const int seeds = argc > 1 ? std::atoi(argv[1]) : 20;
  const std::string csv_path = argc > 2 ? argv[2] : "tracks.csv";

  struct Variant {
    const char* name;
    bool lidar, radar, camera;
  };
  const Variant variants[] = {{"LiDAR only", true, false, false},
                              {"LiDAR + radar", true, true, false},
                              {"LiDAR + radar + camera", true, true, true}};

  std::ofstream csv(csv_path);
  csv << "kind,t,id,x,y,vx,vy,class\n";

  std::printf("Monte Carlo over %d scenarios (30 s each, 9 road users, clutter on)\n\n", seeds);
  std::printf("%-24s %9s %9s %7s %7s %7s %7s %8s\n", "configuration", "pos RMSE", "vel RMSE",
              "MOTA", "IDSW", "FP", "FN", "class acc");
  for (const auto& v : variants) {
    Totals tot;
    for (int s = 0; s < seeds; ++s) {
      ScenarioConfig sc;
      sc.seed = 100 + s;
      const ScenarioData data = generate_scenario(sc);
      TrackerConfig tc;
      tc.use_lidar = v.lidar;
      tc.use_radar = v.radar;
      tc.use_camera = v.camera;
      const bool write = (s == 0 && v.camera);
      const auto r = run(data, tc, write ? &csv : nullptr);
      tot.pos += r.pos_rmse;
      tot.vel += r.vel_rmse;
      tot.mota += r.mota;
      tot.cls += r.class_accuracy;
      tot.idsw += r.id_switches;
      tot.fp += r.false_tracks;
      tot.fn += r.misses;
    }
    std::printf("%-24s %8.3fm %7.3fm/s %7.3f %7d %7d %7d %8.1f%%\n", v.name, tot.pos / seeds,
                tot.vel / seeds, tot.mota / seeds, tot.idsw, tot.fp, tot.fn,
                v.camera ? 100.0 * tot.cls / seeds : 0.0);
  }
  std::printf("\nWrote tracks of the first scenario (full fusion) to %s\n", csv_path.c_str());
  return 0;
}
