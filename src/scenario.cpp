#include "fusion/scenario.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace fusion {
namespace {

struct Target {
  int id;
  ObjectClass cls;
  double x, y, heading, speed, turn_rate;

  Eigen::Vector4d state_at(double t) const {
    // Constant turn rate and velocity, closed form.
    double px, py, h;
    if (std::abs(turn_rate) < 1e-6) {
      h = heading;
      px = x + speed * std::cos(heading) * t;
      py = y + speed * std::sin(heading) * t;
    } else {
      h = heading + turn_rate * t;
      px = x + speed / turn_rate * (std::sin(h) - std::sin(heading));
      py = y - speed / turn_rate * (std::cos(h) - std::cos(heading));
    }
    Eigen::Vector4d s;
    s << px, py, speed * std::cos(h), speed * std::sin(h);
    return s;
  }
};

}  // namespace

ScenarioData generate_scenario(const ScenarioConfig& cfg) {
  std::mt19937 rng(cfg.seed);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::normal_distribution<double> N(0.0, 1.0);
  auto uni = [&](double a, double b) { return a + (b - a) * U(rng); };

  std::vector<Target> targets;
  int id = 1;
  for (int i = 0; i < cfg.n_cars; ++i) {
    // Oncoming and same-direction traffic on parallel lanes, some vehicles turning.
    const bool oncoming = i % 2 == 1;
    const double lane_y = oncoming ? uni(3.0, 7.5) : uni(-7.5, -3.0);
    const double x0 = oncoming ? uni(35.0, 60.0) : uni(5.0, 30.0);
    const double heading = oncoming ? M_PI : 0.0;
    const double turn = (i % 3 == 2) ? uni(-0.06, 0.06) : 0.0;
    targets.push_back({id++, ObjectClass::Car, x0, lane_y, heading, uni(6.0, 13.0), turn});
  }
  for (int i = 0; i < cfg.n_pedestrians; ++i) {
    targets.push_back({id++, ObjectClass::Pedestrian, uni(8.0, 30.0), uni(-12.0, 12.0),
                       uni(-M_PI, M_PI), uni(0.9, 1.6), 0.0});
  }
  for (int i = 0; i < cfg.n_cyclists; ++i) {
    targets.push_back({id++, ObjectClass::Cyclist, uni(5.0, 35.0), uni(-10.0, 10.0),
                       uni(-0.5, 0.5), uni(3.5, 6.0), uni(-0.03, 0.03)});
  }

  struct Event {
    double t;
    SensorType s;
  };
  std::vector<Event> events;
  auto add_events = [&](double rate, SensorType s, double offset) {
    for (double t = offset; t <= cfg.duration + 1e-9; t += 1.0 / rate) events.push_back({t, s});
  };
  add_events(cfg.lidar_rate, SensorType::Lidar, 0.0);
  add_events(cfg.radar_rate, SensorType::Radar, 0.013);
  add_events(cfg.camera_rate, SensorType::Camera, 0.021);
  std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) { return a.t < b.t; });

  const SensorNoise& n = cfg.noise;
  ScenarioData data;

  auto poisson = [&](double mean) { return std::poisson_distribution<int>(mean)(rng); };
  const SensorLayout& L = cfg.layout;
  auto in_range = [&](const Eigen::Vector4d& s) { return s.head<2>().norm() < L.lidar.max_range; };

  for (const Event& ev : events) {
    std::vector<Detection> scan;
    std::vector<GroundTruth> truth;
    for (const Target& tg : targets) {
      const Eigen::Vector4d s = tg.state_at(ev.t);
      if (ev.s == SensorType::Lidar && in_range(s)) truth.push_back({ev.t, tg.id, tg.cls, s});
      if (!in_range(s)) continue;
      const double r = s.head<2>().norm();
      const double az = std::atan2(s(1), s(0));

      Detection d;
      d.t = ev.t;
      d.sensor = ev.s;
      d.truth_id = tg.id;
      if (ev.s == SensorType::Lidar) {
        if (U(rng) > cfg.pd_lidar) continue;
        d.z = Eigen::Vector2d(s(0) + n.lidar_pos * N(rng), s(1) + n.lidar_pos * N(rng));
      } else if (ev.s == SensorType::Radar) {
        if (!L.radar.contains(s(0), s(1)) || U(rng) > cfg.pd_radar) continue;
        const double rr = (s(0) * s(2) + s(1) * s(3)) / r;
        d.z = Eigen::Vector3d(r + n.radar_range * N(rng), az + n.radar_azimuth * N(rng),
                              rr + n.radar_range_rate * N(rng));
      } else {
        if (!L.camera.contains(s(0), s(1)) || s(0) < 1.0 || U(rng) > cfg.pd_camera) continue;
        Eigen::VectorXd z(1);
        z << az + n.camera_azimuth * N(rng);
        d.z = z;
        if (U(rng) < cfg.camera_label_accuracy) {
          d.label = tg.cls;
        } else {
          d.label = static_cast<ObjectClass>(1 + (static_cast<int>(tg.cls) + int(U(rng) * 2)) % 3);
        }
        d.score = uni(0.6, 0.99);
      }
      scan.push_back(d);
    }

    // Clutter (false alarms) uniform over each sensor's field of view.
    if (ev.s == SensorType::Lidar) {
      for (int k = poisson(cfg.clutter_lidar); k > 0; --k) {
        Detection d{ev.t, ev.s, Eigen::Vector2d(uni(-40, 60), uni(-25, 25))};
        scan.push_back(d);
      }
    } else if (ev.s == SensorType::Radar) {
      for (int k = poisson(cfg.clutter_radar); k > 0; --k) {
        Detection d{ev.t, ev.s,
                    Eigen::Vector3d(uni(2, L.radar.max_range), uni(-L.radar.half_angle, L.radar.half_angle),
                                    uni(-15, 15))};
        scan.push_back(d);
      }
    }

    std::shuffle(scan.begin(), scan.end(), rng);
    data.scans.push_back(Scan{ev.t, ev.s, std::move(scan)});
    if (ev.s == SensorType::Lidar) {
      data.eval_times.push_back(ev.t);
      data.truth_at_eval.push_back(std::move(truth));
    }
  }
  return data;
}

}  // namespace fusion
