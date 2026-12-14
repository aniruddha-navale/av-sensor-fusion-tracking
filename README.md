# Camera, LiDAR and Radar Multi-Object Tracking (C++17)

Multi-sensor fusion and tracking for automated driving: an **Extended Kalman Filter** per object,
**global nearest neighbour data association** (Hungarian algorithm with chi-square gating on the
Mahalanobis distance) and **M-of-N track management**, fusing asynchronous measurements from

| Sensor | Measurement | Rate | Field of view |
|---|---|---|---|
| LiDAR | object centroid `(x, y)` | 10 Hz | 360 deg, 70 m |
| Radar | range, azimuth, **range rate (Doppler)** | 20 Hz | +/-60 deg |
| Camera | bearing of the 2D box + class label | 15 Hz | +/-50 deg |

A ROS 2 (Humble) node wraps the library so it can run on a vehicle with real detectors.

![tracks](docs/tracks.png)

## Results

Monte Carlo over 20 synthetic urban scenes (30 s each, 4 cars, 3 pedestrians, 2 cyclists, missed
detections and Poisson clutter on every sensor). Scored with CLEAR-MOT style matching at 2 m.

| Configuration | Position RMSE | Velocity RMSE | MOTA | ID switches | False tracks | Missed | Class accuracy |
|---|---|---|---|---|---|---|---|
| LiDAR only | 0.142 m | 0.414 m/s | 0.878 | 453 | 2768 | 463 | n/a |
| LiDAR + radar | 0.110 m | 0.383 m/s | **0.919** | 272 | 1942 | 218 | n/a |
| LiDAR + radar + camera | **0.102 m** | 0.394 m/s | 0.909 | **265** | 2268 | 220 | **99.4%** |

Adding radar cuts position error by **23%**, ID switches by **40%** and missed objects by **53%**,
because the Doppler range rate pins down the radial velocity and keeps tracks alive between LiDAR
frames. The camera adds object classes (car / pedestrian / cyclist) by accumulating classifier votes
on each track. Reproduce with `./build/run_scenario 20`.

## How it works

```
 lidar scan ─┐
 radar scan ─┼─► predict all tracks to scan time (CV model, white-noise acceleration)
camera scan ─┘        │
                      ▼
          cost = Mahalanobis distance (NIS) with chi-square 99% gate
                      │
                      ▼
          Hungarian assignment (global nearest neighbour)
                      │
        ┌─────────────┼───────────────────────────┐
        ▼             ▼                           ▼
   EKF update    unmatched tracks:            unmatched detections:
  (Joseph form)  miss, only if inside         new tentative track
                 this sensor's FOV            (LiDAR starts tracks)
                      │
                      ▼
       M-of-N confirmation, deletion after K misses or leaving coverage
```

Key design decisions:

* **Asynchronous fusion.** Each scan is processed at its own timestamp, so sensors with different
  rates never need to be synchronised.
* **Nonlinear radar and camera models.** Radar `h(x) = [r, atan2(y, x), (x vx + y vy) / r]` and the
  bearing-only camera use analytic Jacobians (unit tested against finite differences). Angle
  residuals are wrapped to `[-pi, pi]`.
* **Field-of-view aware track management.** A forward radar does not "miss" an object behind the
  car. Without this rule, tracks behind the car were deleted on radar scans and adding radar made
  tracking worse instead of better.
* **Tracks start from LiDAR only by default.** Radar clutter is dense at 20 Hz; letting radar start
  tracks more than doubled the false tracks (4651 vs 1942 over the 20 scenes). Set `spawn_from_radar = true` to change this.
* **The camera cannot start or delete tracks**, since a bearing alone has no range, but its updates
  refine the lateral position and vote on the class.

## Build and run

Requires a C++17 compiler, CMake 3.16+, Eigen 3.3+ and GoogleTest.

```bash
sudo apt install libeigen3-dev libgtest-dev cmake g++
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure     # 15 unit tests
./build/run_scenario 20 build/tracks.csv        # Monte Carlo comparison
python3 scripts/plot_tracks.py build/tracks.csv docs/tracks.png
```

## ROS 2 node

`ros2/fusion_ros2` is an `ament_cmake` package for ROS 2 Humble that builds the core library and a
node with these interfaces:

| Topic | Type | Notes |
|---|---|---|
| `lidar/detections` (in) | `vision_msgs/Detection3DArray` | box centres in `base_link` |
| `radar/points` (in) | `sensor_msgs/PointCloud2` | float32 fields `range`, `azimuth`, `range_rate` |
| `camera/detections` (in) | `vision_msgs/Detection2DArray` | pixel boxes and `class_id` from any 2D detector |
| `fusion/tracks` (out) | `vision_msgs/Detection3DArray` | confirmed tracks with class |
| `fusion/markers` (out) | `visualization_msgs/MarkerArray` | velocity arrows for RViz |

```bash
mkdir -p ~/ws/src && cd ~/ws/src && git clone https://github.com/aniruddha-navale/av-sensor-fusion-tracking
cd ~/ws && rosdep install --from-paths src -y --ignore-src
colcon build --base-paths src/av-sensor-fusion-tracking/ros2
source install/setup.bash
ros2 run fusion_ros2 fusion_node --ros-args --params-file \
  src/av-sensor-fusion-tracking/ros2/fusion_ros2/config/tracker.yaml
```

The ROS 2 package is not part of the CI build (CI runs the core library and tests only).

## Project layout

```
include/fusion/   public headers (types, sensor models, EKF, association, tracker, metrics)
src/              implementation
apps/             Monte Carlo comparison of sensor configurations
tests/            GoogleTest unit tests
ros2/fusion_ros2  ROS 2 Humble node
scripts/          plotting
```

## Limitations and next steps

* Constant-velocity motion model: an IMM with a constant-turn model would track turning cars better.
* The scene is synthetic and in a static ego frame; on a moving vehicle, detections must first be
  ego-motion compensated (odometry) before fusion.
* Single-hypothesis association; JPDA or a PMBM filter would handle dense clutter better.
* Objects are points; extending the state with heading, size and yaw rate would give 3D boxes.

## License

MIT
