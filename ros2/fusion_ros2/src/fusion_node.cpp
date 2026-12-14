// ROS 2 wrapper around the fusion library.
//   in : lidar/detections  (vision_msgs/Detection3DArray, box centre in the vehicle frame)
//        radar/points      (sensor_msgs/PointCloud2 with float32 fields range, azimuth, range_rate)
//        camera/detections (vision_msgs/Detection2DArray, pixel boxes from any 2D detector)
//   out: fusion/tracks     (vision_msgs/Detection3DArray, confirmed tracks)
//        fusion/markers    (visualization_msgs/MarkerArray for RViz)
#include <cmath>
#include <memory>
#include <string>

#include "fusion/tracker.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"
#include "vision_msgs/msg/detection3_d_array.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

using vision_msgs::msg::Detection2DArray;
using vision_msgs::msg::Detection3DArray;

class FusionNode : public rclcpp::Node {
 public:
  FusionNode() : Node("sensor_fusion_tracker") {
    frame_id_ = declare_parameter<std::string>("frame_id", "base_link");
    fx_ = declare_parameter<double>("camera.fx", 1266.4);
    cx_ = declare_parameter<double>("camera.cx", 816.3);

    fusion::TrackerConfig cfg;
    cfg.accel_noise_std = declare_parameter<double>("accel_noise_std", 2.0);
    cfg.confirm_hits = declare_parameter<int>("confirm_hits", 3);
    cfg.confirm_window = declare_parameter<int>("confirm_window", 5);
    cfg.max_misses_confirmed = declare_parameter<int>("max_misses_confirmed", 6);
    tracker_ = std::make_unique<fusion::MultiSensorTracker>(cfg);

    lidar_sub_ = create_subscription<Detection3DArray>(
        "lidar/detections", 10, [this](Detection3DArray::ConstSharedPtr m) { on_lidar(*m); });
    radar_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
        "radar/points", 10, [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { on_radar(*m); });
    camera_sub_ = create_subscription<Detection2DArray>(
        "camera/detections", 10, [this](Detection2DArray::ConstSharedPtr m) { on_camera(*m); });

    tracks_pub_ = create_publisher<Detection3DArray>("fusion/tracks", 10);
    markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("fusion/markers", 10);
  }

 private:
  static fusion::ObjectClass parse_class(const std::string& id) {
    if (id == "car" || id == "truck" || id == "bus") return fusion::ObjectClass::Car;
    if (id == "pedestrian" || id == "person") return fusion::ObjectClass::Pedestrian;
    if (id == "cyclist" || id == "bicycle") return fusion::ObjectClass::Cyclist;
    return fusion::ObjectClass::Unknown;
  }

  void on_lidar(const Detection3DArray& msg) {
    fusion::Scan scan{rclcpp::Time(msg.header.stamp).seconds(), fusion::SensorType::Lidar, {}};
    for (const auto& d : msg.detections) {
      fusion::Detection det;
      det.t = scan.t;
      det.sensor = scan.sensor;
      det.z = Eigen::Vector2d(d.bbox.center.position.x, d.bbox.center.position.y);
      scan.detections.push_back(det);
    }
    tracker_->process(scan);
    publish(msg.header.stamp);
  }

  void on_radar(const sensor_msgs::msg::PointCloud2& msg) {
    fusion::Scan scan{rclcpp::Time(msg.header.stamp).seconds(), fusion::SensorType::Radar, {}};
    sensor_msgs::PointCloud2ConstIterator<float> r(msg, "range"), az(msg, "azimuth"),
        rr(msg, "range_rate");
    for (; r != r.end(); ++r, ++az, ++rr) {
      fusion::Detection det;
      det.t = scan.t;
      det.sensor = scan.sensor;
      det.z = Eigen::Vector3d(*r, *az, *rr);
      scan.detections.push_back(det);
    }
    tracker_->process(scan);
  }

  void on_camera(const Detection2DArray& msg) {
    fusion::Scan scan{rclcpp::Time(msg.header.stamp).seconds(), fusion::SensorType::Camera, {}};
    for (const auto& d : msg.detections) {
      fusion::Detection det;
      det.t = scan.t;
      det.sensor = scan.sensor;
      // Pinhole model: pixels to the right of the principal point are to the vehicle's right (-y).
      Eigen::VectorXd z(1);
      z << std::atan2(-(d.bbox.center.position.x - cx_), fx_);
      det.z = z;
      if (!d.results.empty()) {
        det.label = parse_class(d.results.front().hypothesis.class_id);
        det.score = d.results.front().hypothesis.score;
      }
      scan.detections.push_back(det);
    }
    tracker_->process(scan);
  }

  void publish(const builtin_interfaces::msg::Time& stamp) {
    Detection3DArray out;
    out.header.stamp = stamp;
    out.header.frame_id = frame_id_;
    visualization_msgs::msg::MarkerArray markers;
    visualization_msgs::msg::Marker clear;
    clear.action = visualization_msgs::msg::Marker::DELETEALL;
    markers.markers.push_back(clear);

    for (const auto& trk : tracker_->confirmed()) {
      const auto& x = trk.ekf.x();
      vision_msgs::msg::Detection3D d;
      d.header = out.header;
      d.id = std::to_string(trk.id);
      d.bbox.center.position.x = x(0);
      d.bbox.center.position.y = x(1);
      d.bbox.center.orientation.w = 1.0;
      vision_msgs::msg::ObjectHypothesisWithPose hyp;
      hyp.hypothesis.class_id = fusion::to_string(trk.cls());
      hyp.hypothesis.score = 1.0;
      d.results.push_back(hyp);
      out.detections.push_back(d);

      visualization_msgs::msg::Marker arrow;
      arrow.header = out.header;
      arrow.ns = "tracks";
      arrow.id = trk.id;
      arrow.type = visualization_msgs::msg::Marker::ARROW;
      arrow.pose.position.x = x(0);
      arrow.pose.position.y = x(1);
      const double yaw = std::atan2(x(3), x(2));
      arrow.pose.orientation.z = std::sin(yaw / 2.0);
      arrow.pose.orientation.w = std::cos(yaw / 2.0);
      arrow.scale.x = std::max(0.5, std::hypot(x(2), x(3)) * 0.5);
      arrow.scale.y = arrow.scale.z = 0.3;
      arrow.color.g = 1.0f;
      arrow.color.a = 1.0f;
      markers.markers.push_back(arrow);
    }
    tracks_pub_->publish(out);
    markers_pub_->publish(markers);
  }

  std::unique_ptr<fusion::MultiSensorTracker> tracker_;
  std::string frame_id_;
  double fx_, cx_;
  rclcpp::Subscription<Detection3DArray>::SharedPtr lidar_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr radar_sub_;
  rclcpp::Subscription<Detection2DArray>::SharedPtr camera_sub_;
  rclcpp::Publisher<Detection3DArray>::SharedPtr tracks_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FusionNode>());
  rclcpp::shutdown();
  return 0;
}
