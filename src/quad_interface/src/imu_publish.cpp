// unitree_go2_imu_publisher.cpp
//
// Reads Unitree GO2 LowState over Unitree SDK2 DDS and publishes sensor_msgs/Imu.
//
// Key detail (from IMUState_.idl):
//   quaternion[4] = (w, x, y, z)
// ROS Imu expects:
//   orientation fields = (x, y, z, w)
// So we MUST reorder.
//
// Build: ament_cmake + link Unitree SDK2 libs; include paths for unitree headers + generated IDL.

#include <cmath>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/imu.hpp"

// Unitree SDK
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

// GO2 IDL
#include <unitree/idl/go2/LowState_.hpp>

using unitree::robot::ChannelSubscriberPtr;

class UnitreeGo2ImuPublisher : public rclcpp::Node
{
public:
  explicit UnitreeGo2ImuPublisher(const std::string& nic)
  : Node("unitree_go2_imu_publisher")
  {
    // ROS parameters
    imu_topic_ = this->declare_parameter<std::string>("imu_topic", "/imu/data");
    frame_id_  = this->declare_parameter<std::string>("frame_id", "base_link");

    // Simple diagonal covariances (tune later)
    ori_cov_  = this->declare_parameter<double>("orientation_cov", 1e-3);
    gyro_cov_ = this->declare_parameter<double>("angular_velocity_cov", 1e-4);
    acc_cov_  = this->declare_parameter<double>("linear_acceleration_cov", 1e-2);

    imu_pub_ = this->create_publisher<sensor_msgs::msg::Imu>(imu_topic_, rclcpp::QoS(50));

    // IMPORTANT: Init exactly once per process.
    unitree::robot::ChannelFactory::Instance()->Init(0, nic.c_str());

    // Subscribe to GO2 lowstate
    lowstate_sub_.reset(
      new unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_>("rt/lowstate"));

    lowstate_sub_->InitChannel(
      std::bind(&UnitreeGo2ImuPublisher::lowstate_cb, this, std::placeholders::_1),
      1);

    RCLCPP_INFO(this->get_logger(),
                "Unitree GO2 IMU publisher started. NIC=%s topic=%s frame_id=%s",
                nic.c_str(), imu_topic_.c_str(), frame_id_.c_str());
  }

private:
  void lowstate_cb(const void* message)
  {
    const auto* st = static_cast<const unitree_go::msg::dds_::LowState_*>(message);

    sensor_msgs::msg::Imu imu;
    imu.header.stamp = this->get_clock()->now();
    imu.header.frame_id = frame_id_;

    // -----------------------------
    // Orientation (Unitree: w,x,y,z) -> ROS: x,y,z,w
    // -----------------------------
    const auto& q = st->imu_state().quaternion();
    double w = static_cast<double>(q[0]);
    double x = static_cast<double>(q[1]);
    double y = static_cast<double>(q[2]);
    double z = static_cast<double>(q[3]);

    // Normalize for safety (optional but recommended)
    const double n = std::sqrt(w*w + x*x + y*y + z*z);
    if (n > 1e-12) {
      w /= n; x /= n; y /= n; z /= n;
    }

    imu.orientation.x = x;
    imu.orientation.y = y;
    imu.orientation.z = z;
    imu.orientation.w = w;

    // -----------------------------
    // Gyroscope (rad/s): x,y,z
    // -----------------------------
    imu.angular_velocity.x = st->imu_state().gyroscope()[0];
    imu.angular_velocity.y = st->imu_state().gyroscope()[1];
    imu.angular_velocity.z = st->imu_state().gyroscope()[2];

    // -----------------------------
    // Accelerometer (m/s^2): x,y,z
    // -----------------------------
    imu.linear_acceleration.x = st->imu_state().accelerometer()[0];
    imu.linear_acceleration.y = st->imu_state().accelerometer()[1];
    imu.linear_acceleration.z = st->imu_state().accelerometer()[2];

    // -----------------------------
    // Covariances (diagonal)
    // -----------------------------
    imu.orientation_covariance[0] = ori_cov_;
    imu.orientation_covariance[4] = ori_cov_;
    imu.orientation_covariance[8] = ori_cov_;

    imu.angular_velocity_covariance[0] = gyro_cov_;
    imu.angular_velocity_covariance[4] = gyro_cov_;
    imu.angular_velocity_covariance[8] = gyro_cov_;

    imu.linear_acceleration_covariance[0] = acc_cov_;
    imu.linear_acceleration_covariance[4] = acc_cov_;
    imu.linear_acceleration_covariance[8] = acc_cov_;

    imu_pub_->publish(imu);
  }

private:
    std::string imu_topic_;
    std::string frame_id_;

    double ori_cov_{1e-3};
    double gyro_cov_{1e-4};
    double acc_cov_{1e-2};

    rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
    ChannelSubscriberPtr<unitree_go::msg::dds_::LowState_> lowstate_sub_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  // NIC: the Ethernet interface connected to the robot (e.g., enp131s0)
  std::string nic = "enp131s0";
  if (argc > 1) {
    nic = argv[1];
  } else {
    // Not fatal, but make it explicit in logs.
    RCLCPP_WARN(rclcpp::get_logger("unitree_go2_imu_publisher"),
                "No NIC provided as argv[1]. Defaulting to %s", nic.c_str());
  }

  auto node = std::make_shared<UnitreeGo2ImuPublisher>(nic);
  rclcpp::spin(node);

  rclcpp::shutdown();
  return 0;
}
