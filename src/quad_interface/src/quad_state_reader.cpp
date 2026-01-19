#include <rclcpp/rclcpp.hpp>

#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/int32_multi_array.hpp>   // <-- NEW

#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>

#include <chrono>
#include <mutex>
#include <string>
#include <vector>
#include <algorithm>

using namespace unitree::robot;

static constexpr const char* TOPIC_LOWSTATE = "rt/lowstate";
static constexpr int NUM_MOTORS = 12;
static constexpr int NUM_FEET   = 4;

class Go2LowStateBridge : public rclcpp::Node {
public:
  Go2LowStateBridge()
  : Node("go2_lowstate_bridge")
  {
    // Parameters
    nic_ = this->declare_parameter<std::string>("nic", "eno1");
    publish_rate_hz_ = this->declare_parameter<double>("publish_rate_hz", 200.0);

    // ROS publishers
    joint_state_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
      "go2/lowstate/joint_states", rclcpp::QoS(10)
    );

    // NEW: foot force publisher (integers)
    foot_force_pub_ = this->create_publisher<std_msgs::msg::Int32MultiArray>(
      "go2/lowstate/foot_force", rclcpp::QoS(10)
    );

    // Joint names (edit to your preferred naming / mapping)
    joint_names_.resize(NUM_MOTORS);
    for (int i = 0; i < NUM_MOTORS; ++i) {
      joint_names_[i] = "motor_" + std::to_string(i);
    }

    // Init Unitree channel on NIC
    RCLCPP_INFO(this->get_logger(), "Initializing Unitree ChannelFactory on NIC: %s", nic_.c_str());
    ChannelFactory::Instance()->Init(0, nic_.c_str());

    // Subscribe to Unitree lowstate
    lowstate_sub_.reset(new ChannelSubscriber<unitree_go::msg::dds_::LowState_>(TOPIC_LOWSTATE));
    lowstate_sub_->InitChannel(
      std::bind(&Go2LowStateBridge::OnLowState, this, std::placeholders::_1),
      1
    );

    // Watchdog: warn if we are not receiving Unitree lowstate
    last_rx_time_ = this->now();
    watchdog_timer_ = this->create_wall_timer(
      std::chrono::seconds(1),
      [this]() {
        const double age = (this->now() - last_rx_time_).seconds();
        if (!have_state_ || age > 1.0) {
          RCLCPP_WARN(
            this->get_logger(),
            "No Unitree lowstate received yet (age=%.3fs). Check NIC, IP/subnet, and DDS connectivity.",
            age
          );
        }
      }
    );

    // Publish timer
    const auto period = std::chrono::duration<double>(1.0 / std::max(1e-6, publish_rate_hz_));
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&Go2LowStateBridge::Publish, this)
    );

    RCLCPP_INFO(
      this->get_logger(),
      "Started. Subscribing Unitree DDS '%s' and publishing ROS topics: "
      "go2/lowstate/joint_states, go2/lowstate/foot_force",
      TOPIC_LOWSTATE
    );
  }

private:
  void OnLowState(const void* message)
  {
    // NOTE: invoked by Unitree Channel threads (not ROS executor threads).
    const auto* msg = static_cast<const unitree_go::msg::dds_::LowState_*>(message);

    {
      std::scoped_lock<std::mutex> lock(mtx_);
      last_low_state_ = *msg;
      have_state_ = true;
    }

    // Mark receive time (use ROS clock; good enough for a watchdog)
    last_rx_time_ = this->now();
  }

  void Publish()
  {
    unitree_go::msg::dds_::LowState_ local;
    {
      std::scoped_lock<std::mutex> lock(mtx_);
      if (!have_state_) {
        return;  // do not publish until we have received at least one lowstate
      }
      local = last_low_state_;
    }

    // Convert to JointState
    sensor_msgs::msg::JointState js;
    js.header.stamp = this->now();
    js.name = joint_names_;
    js.position.resize(NUM_MOTORS);
    js.velocity.resize(NUM_MOTORS);
    js.effort.resize(NUM_MOTORS);

    for (int i = 0; i < NUM_MOTORS; ++i) {
      js.position[i] = static_cast<double>(local.motor_state()[i].q());
      js.velocity[i] = static_cast<double>(local.motor_state()[i].dq());
      js.effort[i]   = static_cast<double>(local.motor_state()[i].tau_est());
    }
    joint_state_pub_->publish(js);

    // NEW: Publish foot force as an integer array
    // foot_force[4] order: (0-FR, 1-FL, 2-RR, 3-RL)
    std_msgs::msg::Int32MultiArray ff;
    ff.data.resize(NUM_FEET);

    // Some Unitree IDLs store foot_force as uint16/int16/float, depending on version.
    // We publish integers, so we cast to int32.
    for (int i = 0; i < NUM_FEET; ++i) {
      ff.data[i] = static_cast<int32_t>(local.foot_force()[i]);
    }

    foot_force_pub_->publish(ff);
  }

private:
  // Params
  std::string nic_;
  double publish_rate_hz_{200.0};

  // Unitree subscriber
  ChannelSubscriberPtr<unitree_go::msg::dds_::LowState_> lowstate_sub_;

  // Latest state (thread-safe)
  std::mutex mtx_;
  unitree_go::msg::dds_::LowState_ last_low_state_{};
  bool have_state_{false};

  // Watchdog (detects missing DDS traffic)
  rclcpp::Time last_rx_time_{0, 0, RCL_ROS_TIME};
  rclcpp::TimerBase::SharedPtr watchdog_timer_;

  // ROS publishers/timer
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_;
  rclcpp::Publisher<std_msgs::msg::Int32MultiArray>::SharedPtr foot_force_pub_;  // <-- NEW
  rclcpp::TimerBase::SharedPtr timer_;

  // Names
  std::vector<std::string> joint_names_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Go2LowStateBridge>());
  rclcpp::shutdown();
  return 0;
}
