// motor_command.cpp
//
// ROS 2 node: subscribes to a SAFE joint command (q_des, dq_des, tau_ff) and
// publishes Unitree SDK LowCmd at a fixed rate. Also subscribes to Unitree LowState
// and republishes /joint_states for the rest of the ROS graph.
//
// Assumptions:
// - You are using Unitree SDK2 + CycloneDDS message types for GO2 (unitree_go::msg::dds_::*)
// - You have already verified ChannelFactory NIC selection works on your machine
//
// Build notes:
// - Put this in an ament_cmake package
// - Link against Unitree SDK2 libs and include directories
// - This file focuses on a robust structure; adjust includes/namespaces to your SDK install.

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"

// Unitree SDK2
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/common/thread/thread.hpp>
#include <unitree/common/time/time_tool.hpp>

// Unitree GO2 IDL types (adjust include paths if needed)
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>

using namespace std::chrono_literals;

using unitree::common::TimeTool;
using unitree::robot::ChannelPublisherPtr;
using unitree::robot::ChannelSubscriberPtr;

namespace
{
static inline bool is_finite(double x) { return std::isfinite(x); }

static inline double clamp(double x, double lo, double hi)
{
  return std::max(lo, std::min(hi, x));
}

// Unitree motor count for GO2 is typically 12 (3 per leg).
constexpr int kNumMotors = 12;

// Topics on Unitree DDS
constexpr const char* TOPIC_LOWCMD  = "rt/lowcmd";
constexpr const char* TOPIC_LOWSTATE = "rt/lowstate";
}  // namespace

class MotorCommandNode : public rclcpp::Node
{
public:
  MotorCommandNode()
  : Node("motor_command")
  {
    // -------------------------
    // ROS parameters
    // -------------------------
    nic_ = declare_parameter<std::string>("nic", "enp131s0");

    safe_cmd_topic_ = declare_parameter<std::string>("safe_cmd_topic", "/safety/joint_command_safe");
    joint_state_topic_ = declare_parameter<std::string>("joint_state_topic", "/joint_states");

    send_rate_hz_ = declare_parameter<double>("send_rate_hz", 200.0);
    cmd_timeout_s_ = declare_parameter<double>("cmd_timeout_s", 0.05); // if stale, fall back

    // Control gains used in LowCmd (because JointState does not carry kp/kd)
    // Provide either scalar or per-motor arrays.
    kp_scalar_ = declare_parameter<double>("kp", 20.0);
    kd_scalar_ = declare_parameter<double>("kd", 0.6);

    kp_per_motor_ = declare_parameter<std::vector<double>>("kp_per_motor", {});
    kd_per_motor_ = declare_parameter<std::vector<double>>("kd_per_motor", {});

    // Default command clamps (last line of defense in HW node)
    q_min_  = declare_parameter<double>("hw_clamp.q_min", -3.0);
    q_max_  = declare_parameter<double>("hw_clamp.q_max",  3.0);
    dq_max_ = declare_parameter<double>("hw_clamp.dq_max", 40.0);
    tau_max_= declare_parameter<double>("hw_clamp.tau_max", 60.0);

    // Motor name order: MUST match incoming JointState.name and map 1-to-1 to motor indices.
    // If you already have a canonical GO2 ordering, put it here or load via YAML.
    motor_names_ = declare_parameter<std::vector<std::string>>(
      "motor_names",
      {
        "FL_hip", "FL_thigh", "FL_calf",
        "FR_hip", "FR_thigh", "FR_calf",
        "RL_hip", "RL_thigh", "RL_calf",
        "RR_hip", "RR_thigh", "RR_calf"
      });

    if (motor_names_.size() != kNumMotors) {
      RCLCPP_FATAL(get_logger(), "motor_names must have %d entries; got %zu",
                   kNumMotors, motor_names_.size());
      throw std::runtime_error("motor_names size mismatch");
    }

    // Build name->motor_index map
    for (int i = 0; i < kNumMotors; ++i) {
      name_to_motor_index_[motor_names_[i]] = i;
    }

    // -------------------------
    // ROS interfaces
    // -------------------------
    safe_cmd_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      safe_cmd_topic_, rclcpp::QoS(10),
      std::bind(&MotorCommandNode::on_safe_cmd, this, std::placeholders::_1));

    joint_state_pub_ = create_publisher<sensor_msgs::msg::JointState>(joint_state_topic_, rclcpp::QoS(50));

    // -------------------------
    // Unitree ChannelFactory init
    // -------------------------
    // IMPORTANT: this is typically required once per process.
    // The exact init call can differ by SDK version. Adjust if yours differs.
    unitree::robot::ChannelFactory::Instance()->Init(0, nic_.c_str());

    lowcmd_pub_.reset(new unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_>(TOPIC_LOWCMD));
    lowcmd_pub_->InitChannel();

    lowstate_sub_.reset(new unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_>(TOPIC_LOWSTATE));
    lowstate_sub_->InitChannel(std::bind(&MotorCommandNode::on_lowstate, this, std::placeholders::_1), 1);

    // -------------------------
    // Command loop timer
    // -------------------------
    const auto period = std::chrono::duration<double>(1.0 / std::max(1e-3, send_rate_hz_));
    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&MotorCommandNode::tick, this));

    // Initialize LowCmd to a safe default.
    init_lowcmd_defaults();

    RCLCPP_INFO(get_logger(),
                "motor_command started. NIC=%s, safe_cmd=%s, rate=%.1f Hz",
                nic_.c_str(), safe_cmd_topic_.c_str(), send_rate_hz_);
  }

private:
  // -------------------------
  // Callbacks
  // -------------------------
  void on_safe_cmd(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    last_safe_cmd_time_ = now();
    last_safe_cmd_ = *msg;

    // Cache index map for this message instance (fast lookup)
    safe_cmd_index_.clear();
    for (size_t i = 0; i < msg->name.size(); ++i) {
      safe_cmd_index_[msg->name[i]] = i;
    }
  }

  // Unitree subscriber callback signature varies by SDK version.
  // In many SDK2 examples, the handler takes "const void*".
  void on_lowstate(const void* message)
  {
    const auto* st = static_cast<const unitree_go::msg::dds_::LowState_*>(message);
    last_lowstate_ = *st;
    last_lowstate_time_ = now();

    publish_joint_states_from_lowstate(*st);
  }

  // -------------------------
  // Periodic control loop
  // -------------------------
  void tick()
  {
    const rclcpp::Time t = now();

    // Decide whether command is fresh
    bool cmd_fresh = last_safe_cmd_time_.has_value() &&
                     (t - *last_safe_cmd_time_).seconds() <= cmd_timeout_s_;

    // If not fresh, hold / zero torques
    if (!cmd_fresh) {
      // Conservative fallback: hold last commanded positions if available, else hold measured.
      apply_fallback_hold();
    } else {
      if (!apply_safe_command(last_safe_cmd_)) {
        // If command malformed, fallback
        apply_fallback_hold();
      }
    }

    // Stamp + publish to Unitree
    lowcmd_.head().stamp() = static_cast<uint64_t>(TimeTool::GetCurrentTime());
    lowcmd_pub_->Write(lowcmd_);
  }

  // -------------------------
  // LowCmd management
  // -------------------------
  void init_lowcmd_defaults()
  {
    // Some Unitree examples require setting header fields:
    lowcmd_.head().level_flag() = 0xFF;  // often used in examples; adjust if your SDK differs

    // Initialize all motors
    for (int i = 0; i < kNumMotors; ++i) {
      auto& m = lowcmd_.motor_cmd()[i];
      m.mode() = 0x0A;   // typical "motor mode" in examples; adjust per SDK doc
      m.q() = 0.0f;
      m.dq() = 0.0f;
      m.tau() = 0.0f;
      m.kp() = static_cast<float>(kp_for_motor(i));
      m.kd() = static_cast<float>(kd_for_motor(i));
    }
  }

  double kp_for_motor(int i) const
  {
    if (kp_per_motor_.size() == static_cast<size_t>(kNumMotors)) return kp_per_motor_[i];
    return kp_scalar_;
  }

  double kd_for_motor(int i) const
  {
    if (kd_per_motor_.size() == static_cast<size_t>(kNumMotors)) return kd_per_motor_[i];
    return kd_scalar_;
  }

  bool apply_safe_command(const sensor_msgs::msg::JointState& cmd)
  {
    // We require at least positions. velocity/effort are optional but recommended.
    if (cmd.name.empty() || cmd.position.empty()) return false;

    // For each motor index, pull the matching joint by name
    for (int mi = 0; mi < kNumMotors; ++mi) {
      const std::string& jn = motor_names_[mi];

      auto it = safe_cmd_index_.find(jn);
      if (it == safe_cmd_index_.end()) {
        // Missing joint in message: treat as invalid (you can also hold last for that joint).
        return false;
      }
      const size_t idx = it->second;

      if (idx >= cmd.position.size()) return false;

      const double q  = cmd.position[idx];
      const double dq = (idx < cmd.velocity.size()) ? cmd.velocity[idx] : 0.0;
      const double tau= (idx < cmd.effort.size())   ? cmd.effort[idx]   : 0.0;

      if (!is_finite(q) || !is_finite(dq) || !is_finite(tau)) return false;

      // Last-line-of-defense clamp
      const double q_c   = clamp(q, q_min_, q_max_);
      const double dq_c  = clamp(dq, -dq_max_, dq_max_);
      const double tau_c = clamp(tau, -tau_max_, tau_max_);

      auto& m = lowcmd_.motor_cmd()[mi];
      m.q()   = static_cast<float>(q_c);
      m.dq()  = static_cast<float>(dq_c);
      m.tau() = static_cast<float>(tau_c);

      // Gains: fixed from params
      m.kp() = static_cast<float>(kp_for_motor(mi));
      m.kd() = static_cast<float>(kd_for_motor(mi));
    }

    // Cache last commanded q for fallback if needed
    last_commanded_q_.resize(kNumMotors, 0.0);
    for (int mi = 0; mi < kNumMotors; ++mi) {
      last_commanded_q_[mi] = lowcmd_.motor_cmd()[mi].q();
    }

    return true;
  }

  void apply_fallback_hold()
  {
    // Priority:
    // 1) Hold last commanded q (smoothest)
    // 2) If none, hold measured q (requires lowstate)
    // 3) Otherwise, hold zeros with damping-ish gains (least preferred)

    bool have_last_cmd = (last_commanded_q_.size() == static_cast<size_t>(kNumMotors));
    bool have_lowstate = last_lowstate_time_.has_value();

    for (int mi = 0; mi < kNumMotors; ++mi) {
      float q_hold = 0.0f;

      if (have_last_cmd) {
        q_hold = last_commanded_q_[mi];
      } else if (have_lowstate) {
        // LowState layout: motor_state()[i].q(), etc. Adjust if your IDL differs.
        q_hold = static_cast<float>(last_lowstate_.motor_state()[mi].q());
      } else {
        q_hold = 0.0f;
      }

      auto& m = lowcmd_.motor_cmd()[mi];
      m.q()   = q_hold;
      m.dq()  = 0.0f;
      m.tau() = 0.0f;

      // You may want "safer" gains here than normal tracking.
      // Option: expose separate kp_hold/kd_hold params.
      m.kp() = static_cast<float>(kp_for_motor(mi));
      m.kd() = static_cast<float>(kd_for_motor(mi));
    }
  }

  // -------------------------
  // LowState -> ROS JointState publisher
  // -------------------------
  void publish_joint_states_from_lowstate(const unitree_go::msg::dds_::LowState_& st)
  {
    sensor_msgs::msg::JointState js;
    js.header.stamp = now();
    js.name = motor_names_;
    js.position.resize(kNumMotors);
    js.velocity.resize(kNumMotors);
    js.effort.resize(kNumMotors);

    for (int i = 0; i < kNumMotors; ++i) {
      // Adjust fields if your IDL uses different names.
      js.position[i] = st.motor_state()[i].q();
      js.velocity[i] = st.motor_state()[i].dq();
      js.effort[i]   = st.motor_state()[i].tau_est(); // often estimated torque; confirm your IDL
    }

    joint_state_pub_->publish(js);
  }

private:
  // Params
  std::string nic_;
  std::string safe_cmd_topic_;
  std::string joint_state_topic_;
  double send_rate_hz_{200.0};
  double cmd_timeout_s_{0.05};

  double kp_scalar_{20.0};
  double kd_scalar_{0.6};
  std::vector<double> kp_per_motor_;
  std::vector<double> kd_per_motor_;

  double q_min_{-3.0}, q_max_{3.0}, dq_max_{40.0}, tau_max_{60.0};

  std::vector<std::string> motor_names_;
  std::unordered_map<std::string, int> name_to_motor_index_;

  // ROS interfaces
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr safe_cmd_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  // Latest safe command
  sensor_msgs::msg::JointState last_safe_cmd_;
  std::optional<rclcpp::Time> last_safe_cmd_time_;
  std::unordered_map<std::string, size_t> safe_cmd_index_;

  // Unitree interfaces
  std::shared_ptr<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::LowCmd_>> lowcmd_pub_;
  std::shared_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::LowState_>> lowstate_sub_;

  unitree_go::msg::dds_::LowCmd_ lowcmd_;
  unitree_go::msg::dds_::LowState_ last_lowstate_;
  std::optional<rclcpp::Time> last_lowstate_time_;

  // Fallback memory
  std::vector<float> last_commanded_q_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MotorCommandNode>());
  rclcpp::shutdown();
  return 0;
}
