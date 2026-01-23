// cmd_joint_command_array_to_unitree.cpp
//
// ROS2 node: quad_msgs/JointCommandArray -> Unitree GO2 LowCmd (rt/lowcmd)
//
// Semantics:
//  - commands[i] maps to Unitree motor i, for i=0..11
//  - each command carries position, velocity, torque, kp, kd
//  - stale/malformed/non-finite => stop sentinels (do NOT hold last q)
//  - hard-stop latch on Vicon z threshold
//  - every publish computes CRC32 like Unitree example
//
// Build deps:
//   rclcpp, nav_msgs, quad_msgs, unitree_sdk2 includes/libs, unitree go2 idl
//

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <algorithm>
#include <atomic>

#include "rclcpp/rclcpp.hpp"
#include "nav_msgs/msg/odometry.hpp"

// NEW: your custom msg
#include "quad_msgs/msg/joint_command_array.hpp"
#include "quad_msgs/msg/joint_command.hpp"

// Unitree SDK2
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/common/time/time_tool.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

// Unitree GO2 IDL types
#include <unitree/idl/go2/LowCmd_.hpp>

using unitree::robot::ChannelFactory;
using unitree::robot::ChannelPublisher;
using unitree::robot::b2::MotionSwitcherClient;

namespace {

static inline bool is_finite(double x) { return std::isfinite(x); }
static inline double clamp(double x, double lo, double hi) {
  return std::max(lo, std::min(hi, x));
}

// Topic names per Unitree examples
constexpr const char* TOPIC_LOWCMD = "rt/lowcmd";

// Unitree example stop sentinels
constexpr float PosStopF = 2.146e9f;
constexpr float VelStopF = 16000.0f;

// GO2 lowcmd has 20 motors in the message; robot uses 12 joints
constexpr int kNumMotorsCmd = 12;
constexpr int kNumMotorsAll = 20;
constexpr const char* TOPIC_VICON_ODOM = "/vicon/odom";
constexpr double kKillZThreshold = 0.4;

uint32_t crc32_core(uint32_t* ptr, uint32_t len)
{
  unsigned int xbit = 0;
  unsigned int data = 0;
  unsigned int CRC32 = 0xFFFFFFFF;
  const unsigned int dwPolynomial = 0x04c11db7;

  for (unsigned int i = 0; i < len; i++) {
    xbit = 1u << 31;
    data = ptr[i];
    for (unsigned int bits = 0; bits < 32; bits++) {
      if (CRC32 & 0x80000000) {
        CRC32 <<= 1;
        CRC32 ^= dwPolynomial;
      } else {
        CRC32 <<= 1;
      }
      if (data & xbit) CRC32 ^= dwPolynomial;
      xbit >>= 1;
    }
  }
  return CRC32;
}

}  // namespace

class CmdJointsToUnitree : public rclcpp::Node
{
public:
  CmdJointsToUnitree() : Node("cmd_joint_command_array_to_unitree")
  {
    nic_           = declare_parameter<std::string>("nic", "eno1");
    cmd_topic_     = declare_parameter<std::string>("cmd_topic", "/cmd_joints_safe");
    send_rate_hz_  = declare_parameter<double>("send_rate_hz", 200.0);
    cmd_timeout_s_ = declare_parameter<double>("cmd_timeout_s", 0.05);

    // Optional overrides for gains: if use_msg_gains=false, use these fixed gains.
    use_msg_gains_ = declare_parameter<bool>("use_msg_gains", true);
    kp_fixed_      = declare_parameter<double>("kp", 60.0);
    kd_fixed_      = declare_parameter<double>("kd", 5.0);

    // Optional clamps
    q_min_   = declare_parameter<double>("hw_clamp.q_min",  -3.0);
    q_max_   = declare_parameter<double>("hw_clamp.q_max",   3.0);
    dq_max_  = declare_parameter<double>("hw_clamp.dq_max", 40.0);
    tau_max_ = declare_parameter<double>("hw_clamp.tau_max", 60.0);

    // Whether to attempt to release motion mode on startup (like Unitree example)
    release_motion_mode_ = declare_parameter<bool>("release_motion_mode", true);

    // Vicon odom + kill latch
    odom_topic_ = declare_parameter<std::string>("odom_topic", TOPIC_VICON_ODOM);
    kill_z_threshold_ = declare_parameter<double>("kill_z_threshold", kKillZThreshold);

    // Init Unitree channel
    ChannelFactory::Instance()->Init(0, nic_.c_str());

    // Publisher
    lowcmd_pub_ = std::make_shared<ChannelPublisher<unitree_go::msg::dds_::LowCmd_>>(TOPIC_LOWCMD);
    lowcmd_pub_->InitChannel();
    init_lowcmd_defaults();

    if (release_motion_mode_) {
      release_motion_services();
    }

    // Subscribe to JointCommandArray commands
    cmd_sub_ = create_subscription<quad_msgs::msg::JointCommandArray>(
        cmd_topic_, rclcpp::QoS(10),
        std::bind(&CmdJointsToUnitree::on_cmd, this, std::placeholders::_1));

    // Vicon odom subscriber
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, rclcpp::QoS(10),
        std::bind(&CmdJointsToUnitree::on_odom, this, std::placeholders::_1));

    // Fixed-rate publish loop
    const auto period = std::chrono::duration<double>(1.0 / std::max(1e-3, send_rate_hz_));
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&CmdJointsToUnitree::tick, this));

    RCLCPP_INFO(get_logger(),
                "Started. Sub=%s (JointCommandArray), Pub=%s, rate=%.1f Hz, timeout=%.3f s, gains=%s",
                cmd_topic_.c_str(), TOPIC_LOWCMD, send_rate_hz_, cmd_timeout_s_,
                use_msg_gains_ ? "from-msg" : "fixed-params");
  }

private:
  // -----------------------------
  // Kill latch
  // -----------------------------
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  std::atomic<bool> killed_{false};
  double kill_z_threshold_{0.4};
  std::string odom_topic_;

  void on_odom(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    const double z = msg->pose.pose.position.z;
    if (std::isfinite(z) && z > kill_z_threshold_) {
      const bool was = killed_.exchange(true);
      if (!was) {
        RCLCPP_ERROR(get_logger(),
                     "GO2 HARD STOP LATCHED: z=%.3f > %.3f. Publishing STOP sentinels forever.",
                     z, kill_z_threshold_);
      }
    }
  }

  // -----------------------------
  // LowCmd init/safety
  // -----------------------------
  void init_lowcmd_defaults()
  {
    lowcmd_.head()[0] = 0xFE;
    lowcmd_.head()[1] = 0xEF;
    lowcmd_.level_flag() = 0xFF;
    lowcmd_.gpio() = 0;

    for (int i = 0; i < kNumMotorsAll; ++i) {
      auto& m = lowcmd_.motor_cmd()[i];
      m.mode() = 0x01;
      m.q()    = PosStopF;
      m.dq()   = VelStopF;
      m.kp()   = 0.0f;
      m.kd()   = 0.0f;
      m.tau()  = 0.0f;
    }
  }

  void write_stop_for_commanded_motors()
  {
    for (int i = 0; i < kNumMotorsCmd; ++i) {
      auto& m = lowcmd_.motor_cmd()[i];
      m.mode() = 0x01;
      m.q()    = PosStopF;
      m.dq()   = VelStopF;
      m.kp()   = 0.0f;
      m.kd()   = 0.0f;
      m.tau()  = 0.0f;
    }
  }

  // -----------------------------
  // Command RX
  // -----------------------------
  rclcpp::Subscription<quad_msgs::msg::JointCommandArray>::SharedPtr cmd_sub_;
  quad_msgs::msg::JointCommandArray last_cmd_;
  std::optional<rclcpp::Time> last_cmd_time_;

  void on_cmd(const quad_msgs::msg::JointCommandArray::SharedPtr msg)
  {
    last_cmd_time_ = now();
    last_cmd_ = *msg;
  }

  // -----------------------------
  // Main tick loop
  // -----------------------------
  rclcpp::TimerBase::SharedPtr timer_;

  void tick()
  {
    if (killed_.load()) {
      write_stop_for_commanded_motors();
      stamp_crc_and_write();
      return;
    }

    const rclcpp::Time t = now();
    const bool fresh = last_cmd_time_.has_value() &&
                       (t - *last_cmd_time_).seconds() <= cmd_timeout_s_;

    if (!fresh) {
      write_stop_for_commanded_motors();
      stamp_crc_and_write();
      return;
    }

    // Require at least 12 commands (because message has no names/ids)
    if (last_cmd_.commands.size() < static_cast<size_t>(kNumMotorsCmd)) {
      write_stop_for_commanded_motors();
      stamp_crc_and_write();
      return;
    }

    for (int j = 0; j < kNumMotorsCmd; ++j) {
      apply_joint_command_from_array_index(j, j);
    }

    stamp_crc_and_write();
  }

  void apply_joint_command_from_array_index(int motor_index, int cmd_index)
  {
    if (cmd_index < 0 || cmd_index >= static_cast<int>(last_cmd_.commands.size())) {
      // stop joint
      auto& m = lowcmd_.motor_cmd()[motor_index];
      m.mode() = 0x01;
      m.q()    = PosStopF;
      m.dq()   = VelStopF;
      m.kp()   = 0.0f;
      m.kd()   = 0.0f;
      m.tau()  = 0.0f;
      return;
    }

    const auto& c = last_cmd_.commands[cmd_index];

    const double q   = c.position;
    const double dq  = c.velocity;
    const double tau = c.torque;

    // Gains: either from msg or fixed params
    const double kp = use_msg_gains_ ? c.kp : kp_fixed_;
    const double kd = use_msg_gains_ ? c.kd : kd_fixed_;

    // Validate finiteness
    if (!is_finite(q) || !is_finite(dq) || !is_finite(tau) || !is_finite(kp) || !is_finite(kd)) {
      auto& m = lowcmd_.motor_cmd()[motor_index];
      m.mode() = 0x01;
      m.q()    = PosStopF;
      m.dq()   = VelStopF;
      m.kp()   = 0.0f;
      m.kd()   = 0.0f;
      m.tau()  = 0.0f;
      return;
    }

    // Clamp
    const double q_c   = clamp(q,   q_min_,   q_max_);
    const double dq_c  = clamp(dq, -dq_max_,  dq_max_);
    const double tau_c = clamp(tau,-tau_max_, tau_max_);

    // NOTE: you may also want to clamp kp/kd to nonnegative values:
    const double kp_c = std::max(0.0, kp);
    const double kd_c = std::max(0.0, kd);

    auto& m = lowcmd_.motor_cmd()[motor_index];
    m.mode() = 0x01;
    m.q()   = static_cast<float>(q_c);
    m.dq()  = static_cast<float>(dq_c);
    m.tau() = static_cast<float>(tau_c);
    m.kp()  = static_cast<float>(kp_c);
    m.kd()  = static_cast<float>(kd_c);
  }

  void stamp_crc_and_write()
  {
    lowcmd_.crc() = crc32_core(
        reinterpret_cast<uint32_t*>(&lowcmd_),
        (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);

    lowcmd_pub_->Write(lowcmd_);
  }

  // -----------------------------
  // MotionSwitcher parity
  // -----------------------------
  void release_motion_services()
  {
    MotionSwitcherClient msc;
    msc.SetTimeout(10.0f);
    msc.Init();

    auto queryMotionStatus = [&]() -> bool {
      std::string robotForm, motionName;
      int32_t ret = msc.CheckMode(robotForm, motionName);
      if (ret != 0) {
        RCLCPP_WARN(get_logger(), "MotionSwitcher CheckMode failed: %d", ret);
      }
      return !motionName.empty();
    };

    int attempts = 0;
    while (queryMotionStatus() && rclcpp::ok() && attempts < 20) {
      RCLCPP_WARN(get_logger(), "Motion control service appears active; attempting ReleaseMode()...");
      int32_t ret = msc.ReleaseMode();
      if (ret == 0) {
        RCLCPP_INFO(get_logger(), "ReleaseMode succeeded.");
      } else {
        RCLCPP_WARN(get_logger(), "ReleaseMode failed: %d", ret);
      }
      attempts++;
      rclcpp::sleep_for(std::chrono::seconds(2));
    }

    if (attempts >= 20) {
      RCLCPP_WARN(get_logger(),
                  "Gave up trying to ReleaseMode after %d attempts. LowCmd may be ignored.",
                  attempts);
    } else {
      RCLCPP_INFO(get_logger(), "Motion control service appears deactivated.");
    }
  }

private:
  // Params
  std::string nic_;
  std::string cmd_topic_;
  double send_rate_hz_{200.0};
  double cmd_timeout_s_{0.05};

  bool use_msg_gains_{true};
  double kp_fixed_{60.0}, kd_fixed_{5.0};

  double q_min_{-3.0}, q_max_{3.0}, dq_max_{40.0}, tau_max_{60.0};

  bool release_motion_mode_{true};

  // Unitree
  std::shared_ptr<ChannelPublisher<unitree_go::msg::dds_::LowCmd_>> lowcmd_pub_;
  unitree_go::msg::dds_::LowCmd_ lowcmd_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CmdJointsToUnitree>());
  rclcpp::shutdown();
  return 0;
}
