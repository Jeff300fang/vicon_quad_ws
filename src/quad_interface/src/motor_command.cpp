// cmd_joints_to_unitree.cpp
//
// ROS2 node: sensor_msgs/JointState (command) -> Unitree GO2 LowCmd (rt/lowcmd)
// Matches Unitree SDK2 low-level example semantics:
//  - head[0]=0xFE, head[1]=0xEF, level_flag=0xFF, gpio=0
//  - motor_cmd[0..19] initialized to "stop" sentinels (PosStopF/VelStopF), mode=0x01
//  - commanded motors are 0..11; remaining 12..19 left in safe defaults
//  - every publish computes CRC32 like SDK example
//  - on stale/malformed/non-finite commands: write stop sentinels (do NOT hold last q)
//  - optional MotionSwitcherClient release mode (recommended)
//
// Build deps:
//   rclcpp, sensor_msgs, unitree_sdk2 includes/libs, unitree go2 idl
//

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <algorithm>

#include "nav_msgs/msg/odometry.hpp"
#include <atomic>
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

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
  CmdJointsToUnitree() : Node("cmd_joints_to_unitree")
  {
    nic_            = declare_parameter<std::string>("nic", "eno1");
    cmd_topic_      = declare_parameter<std::string>("cmd_topic", "/cmd_joints");
    send_rate_hz_   = declare_parameter<double>("send_rate_hz", 200.0);
    cmd_timeout_s_  = declare_parameter<double>("cmd_timeout_s", 0.05);

    // Gains used when actively commanding (not used in stop mode)
    kp_ = declare_parameter<double>("kp", 60.0);
    kd_ = declare_parameter<double>("kd", 5.0);

    // Optional clamps (safer than raw pass-through). Disable by widening limits if desired.
    q_min_   = declare_parameter<double>("hw_clamp.q_min",  -3.0);
    q_max_   = declare_parameter<double>("hw_clamp.q_max",   3.0);
    dq_max_  = declare_parameter<double>("hw_clamp.dq_max", 40.0);
    tau_max_ = declare_parameter<double>("hw_clamp.tau_max", 60.0);

    // Name-based mapping (recommended). If empty, use index-based.
    // Provide 12 joint names in Unitree motor order (0..11).
    joint_names_ = declare_parameter<std::vector<std::string>>(
        "joint_names", std::vector<std::string>{});

    // Whether to attempt to release motion mode on startup (like Unitree example)
    release_motion_mode_ = declare_parameter<bool>("release_motion_mode", true);

    // Init Unitree channel
    ChannelFactory::Instance()->Init(0, nic_.c_str());

    // Publisher
    lowcmd_pub_ = std::make_shared<ChannelPublisher<unitree_go::msg::dds_::LowCmd_>>(TOPIC_LOWCMD);
    lowcmd_pub_->InitChannel();

    init_lowcmd_defaults();

    // Optionally release motion mode services (recommended)
    if (release_motion_mode_) {
      release_motion_services();
    }

    // Subscribe to JointState commands
    cmd_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        cmd_topic_, rclcpp::QoS(10),
        std::bind(&CmdJointsToUnitree::on_cmd, this, std::placeholders::_1));

    // Fixed-rate publish loop
    const auto period = std::chrono::duration<double>(1.0 / std::max(1e-3, send_rate_hz_));
    timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&CmdJointsToUnitree::tick, this));

    if (!joint_names_.empty() && joint_names_.size() != static_cast<size_t>(kNumMotorsCmd)) {
      RCLCPP_WARN(get_logger(),
                  "Parameter joint_names has %zu entries; expected %d. "
                  "Name mapping will be disabled (falling back to index-based).",
                  joint_names_.size(), kNumMotorsCmd);
      joint_names_.clear();
    }

    odom_topic_ = declare_parameter<std::string>("odom_topic", TOPIC_VICON_ODOM);
    kill_z_threshold_ = declare_parameter<double>("kill_z_threshold", kKillZThreshold);

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
        odom_topic_, rclcpp::QoS(10),
        std::bind(&CmdJointsToUnitree::on_odom, this, std::placeholders::_1));

    RCLCPP_INFO(get_logger(),
                "Started. Sub=%s (JointState), Pub=%s, rate=%.1f Hz, timeout=%.3f s, mapping=%s",
                cmd_topic_.c_str(), TOPIC_LOWCMD, send_rate_hz_, cmd_timeout_s_,
                joint_names_.empty() ? "index" : "name");
  }

private:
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
                    "GO2 HARD STOP LATCHED: z=%.3f > %.3f. "
                    "Publishing STOP sentinels forever.",
                    z, kill_z_threshold_);
      }
    }
  }

  void init_lowcmd_defaults()
  {
    // Match Unitree example
    lowcmd_.head()[0] = 0xFE;
    lowcmd_.head()[1] = 0xEF;
    lowcmd_.level_flag() = 0xFF;
    lowcmd_.gpio() = 0;

    // Initialize all 20 motors to stop sentinels
    for (int i = 0; i < kNumMotorsAll; ++i) {
      auto& m = lowcmd_.motor_cmd()[i];
      m.mode() = 0x01;     // servo (PMSM)
      m.q()    = PosStopF; // stop sentinel
      m.dq()   = VelStopF; // stop sentinel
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

  void on_cmd(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    last_cmd_time_ = now();
    last_cmd_ = *msg;

    // If using name-based mapping, rebuild the lookup map if needed
    if (!joint_names_.empty()) {
      rebuild_name_to_index_if_needed(last_cmd_);
    }
  }

  void rebuild_name_to_index_if_needed(const sensor_msgs::msg::JointState& msg)
  {
    // Only rebuild when msg.name changes size/content (cheap heuristic)
    if (msg.name.size() != last_name_size_) {
      name_to_msg_index_.assign(kNumMotorsCmd, -1);
      last_name_size_ = msg.name.size();
      last_name_hash_ = 0;
      for (const auto& n : msg.name) last_name_hash_ ^= std::hash<std::string>{}(n);

      for (int j = 0; j < kNumMotorsCmd; ++j) {
        const auto& expected = joint_names_[j];
        int found = -1;
        for (size_t i = 0; i < msg.name.size(); ++i) {
          if (msg.name[i] == expected) { found = static_cast<int>(i); break; }
        }
        name_to_msg_index_[j] = found;
      }

      // Warn once if any missing
      bool any_missing = false;
      for (int j = 0; j < kNumMotorsCmd; ++j) {
        if (name_to_msg_index_[j] < 0) { any_missing = true; break; }
      }
      if (any_missing) {
        RCLCPP_WARN(get_logger(),
                    "Name-based mapping: some joints not found in JointState.name. "
                    "Missing joints will be STOPped.");
      }
    } else {
      // also detect content changes even if same size
      size_t h = 0;
      for (const auto& n : msg.name) h ^= std::hash<std::string>{}(n);
      if (h != last_name_hash_) {
        last_name_size_ = 0; // force rebuild next callback
      }
    }
  }

  void tick()
  {
    if (killed_.load()) {
      write_stop_for_commanded_motors();
      stamp_crc_and_write();  // keep sending STOP at rate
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

    // If index-based: require at least 12 positions
    if (joint_names_.empty()) {
      if (last_cmd_.position.size() < static_cast<size_t>(kNumMotorsCmd)) {
        write_stop_for_commanded_motors();
        stamp_crc_and_write();
        return;
      }

      for (int j = 0; j < kNumMotorsCmd; ++j) {
        apply_joint_command_from_msg_index(j, j);
      }

      stamp_crc_and_write();
      return;
    }

    // Name-based mapping:
    // For each motor j, use mapped msg index; if missing => STOP that joint
    for (int j = 0; j < kNumMotorsCmd; ++j) {
      const int mi = (j < (int)name_to_msg_index_.size()) ? name_to_msg_index_[j] : -1;
      if (mi < 0) {
        // stop this joint if not present
        auto& m = lowcmd_.motor_cmd()[j];
        m.mode() = 0x01;
        m.q()    = PosStopF;
        m.dq()   = VelStopF;
        m.kp()   = 0.0f;
        m.kd()   = 0.0f;
        m.tau()  = 0.0f;
        continue;
      }
      apply_joint_command_from_msg_index(j, mi);
    }

    stamp_crc_and_write();
  }

  void apply_joint_command_from_msg_index(int motor_index, int msg_index)
  {
    // Guard against short arrays
    if (msg_index < 0 || msg_index >= (int)last_cmd_.position.size()) {
      auto& m = lowcmd_.motor_cmd()[motor_index];
      m.mode() = 0x01;
      m.q()    = PosStopF;
      m.dq()   = VelStopF;
      m.kp()   = 0.0f;
      m.kd()   = 0.0f;
      m.tau()  = 0.0f;
      return;
    }

    const double q   = last_cmd_.position[msg_index];
    const double dq  = (msg_index < (int)last_cmd_.velocity.size()) ? last_cmd_.velocity[msg_index] : 0.0;
    const double tau = (msg_index < (int)last_cmd_.effort.size())   ? last_cmd_.effort[msg_index]   : 0.0;

    if (!is_finite(q) || !is_finite(dq) || !is_finite(tau)) {
      // Non-finite => stop this joint (match safety)
      auto& m = lowcmd_.motor_cmd()[motor_index];
      m.mode() = 0x01;
      m.q()    = PosStopF;
      m.dq()   = VelStopF;
      m.kp()   = 0.0f;
      m.kd()   = 0.0f;
      m.tau()  = 0.0f;
      return;
    }

    const double q_c   = clamp(q,   q_min_,   q_max_);
    const double dq_c  = clamp(dq, -dq_max_,  dq_max_);
    const double tau_c = clamp(tau,-tau_max_, tau_max_);

    auto& m = lowcmd_.motor_cmd()[motor_index];
    m.mode() = 0x01;
    m.q()   = static_cast<float>(q_c);
    m.dq()  = static_cast<float>(dq_c);
    m.tau() = static_cast<float>(tau_c);
    m.kp()  = static_cast<float>(kp_);
    m.kd()  = static_cast<float>(kd_);
  }

  void stamp_crc_and_write()
  {
    // If your IDL has head().stamp(), keep it. Otherwise remove this line.

    // CRC must be computed after all fields are updated
    lowcmd_.crc() = crc32_core(
        reinterpret_cast<uint32_t*>(&lowcmd_),
        (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);

    lowcmd_pub_->Write(lowcmd_);
  }

  // MotionSwitcher parity with Unitree example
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
      RCLCPP_WARN(get_logger(),
                  "Motion control service appears active; attempting ReleaseMode()...");
      int32_t ret = msc.ReleaseMode();
      if (ret == 0) {
        RCLCPP_INFO(get_logger(), "ReleaseMode succeeded.");
      } else {
        RCLCPP_WARN(get_logger(), "ReleaseMode failed: %d", ret);
      }
      attempts++;
      // sleep without blocking executor callbacks too badly (startup only)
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
  double kp_{60.0}, kd_{5.0};
  double q_min_{-3.0}, q_max_{3.0}, dq_max_{40.0}, tau_max_{60.0};
  bool release_motion_mode_{true};
  std::vector<std::string> joint_names_;

  // ROS
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr cmd_sub_;
  rclcpp::TimerBase::SharedPtr timer_;

  // Last command
  sensor_msgs::msg::JointState last_cmd_;
  std::optional<rclcpp::Time> last_cmd_time_;

  // Name mapping cache
  std::vector<int> name_to_msg_index_;
  size_t last_name_size_{0};
  size_t last_name_hash_{0};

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
