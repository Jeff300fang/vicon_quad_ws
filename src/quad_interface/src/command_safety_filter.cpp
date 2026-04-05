// cmd_joint_command_array_safety_filter.cpp
//
// ROS2 node: quad_msgs/JointCommandArray (raw) -> quad_msgs/JointCommandArray (safe)
//
// Semantics:
//  - fixed-rate publish loop
//  - hard-stop latch if any commanded position violates per-joint limits (or non-finite)
//  - ALSO hard-stop latch if any MEASURED joint position violates per-joint limits
//    (subscribes to /go2/lowstate/joint_states by default)
//  - IF ESTOP LATCHED: PUBLISH NOTHING (downstream Unitree bridge will timeout and send stop sentinels)
//  - IF STALE: publish nothing (default), letting downstream timeout-stop
//  - NO REACTIVATION: restart node to clear E-STOP
//
// Build deps:
//   rclcpp, quad_msgs, sensor_msgs

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <algorithm>
#include <atomic>
#include <limits>
#include <array>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

#include "quad_msgs/msg/joint_command_array.hpp"
#include "quad_msgs/msg/joint_command.hpp"

namespace {

static inline bool is_finite(double x) { return std::isfinite(x); }
static inline double clamp(double x, double lo, double hi) {
  return std::max(lo, std::min(hi, x));
}

constexpr int kNumMotorsCmd = 12;

struct JointLimit { double q_min; double q_max; };

static const std::array<const char*, kNumMotorsCmd> kJointNames = {{
  "FR_hip_joint",   "FR_thigh_joint",  "FR_calf_joint",
  "FL_hip_joint",   "FL_thigh_joint",  "FL_calf_joint",
  "RR_hip_joint",   "RR_thigh_joint",  "RR_calf_joint",
  "RL_hip_joint",   "RL_thigh_joint",  "RL_calf_joint"
}};

static const std::array<JointLimit, kNumMotorsCmd> kLimits = {{
  {-0.8,  0.8}, {-3.0,  1.75}, {-2.9, -0.8},
  {-0.8,  0.8}, {-3.0,  1.75}, {-2.9, -0.8},
  {-0.8,  0.8}, {-3.0,  1.75}, {-2.9, -0.8},
  {-0.8,  0.8}, {-3.0,  1.75}, {-2.9, -0.8}
}};

}  // namespace

class CmdJointSafetyFilter : public rclcpp::Node
{
public:
  CmdJointSafetyFilter() : Node("cmd_joint_command_array_safety_filter")
  {
    // Command topics
    in_topic_      = declare_parameter<std::string>("in_topic", "/cmd_joints_repeated");
    out_topic_     = declare_parameter<std::string>("out_topic", "/cmd_joints_safe");
    send_rate_hz_  = declare_parameter<double>("send_rate_hz", 200.0);
    cmd_timeout_s_ = declare_parameter<double>("cmd_timeout_s", 0.05);

    // Measured joint states topic (GO2 lowstate joint states)
    js_topic_ = declare_parameter<std::string>("joint_state_topic", "/go2/lowstate/joint_states");

    // Policy toggles
    clamp_instead_of_kill_ = declare_parameter<bool>("clamp_instead_of_kill", false);
    stop_publishing_when_killed_ = declare_parameter<bool>("stop_publishing_when_killed", true);
    stop_publishing_when_stale_  = declare_parameter<bool>("stop_publishing_when_stale",  true);

    // Measured limit checking options
    check_measured_limits_ = declare_parameter<bool>("check_measured_limits", true);

    // Margin expands bounds slightly: effective bounds are [q_min - margin, q_max + margin]
    measured_margin_rad_ = declare_parameter<double>("measured_margin_rad", 0.03);

    // Require N consecutive violating samples before latching E-STOP (helps avoid noise trips)
    measured_violation_count_to_trip_ = declare_parameter<int>("measured_violation_count_to_trip", 3);
    measured_timeout_s_ = declare_parameter<double>("measured_timeout_s", 0.2);

    pub_ = create_publisher<quad_msgs::msg::JointCommandArray>(out_topic_, rclcpp::QoS(10));

    cmd_sub_ = create_subscription<quad_msgs::msg::JointCommandArray>(
      in_topic_, rclcpp::QoS(10),
      std::bind(&CmdJointSafetyFilter::on_cmd, this, std::placeholders::_1));

    js_sub_ = create_subscription<sensor_msgs::msg::JointState>(
      js_topic_, rclcpp::QoS(50),
      std::bind(&CmdJointSafetyFilter::on_joint_state, this, std::placeholders::_1));

    // Init measured buffers
    for (int i = 0; i < kNumMotorsCmd; ++i) {
      measured_q_[i] = std::numeric_limits<double>::quiet_NaN();
      meas_violation_counts_[i] = 0;
    }

    const auto period = std::chrono::duration<double>(1.0 / std::max(1e-3, send_rate_hz_));
    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&CmdJointSafetyFilter::tick, this));

    RCLCPP_INFO(get_logger(),
      "Started.\n"
      "  cmd in=%s  cmd out=%s  rate=%.1f Hz  cmd_timeout=%.3f s\n"
      "  joint_state_topic=%s  check_measured_limits=%s  measured_margin=%.3f rad  trip_count=%d  measured_timeout=%.3f s\n"
      "  policy=%s  stop_pub(killed)=%s  stop_pub(stale)=%s\n"
      "  NOTE: No reactivation; restart node to clear latch.",
      in_topic_.c_str(), out_topic_.c_str(), send_rate_hz_, cmd_timeout_s_,
      js_topic_.c_str(), check_measured_limits_ ? "true" : "false",
      measured_margin_rad_, measured_violation_count_to_trip_, measured_timeout_s_,
      clamp_instead_of_kill_ ? "clamp" : "kill-latch",
      stop_publishing_when_killed_ ? "true" : "false",
      stop_publishing_when_stale_ ? "true" : "false");
  }

private:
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
  // Measured JointState RX
  // -----------------------------
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr js_sub_;
  std::string js_topic_;

  std::array<double, kNumMotorsCmd> measured_q_;
  std::array<int,    kNumMotorsCmd> meas_violation_counts_;
  std::optional<rclcpp::Time> last_meas_time_;

  // Map a JointState.name entry to our joint index [0..11], or -1 if unknown
  int joint_index_from_name(const std::string& name) const
  {
    for (int i = 0; i < kNumMotorsCmd; ++i) {
      if (name == kJointNames[i]) return i;
    }
    return -1;
  }

  void on_joint_state(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    last_meas_time_ = now();

    // Only uses positions; velocities/effort ignored.
    const size_t n = std::min(msg->name.size(), msg->position.size());
    for (size_t i = 0; i < n; ++i) {
      measured_q_[i] = msg->position[i];
    }
  }

  // -----------------------------
  // Kill latch
  // -----------------------------
  std::atomic<bool> killed_{false};
  std::string kill_reason_;

  void latch_kill(const std::string& reason)
  {
    const bool was = killed_.exchange(true);
    if (!was) {
      kill_reason_ = reason;
      RCLCPP_ERROR(get_logger(), "SAFETY FILTER E-STOP LATCHED: %s", reason.c_str());
    }
  }

  // -----------------------------
  // Publish loop
  // -----------------------------
  rclcpp::Publisher<quad_msgs::msg::JointCommandArray>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  void tick()
  {
    // If latched E-STOP: publish nothing
    if (killed_.load()) {
      if (stop_publishing_when_killed_) return;
      return;
    }

    // Optional: measured joint-limit monitoring
    if (check_measured_limits_) {
      check_measured_joint_limits();
      if (killed_.load()) {
        if (stop_publishing_when_killed_) return;
        return;
      }
    }

    // Command freshness
    const rclcpp::Time t = now();
    const bool fresh = last_cmd_time_.has_value() &&
                       (t - *last_cmd_time_).seconds() <= cmd_timeout_s_;

    if (!fresh) {
      if (stop_publishing_when_stale_) return;
      return;
    }

    // Require at least 12 commands
    if (last_cmd_.commands.size() < static_cast<size_t>(kNumMotorsCmd)) {
      latch_kill("commands.size() < 12");
      return;
    }

    quad_msgs::msg::JointCommandArray out = last_cmd_;

    // Check constraints on commanded joints 0..11
    for (int j = 0; j < kNumMotorsCmd; ++j) {
      auto& c = out.commands[j];

      if (!is_finite(c.position) || !is_finite(c.velocity) ||
          !is_finite(c.torque)   || !is_finite(c.kp) || !is_finite(c.kd)) {
        latch_kill("non-finite command");
        return;
      }

      const auto lim = kLimits[j];
      if (c.position < lim.q_min || c.position > lim.q_max) {
        if (clamp_instead_of_kill_) {
          c.position = clamp(c.position, lim.q_min, lim.q_max);
        } else {
          char buf[256];
          std::snprintf(buf, sizeof(buf),
                        "command limit violation at %s (idx %d): q=%.6f not in [%.6f, %.6f]",
                        kJointNames[j], j, c.position, lim.q_min, lim.q_max);
          latch_kill(buf);
          return;
        }
      }
    }

    // Safe: republish
    pub_->publish(out);
  }

  void check_measured_joint_limits()
  {
    const rclcpp::Time t = now();

    // If we haven't received joint states recently, don't trip on missing data.
    // (We also don't "clear" anything; we just refrain from checking.)
    if (!last_meas_time_.has_value() ||
        (t - *last_meas_time_).seconds() > measured_timeout_s_) {
      // Reset counters so a single late packet doesn't accumulate old violations
      for (int j = 0; j < kNumMotorsCmd; ++j) meas_violation_counts_[j] = 0;
      return;
    }
    const double margin = std::max(0.0, measured_margin_rad_);

    for (int j = 0; j < kNumMotorsCmd; ++j) {
      const double q = measured_q_[j];

      // If joint not present or not finite, don't use it to trip; reset its counter.
      if (!is_finite(q)) {
        meas_violation_counts_[j] = 0;
        continue;
      }

      const auto lim = kLimits[j];
      const double lo = lim.q_min - margin;
      const double hi = lim.q_max + margin;
      
      const bool violated = (q < lo) || (q > hi);
      if (violated) {
        meas_violation_counts_[j]++;

        if (meas_violation_counts_[j] >= measured_violation_count_to_trip_) {
          char buf[256];
          std::snprintf(buf, sizeof(buf),
                        "MEASURED limit violation at %s (idx %d): q=%.6f not in [%.6f, %.6f] (margin=%.3f, count=%d)",
                        kJointNames[j], j, q, lo, hi, margin, meas_violation_counts_[j]);
          latch_kill(buf);
          return;
        }
      } else {
        meas_violation_counts_[j] = 0;
      }
    }
  }

private:
  // Params
  std::string in_topic_;
  std::string out_topic_;
  double send_rate_hz_{200.0};
  double cmd_timeout_s_{0.05};

  bool clamp_instead_of_kill_{false};
  bool stop_publishing_when_killed_{true};
  bool stop_publishing_when_stale_{true};

  bool check_measured_limits_{true};
  double measured_margin_rad_{0.03};
  int measured_violation_count_to_trip_{1};
  double measured_timeout_s_{0.2};
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CmdJointSafetyFilter>());
  rclcpp::shutdown();
  return 0;
}
