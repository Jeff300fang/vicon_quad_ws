#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_srvs/srv/trigger.hpp"

using namespace std::chrono_literals;

namespace safety_filter
{

static inline double clamp(double x, double lo, double hi)
{
  return std::max(lo, std::min(hi, x));
}

static inline bool is_finite(double x)
{
  return std::isfinite(x);
}

enum class SafetyMode : uint8_t
{
  PASS_THROUGH = 0,
  SAFE_HOLD    = 1,  // Hold measured posture (PD-ish semantics done downstream)
  E_STOP       = 2   // Latched; requires reset
};

struct JointLimits
{
  double q_min{ -1e9 };
  double q_max{  1e9 };
  double dq_max{ 1e9 };
  double tau_max{ 1e9 };

  double dq_slew_max{ 1e9 };   // max change in dq_des per second
  double q_slew_max{ 1e9 };    // max change in q_des per second
  double tau_slew_max{ 1e9 };  // max change in tau_ff per second
};

class CommandSafetyFilter : public rclcpp::Node
{
public:
  CommandSafetyFilter()
  : Node("command_safety_filter")
  {
    // ---- Parameters (tune these for your robot) ----
    raw_cmd_topic_   = this->declare_parameter<std::string>("raw_cmd_topic", "/planner/joint_command_raw");
    meas_state_topic_= this->declare_parameter<std::string>("meas_state_topic", "/joint_states");
    safe_cmd_topic_  = this->declare_parameter<std::string>("safe_cmd_topic", "/safety/joint_command_safe");
    status_topic_    = this->declare_parameter<std::string>("status_topic", "/safety/status");

    control_rate_hz_ = this->declare_parameter<double>("control_rate_hz", 200.0);
    cmd_timeout_s_   = this->declare_parameter<double>("cmd_timeout_s", 0.05);  // 50 ms watchdog

    // Safety behavior
    max_hold_time_s_ = this->declare_parameter<double>("max_hold_time_s", 10.0); // after which keep holding anyway
    latch_estop_     = this->declare_parameter<bool>("latch_estop", true);

    // Define joint list explicitly to avoid name mismatch issues.
    // If empty, we use whatever arrives in the first measured state.
    joint_names_ = this->declare_parameter<std::vector<std::string>>("joint_names", {});

    // Default limits (override in YAML per joint)
    default_limits_.q_min        = this->declare_parameter<double>("default.q_min", -2.8);
    default_limits_.q_max        = this->declare_parameter<double>("default.q_max",  2.8);
    default_limits_.dq_max       = this->declare_parameter<double>("default.dq_max", 30.0);
    default_limits_.tau_max      = this->declare_parameter<double>("default.tau_max", 40.0);
    default_limits_.q_slew_max   = this->declare_parameter<double>("default.q_slew_max", 20.0);   // rad/s
    default_limits_.dq_slew_max  = this->declare_parameter<double>("default.dq_slew_max", 200.0); // (rad/s)/s
    default_limits_.tau_slew_max = this->declare_parameter<double>("default.tau_slew_max", 500.0);// (Nm)/s

    // Per-joint overrides: parameters like "limits.FL_hip.q_min" etc.
    // For simplicity, we populate per-joint limits once we know the joint list.

    // ---- Pub/Sub ----
    raw_cmd_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      raw_cmd_topic_, rclcpp::QoS(10),
      std::bind(&CommandSafetyFilter::on_raw_cmd, this, std::placeholders::_1));

    meas_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      meas_state_topic_, rclcpp::QoS(50),
      std::bind(&CommandSafetyFilter::on_meas_state, this, std::placeholders::_1));

    safe_cmd_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(safe_cmd_topic_, rclcpp::QoS(10));
    status_pub_   = this->create_publisher<std_msgs::msg::String>(status_topic_, rclcpp::QoS(10));

    reset_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "/safety/reset",
      std::bind(&CommandSafetyFilter::on_reset, this, std::placeholders::_1, std::placeholders::_2));

    // Timer loop publishes at fixed rate regardless of input event timing.
    const auto period = std::chrono::duration<double>(1.0 / std::max(1e-3, control_rate_hz_));
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&CommandSafetyFilter::tick, this));

    RCLCPP_INFO(this->get_logger(), "CommandSafetyFilter started: raw=%s meas=%s safe=%s",
                raw_cmd_topic_.c_str(), meas_state_topic_.c_str(), safe_cmd_topic_.c_str());
  }

private:
  // ---- Callbacks ----
  void on_raw_cmd(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    last_raw_cmd_time_ = this->now();
    last_raw_cmd_ = *msg;

    // Build name->index map for the incoming command.
    raw_cmd_index_.clear();
    for (size_t i = 0; i < msg->name.size(); ++i) {
      raw_cmd_index_[msg->name[i]] = i;
    }
  }

  void on_meas_state(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    last_meas_time_ = this->now();
    last_meas_state_ = *msg;

    meas_index_.clear();
    for (size_t i = 0; i < msg->name.size(); ++i) {
      meas_index_[msg->name[i]] = i;
    }

    // Initialize joint list (and limits) if not provided.
    if (!initialized_) {
      if (joint_names_.empty()) {
        joint_names_ = msg->name;
      }
      init_limits_for_joint_list();
      initialized_ = true;
      RCLCPP_INFO(this->get_logger(), "Initialized safety filter with %zu joints.", joint_names_.size());
    }
  }

  void on_reset(const std::shared_ptr<std_srvs::srv::Trigger::Request>,
                std::shared_ptr<std_srvs::srv::Trigger::Response> resp)
  {
    mode_ = SafetyMode::PASS_THROUGH;
    estop_reason_.reset();
    resp->success = true;
    resp->message = "Safety filter reset to PASS_THROUGH.";
  }

  // ---- Main periodic loop ----
  void tick()
  {
    if (!initialized_) {
      publish_status("WAITING_FOR_MEAS_STATE");
      return;
    }

    const rclcpp::Time now = this->now();
    const bool cmd_fresh = (last_raw_cmd_time_.has_value() &&
                           (now - *last_raw_cmd_time_).seconds() <= cmd_timeout_s_);
    const bool meas_fresh = (last_meas_time_.has_value() &&
                            (now - *last_meas_time_).seconds() <= 0.5); // generous

    if (!meas_fresh) {
      // If we don't trust measurements, best we can do is E_STOP or a very conservative mode.
      enter_estop("MEAS_STATE_TIMEOUT");
    } else if (!cmd_fresh) {
      // Planner stopped. Enter hold (not necessarily E_STOP).
      if (mode_ != SafetyMode::E_STOP) {
        mode_ = SafetyMode::SAFE_HOLD;
        hold_enter_time_ = now;
      }
    }

    sensor_msgs::msg::JointState out;
    out.header.stamp = now;
    out.name = joint_names_;
    out.position.resize(joint_names_.size(), 0.0);
    out.velocity.resize(joint_names_.size(), 0.0);
    out.effort.resize(joint_names_.size(), 0.0);

    std::string status;

    switch (mode_) {
      case SafetyMode::PASS_THROUGH:
        status = compute_safe_pass_through(out, now);
        break;
      case SafetyMode::SAFE_HOLD:
        status = compute_safe_hold(out, now);
        break;
      case SafetyMode::E_STOP:
      default:
        status = compute_safe_hold(out, now); // hold posture output; your HW node may translate to damping/e-stop
        break;
    }

    safe_cmd_pub_->publish(out);
    publish_status(status);
  }

  // ---- Safety computations ----

  // PASS_THROUGH: filter raw command using limits and slew rates.
  std::string compute_safe_pass_through(sensor_msgs::msg::JointState & out, const rclcpp::Time& now)
  {
    if (!last_raw_cmd_time_.has_value()) {
      mode_ = SafetyMode::SAFE_HOLD;
      hold_enter_time_ = now;
      return "NO_RAW_CMD -> SAFE_HOLD";
    }

    // Need previous output for slew limiting.
    if (!last_safe_cmd_.has_value()) {
      // First iteration: initialize from measured state (smooth start).
      fill_from_measured(out);
      last_safe_cmd_ = out;
      return "INIT_FROM_MEAS";
    }

    // For each joint, read desired from raw, clamp, slew-limit.
    // Any hard violation can trigger E_STOP depending on policy.
    bool hard_violation = false;
    std::string reason;

    const double dt = std::max(1e-6, (now - last_tick_time_).seconds());
    for (size_t j = 0; j < joint_names_.size(); ++j) {
      const auto& name = joint_names_[j];
      const auto lim = limits_.at(name);
      const auto prev = (*last_safe_cmd_); // previous safe output

      // Pull raw cmd; if missing, fall back to prev (or measured).
      auto it = raw_cmd_index_.find(name);
      const bool has = (it != raw_cmd_index_.end());
      const size_t i = has ? it->second : 0;

      double q = has && i < last_raw_cmd_.position.size() ? last_raw_cmd_.position[i] : prev.position[j];
      double dq = has && i < last_raw_cmd_.velocity.size() ? last_raw_cmd_.velocity[i] : prev.velocity[j];
      double tau = has && i < last_raw_cmd_.effort.size() ? last_raw_cmd_.effort[i] : prev.effort[j];

      // Finite checks
      if (!is_finite(q) || !is_finite(dq) || !is_finite(tau)) {
        hard_violation = true;
        reason = "NON_FINITE_CMD";
        break;
      }

      // Hard clamps
      if (q < lim.q_min || q > lim.q_max) { hard_violation = true; reason = "Q_LIMIT"; }
      if (std::abs(dq) > lim.dq_max)       { hard_violation = true; reason = "DQ_LIMIT"; }
      if (std::abs(tau) > lim.tau_max)     { hard_violation = true; reason = "TAU_LIMIT"; }

      q   = clamp(q, lim.q_min, lim.q_max);
      dq  = clamp(dq, -lim.dq_max, lim.dq_max);
      tau = clamp(tau, -lim.tau_max, lim.tau_max);

      // Slew limiting (rate * dt)
      const double q_step   = lim.q_slew_max * dt;
      const double dq_step  = lim.dq_slew_max * dt;
      const double tau_step = lim.tau_slew_max * dt;

      q   = clamp(q,   prev.position[j] - q_step,   prev.position[j] + q_step);
      dq  = clamp(dq,  prev.velocity[j] - dq_step,  prev.velocity[j] + dq_step);
      tau = clamp(tau, prev.effort[j]   - tau_step, prev.effort[j]   + tau_step);

      // Optional: state-consistency check (prevent teleport from measured)
      // If desired position is too far from measured, treat as violation or clamp.
      const double q_meas = get_measured_position(name, prev.position[j]);
      if (std::abs(q - q_meas) > 1.5) { // rad threshold example; tune
        // Here we choose to clamp rather than estop:
        q = clamp(q, q_meas - 1.5, q_meas + 1.5);
      }

      out.position[j] = q;
      out.velocity[j] = dq;
      out.effort[j]   = tau;
    }

    if (hard_violation) {
      if (latch_estop_) {
        enter_estop(reason);
        // Output hold posture this tick.
        fill_from_measured(out);
        last_safe_cmd_ = out;
        last_tick_time_ = now;
        return "E_STOP(" + reason + ")";
      } else {
        mode_ = SafetyMode::SAFE_HOLD;
        hold_enter_time_ = now;
        fill_from_measured(out);
        last_safe_cmd_ = out;
        last_tick_time_ = now;
        return "SAFE_HOLD(" + reason + ")";
      }
    }

    last_safe_cmd_ = out;
    last_tick_time_ = now;
    return "PASS_THROUGH";
  }

  // SAFE_HOLD / E_STOP output: hold measured posture, zero feedforward torque
  std::string compute_safe_hold(sensor_msgs::msg::JointState & out, const rclcpp::Time& now)
  {
    fill_from_measured(out);

    // Zero desired velocity and effort in hold.
    std::fill(out.velocity.begin(), out.velocity.end(), 0.0);
    std::fill(out.effort.begin(), out.effort.end(), 0.0);

    last_safe_cmd_ = out;
    last_tick_time_ = now;

    if (mode_ == SafetyMode::E_STOP) {
      return estop_reason_.has_value() ? ("E_STOP_LATCHED(" + *estop_reason_ + ")") : "E_STOP_LATCHED";
    }

    // SAFE_HOLD
    return "SAFE_HOLD";
  }

  void fill_from_measured(sensor_msgs::msg::JointState & out)
  {
    for (size_t j = 0; j < joint_names_.size(); ++j) {
      const auto& name = joint_names_[j];
      auto it = meas_index_.find(name);
      if (it != meas_index_.end()) {
        const size_t i = it->second;
        if (i < last_meas_state_.position.size()) {
          out.position[j] = last_meas_state_.position[i];
        }
        if (i < last_meas_state_.velocity.size()) {
          out.velocity[j] = last_meas_state_.velocity[i];
        }
      }
    }
  }

  double get_measured_position(const std::string& name, double fallback) const
  {
    auto it = meas_index_.find(name);
    if (it == meas_index_.end()) return fallback;
    const size_t i = it->second;
    if (i >= last_meas_state_.position.size()) return fallback;
    return last_meas_state_.position[i];
  }

  void enter_estop(const std::string& reason)
  {
    mode_ = SafetyMode::E_STOP;
    estop_reason_ = reason;
  }

  void publish_status(const std::string& s)
  {
    std_msgs::msg::String msg;
    msg.data = s;
    status_pub_->publish(msg);
  }

  void init_limits_for_joint_list()
  {
    limits_.clear();
    for (const auto& jn : joint_names_) {
      JointLimits lim = default_limits_;

      // Example: per-joint overrides
      // limits.<joint_name>.q_min, limits.<joint_name>.q_max, etc.
      // Note: joint names may contain '/', so be cautious; you can map names to safe param keys.
      const std::string key = sanitize_joint_name(jn);

      lim.q_min        = this->declare_parameter<double>("limits." + key + ".q_min", lim.q_min);
      lim.q_max        = this->declare_parameter<double>("limits." + key + ".q_max", lim.q_max);
      lim.dq_max       = this->declare_parameter<double>("limits." + key + ".dq_max", lim.dq_max);
      lim.tau_max      = this->declare_parameter<double>("limits." + key + ".tau_max", lim.tau_max);
      lim.q_slew_max   = this->declare_parameter<double>("limits." + key + ".q_slew_max", lim.q_slew_max);
      lim.dq_slew_max  = this->declare_parameter<double>("limits." + key + ".dq_slew_max", lim.dq_slew_max);
      lim.tau_slew_max = this->declare_parameter<double>("limits." + key + ".tau_slew_max", lim.tau_slew_max);

      limits_[jn] = lim;
    }
  }

  static std::string sanitize_joint_name(const std::string& name)
  {
    // Convert characters that may break YAML param keys.
    std::string out = name;
    for (auto& c : out) {
      if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) c = '_';
    }
    return out;
  }

private:
  // Params
  std::string raw_cmd_topic_;
  std::string meas_state_topic_;
  std::string safe_cmd_topic_;
  std::string status_topic_;
  double control_rate_hz_{200.0};
  double cmd_timeout_s_{0.05};
  double max_hold_time_s_{10.0};
  bool latch_estop_{true};

  // Joint list and limits
  std::vector<std::string> joint_names_;
  JointLimits default_limits_;
  std::unordered_map<std::string, JointLimits> limits_;

  // Pub/sub
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr raw_cmd_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr meas_state_sub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr safe_cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr reset_srv_;
  rclcpp::TimerBase::SharedPtr timer_;

  // State
  bool initialized_{false};
  SafetyMode mode_{SafetyMode::PASS_THROUGH};
  std::optional<std::string> estop_reason_{};

  std::optional<rclcpp::Time> last_raw_cmd_time_{};
  std::optional<rclcpp::Time> last_meas_time_{};
  rclcpp::Time hold_enter_time_{0, 0, RCL_ROS_TIME};

  sensor_msgs::msg::JointState last_raw_cmd_;
  sensor_msgs::msg::JointState last_meas_state_;
  std::optional<sensor_msgs::msg::JointState> last_safe_cmd_{};

  std::unordered_map<std::string, size_t> raw_cmd_index_;
  std::unordered_map<std::string, size_t> meas_index_;

  rclcpp::Time last_tick_time_{0, 0, RCL_ROS_TIME};
};

}  // namespace safety_filter

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<safety_filter::CommandSafetyFilter>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
