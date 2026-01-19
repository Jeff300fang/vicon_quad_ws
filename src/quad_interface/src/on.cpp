#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"

// Unitree
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

using unitree::robot::ChannelFactory;
using unitree::robot::b2::MotionSwitcherClient;

class MotionControllerOn : public rclcpp::Node
{
public:
  MotionControllerOn() : Node("motion_controller_on")
  {
    RCLCPP_INFO(get_logger(), "Start");

    nic_ = declare_parameter<std::string>("nic", "eno1");

    // Primary desired mode (you can set this via ROS param)
    // Recommended defaults to try for “sport” on many stacks: "ai_sport"
    mode_ = declare_parameter<std::string>("mode", "ai_sport");

    // Optional: how long we keep retrying
    retry_seconds_ = declare_parameter<int>("retry_seconds", 20);

    // Init DDS channels before using clients
    ChannelFactory::Instance()->Init(0, nic_.c_str());

    msc_ = std::make_unique<MotionSwitcherClient>();
    msc_->SetTimeout(10.0f);
    msc_->Init();

    // Try a shortlist of likely aliases.
    // Put the user-requested mode first.
    std::vector<std::string> candidates = {
      mode_,
      "ai_sport",
      "sport",
      "sport_mode",
      "AI_SPORT",
      "SPORT"
    };

    // Deduplicate while preserving order
    {
      std::vector<std::string> unique;
      for (const auto &m : candidates) {
        bool seen = false;
        for (const auto &u : unique) {
          if (u == m) { seen = true; break; }
        }
        if (!seen && !m.empty()) unique.push_back(m);
      }
      candidates.swap(unique);
    }

    RCLCPP_INFO(get_logger(), "Attempting to select SPORT(high-level) mode. nic=%s", nic_.c_str());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(retry_seconds_);

    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline)
    {
      // If we’re already in some motion mode, print it
      std::string robotForm, motionName;
      int32_t chk = msc_->CheckMode(robotForm, motionName);
      if (chk == 0) {
        RCLCPP_INFO(get_logger(), "Current mode: robotForm='%s' motionName='%s'",
                    robotForm.c_str(), motionName.c_str());
        // If already looks like sport, we’re done
        if (contains_sport(motionName)) {
          RCLCPP_INFO(get_logger(), "Already in sport-like mode ('%s'). Done.", motionName.c_str());
          rclcpp::shutdown();
          return;
        }
      } else {
        RCLCPP_WARN(get_logger(), "CheckMode failed (code %d). Will still try SelectMode...", chk);
      }

      bool switched = false;
      for (const auto &m : candidates)
      {
        RCLCPP_INFO(get_logger(), "Trying SelectMode('%s')...", m.c_str());
        int32_t ret = msc_->SelectMode(m);
        if (ret == 0) {
          RCLCPP_INFO(get_logger(), "SelectMode('%s') succeeded.", m.c_str());
          switched = true;
          break;
        } else {
          RCLCPP_WARN(get_logger(), "SelectMode('%s') failed (code %d).", m.c_str(), ret);
        }
      }

      // Re-check after switching attempt
      rclcpp::sleep_for(std::chrono::seconds(2));

      std::string robotForm2, motionName2;
      int32_t chk2 = msc_->CheckMode(robotForm2, motionName2);
      if (chk2 == 0) {
        RCLCPP_INFO(get_logger(), "After attempt: robotForm='%s' motionName='%s'",
                    robotForm2.c_str(), motionName2.c_str());
        if (contains_sport(motionName2)) {
          RCLCPP_INFO(get_logger(), "Sport-like mode active ('%s'). Done.", motionName2.c_str());
          rclcpp::shutdown();
          return;
        }
      } else {
        RCLCPP_WARN(get_logger(), "CheckMode failed after SelectMode (code %d). Retrying...", chk2);
      }

      if (!switched) {
        RCLCPP_WARN(get_logger(), "None of the candidate modes succeeded this round. Retrying...");
      }
    }

    RCLCPP_ERROR(get_logger(),
                 "Failed to enter sport-like mode within %d seconds. "
                 "Tip: print the exact motionName via CheckMode and use that as 'mode' param.",
                 retry_seconds_);

    rclcpp::shutdown();
  }

private:
  static bool contains_sport(const std::string &motionName)
  {
    // simple case-insensitive contains
    auto lower = motionName;
    for (auto &c : lower) c = static_cast<char>(::tolower(c));
    return (lower.find("sport") != std::string::npos);
  }

  std::string nic_;
  std::string mode_;
  int retry_seconds_{20};
  std::unique_ptr<MotionSwitcherClient> msc_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MotionControllerOn>());
  return 0;
}
