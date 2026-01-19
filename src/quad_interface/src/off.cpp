#include <chrono>
#include <memory>
#include <string>

#include "rclcpp/rclcpp.hpp"

// Unitree
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

using unitree::robot::ChannelFactory;
using unitree::robot::b2::MotionSwitcherClient;

class MotionControllerOff : public rclcpp::Node
{
public:
  MotionControllerOff() : Node("motion_controller_off")
  {
    RCLCPP_INFO(get_logger(), "Start");
    nic_ = declare_parameter<std::string>("nic", "eno1");
    ChannelFactory::Instance()->Init(0, nic_.c_str());
    msc_ = std::make_unique<MotionSwitcherClient>();
    msc_->SetTimeout(10.0f);
    msc_->Init();

    RCLCPP_INFO(get_logger(), "Attempting to release motion controller...");

    while (rclcpp::ok() && motion_active()) {
      int32_t ret = msc_->ReleaseMode();
      if (ret == 0) {
        RCLCPP_INFO(get_logger(), "ReleaseMode succeeded.");
      } else {
        RCLCPP_WARN(get_logger(), "ReleaseMode failed (code %d). Retrying...", ret);
      }
      rclcpp::sleep_for(std::chrono::seconds(2));
    }

    RCLCPP_INFO(get_logger(), "Motion controller is OFF.");
    rclcpp::shutdown();
  }

private:
  bool motion_active()
  {
    std::string robotForm, motionName;
    int32_t ret = msc_->CheckMode(robotForm, motionName);
    if (ret != 0) {
      RCLCPP_WARN(get_logger(), "CheckMode failed (%d)", ret);
      return true;
    }
    return !motionName.empty();
  }

  std::string nic_;
//   MotionSwitcherClient msc_
  std::unique_ptr<MotionSwitcherClient> msc_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MotionControllerOff>());
  return 0;
}
