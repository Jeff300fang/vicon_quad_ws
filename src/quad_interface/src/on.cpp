#include <memory>
#include <string>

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
    nic_  = declare_parameter<std::string>("nic", "eno1");

    // In your SDK: SelectMode(nameOrAlias). Examples might accept "sport_mode", "ai_sport", etc.
    mode_ = declare_parameter<std::string>("mode", "sport_mode");

    // IMPORTANT: init channels before constructing/using MotionSwitcherClient
    ChannelFactory::Instance()->Init(0, nic_.c_str());

    msc_ = std::make_unique<MotionSwitcherClient>();
    msc_->SetTimeout(10.0f);
    msc_->Init();

    RCLCPP_INFO(get_logger(), "Selecting motion mode: %s", mode_.c_str());

    int32_t ret = msc_->SelectMode(mode_);
    if (ret == 0) {
      RCLCPP_INFO(get_logger(), "SelectMode succeeded.");
    } else {
      RCLCPP_ERROR(get_logger(), "SelectMode failed (code %d).", ret);
    }

    rclcpp::shutdown();
  }

private:
  std::string nic_;
  std::string mode_;
  std::unique_ptr<MotionSwitcherClient> msc_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<MotionControllerOn>());
  return 0;
}
