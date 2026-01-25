#!/usr/bin/env python3
"""
cmd_joint_command_array_repeater.py

ROS2 node:
  - Subscribes:   quad_msgs/JointCommandArray on /cmd_joints
  - Republishes:  quad_msgs/JointCommandArray on /cmd_joints_repeated
  - Behavior:
      * Stores the most recent JointCommandArray received.
      * Publishes the stored command at a fixed rate.
      * If the stored command is > 1.0s old (stale), STOP publishing (publish nothing).
"""

import time
from typing import Optional

import rclpy
from rclpy.node import Node

from quad_msgs.msg import JointCommandArray


class JointCommandArrayRepeater(Node):
    def __init__(self):
        super().__init__("cmd_joint_command_array_repeater")

        # Parameters
        self.in_topic = self.declare_parameter("in_topic", "/cmd_joints").value
        self.out_topic = self.declare_parameter("out_topic", "/cmd_joints_repeated").value
        self.publish_rate_hz = float(self.declare_parameter("publish_rate_hz", 200.0).value)
        self.stale_timeout_s = float(self.declare_parameter("stale_timeout_s", 1.0).value)

        # I/O
        self.sub = self.create_subscription(
            JointCommandArray, self.in_topic, self.on_cmd, 10
        )
        self.pub = self.create_publisher(JointCommandArray, self.out_topic, 10)

        # Cache
        self._last_msg: Optional[JointCommandArray] = None
        self._last_rx_time_s: Optional[float] = None

        # Publish timer
        period_s = 1.0 / max(1e-3, self.publish_rate_hz)
        self.timer = self.create_timer(period_s, self.tick)

        self.get_logger().info(
            f"Repeater started.\n"
            f"  in_topic={self.in_topic}\n"
            f"  out_topic={self.out_topic}\n"
            f"  publish_rate_hz={self.publish_rate_hz:.1f}\n"
            f"  stale_timeout_s={self.stale_timeout_s:.3f}\n"
            f"  policy: republish last message; if stale -> publish nothing"
        )

    def on_cmd(self, msg: JointCommandArray):
        self._last_msg = msg
        self._last_rx_time_s = time.time()

    def tick(self):
        if self._last_msg is None or self._last_rx_time_s is None:
            return

        age = time.time() - self._last_rx_time_s
        if age > self.stale_timeout_s:
            # stale -> stop publishing (publish nothing)
            return

        self.pub.publish(self._last_msg)


def main(args=None):
    rclpy.init(args=args)
    node = JointCommandArrayRepeater()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
