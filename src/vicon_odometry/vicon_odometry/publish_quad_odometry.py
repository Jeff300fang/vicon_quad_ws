#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry


def quat_to_rotmat(qw, qx, qy, qz):
    # Returns R (world <- body) assuming quaternion is (w,x,y,z)
    # Standard Hamilton convention
    ww, xx, yy, zz = qw*qw, qx*qx, qy*qy, qz*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz
    xy, xz = qx*qy, qx*qz
    yz = qy*qz

    R = np.array([
        [ww + xx - yy - zz, 2*(xy - wz),       2*(xz + wy)],
        [2*(xy + wz),       ww - xx + yy - zz, 2*(yz - wx)],
        [2*(xz - wy),       2*(yz + wx),       ww - xx - yy + zz]
    ], dtype=np.float64)
    return R


def quat_normalize(q):
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conjugate(q):
    # q = [w,x,y,z]
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1, q2):
    # Hamilton product, both [w,x,y,z]
    w1,x1,y1,z1 = q1
    w2,x2,y2,z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2
    ], dtype=np.float64)


def quat_to_axis_angle(q):
    # q assumed unit, returns axis (3,) and angle (rad) with angle in [0, pi]
    q = quat_normalize(q)
    w = np.clip(q[0], -1.0, 1.0)
    angle = 2.0 * math.acos(w)
    s = math.sqrt(max(0.0, 1.0 - w*w))
    if s < 1e-8 or angle < 1e-8:
        return np.array([1.0, 0.0, 0.0], dtype=np.float64), 0.0
    axis = q[1:] / s
    # Wrap angle to <= pi (shortest rotation)
    if angle > math.pi:
        angle = 2.0*math.pi - angle
        axis = -axis
    return axis, angle


class ViconPoseToOdom(Node):
    def __init__(self):
        super().__init__('vicon_pose_to_odom')

        # Parameters
        self.declare_parameter('pose_topic', '/vicon_pose')
        self.declare_parameter('odom_topic', '/vicon/odom')
        self.declare_parameter('frame_id', 'map')         # world frame
        self.declare_parameter('child_frame_id', 'base_link')  # robot base frame
        self.declare_parameter('twist_in_child_frame', False)   # match mujoco
        self.declare_parameter('lpf_alpha', 0.05)           # 0=no smoothing, 1=heavy smoothing (simple EMA)

        pose_topic = self.get_parameter('pose_topic').get_parameter_value().string_value
        odom_topic = self.get_parameter('odom_topic').get_parameter_value().string_value

        self.frame_id = self.get_parameter('frame_id').get_parameter_value().string_value
        self.child_frame_id = self.get_parameter('child_frame_id').get_parameter_value().string_value
        self.twist_in_child = self.get_parameter('twist_in_child_frame').get_parameter_value().bool_value
        self.alpha = float(self.get_parameter('lpf_alpha').get_parameter_value().double_value)

        self.sub = self.create_subscription(PoseStamped, pose_topic, self.cb_pose, 50)
        self.pub = self.create_publisher(Odometry, odom_topic, 50)

        # State for differentiation
        self.prev_t = None
        self.prev_p = None  # np.array(3,)
        self.prev_q = None  # np.array(4,) [w,x,y,z]

        # Filter state
        self.filt_v = np.zeros(3, dtype=np.float64)
        self.filt_w = np.zeros(3, dtype=np.float64)

        self.get_logger().info(
            f"Subscribing: {pose_topic} (PoseStamped) -> Publishing: {odom_topic} (Odometry)\n"
            f"frame_id={self.frame_id}, child_frame_id={self.child_frame_id}, twist_in_child_frame={self.twist_in_child}, lpf_alpha={self.alpha}"
        )

    def cb_pose(self, msg: PoseStamped):
        # Extract time
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

        # Extract position
        p = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ], dtype=np.float64)

        # Extract quaternion (ROS uses x,y,z,w)
        q = np.array([
            msg.pose.orientation.w,
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z
        ], dtype=np.float64)
        q = quat_normalize(q)

        # If we have no previous sample, publish pose with zero twist
        if self.prev_t is None:
            self.prev_t = t
            self.prev_p = p
            self.prev_q = q
            self.publish_odom(msg, v_out=np.zeros(3), w_out=np.zeros(3))
            return

        dt = t - self.prev_t
        # Guard against bad timestamps / repeats
        if dt <= 1e-6:
            # Still publish pose, keep previous twist
            self.publish_odom(msg, v_out=self.filt_v.copy(), w_out=self.filt_w.copy())
            return

        # --- Linear velocity (world) via backward difference ---
        v_world = (p - self.prev_p) / dt

        # --- Angular velocity (body) from relative quaternion ---
        # Enforce quaternion continuity (avoid sign flips)
        if np.dot(q, self.prev_q) < 0.0:
            q = -q

        # q_delta = q_prev^{-1} * q_curr
        q_delta = quat_multiply(quat_conjugate(self.prev_q), q)
        q_delta = quat_normalize(q_delta)

        axis, angle = quat_to_axis_angle(q_delta)
        # Body-frame angular velocity approximately axis*angle/dt
        w_body = axis * (angle / dt)

        # Rotation matrix world <- body from current orientation
        R_wb = quat_to_rotmat(q[0], q[1], q[2], q[3])

        if self.twist_in_child:
            # Twist expressed in child/base frame:
            v_body = R_wb.T @ v_world
            v_out = v_body
            w_out = w_body
        else:
            # Twist expressed in world frame:
            v_out = v_world
            w_out = R_wb @ w_body

        # --- Simple low-pass filter (EMA) ---
        a = np.clip(self.alpha, 0.0, 1.0)
        self.filt_v = (1.0 - a) * self.filt_v + a * v_out
        self.filt_w = (1.0 - a) * self.filt_w + a * w_out

        # Publish odometry
        self.publish_odom(msg, v_out=self.filt_v.copy(), w_out=self.filt_w.copy())

        # Update state
        self.prev_t = t
        self.prev_p = p
        self.prev_q = q

    def publish_odom(self, pose_msg: PoseStamped, v_out: np.ndarray, w_out: np.ndarray):
        odom = Odometry()
        odom.header.stamp = pose_msg.header.stamp
        odom.header.frame_id = self.frame_id
        odom.child_frame_id = self.child_frame_id

        # Pose copied through (world frame)
        odom.pose.pose = pose_msg.pose

        # Twist (either in child or world depending on param)
        odom.twist.twist.linear.x = float(v_out[0])
        odom.twist.twist.linear.y = float(v_out[1])
        odom.twist.twist.linear.z = float(v_out[2])
        odom.twist.twist.angular.x = float(w_out[0])
        odom.twist.twist.angular.y = float(w_out[1])
        odom.twist.twist.angular.z = float(w_out[2])

        # (Optional) You can fill covariances here if you know them.
        self.pub.publish(odom)


def main(args=None):
    rclpy.init(args=args)
    node = ViconPoseToOdom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()