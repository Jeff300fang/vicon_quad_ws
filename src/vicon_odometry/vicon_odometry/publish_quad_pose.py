import rclpy
from rclpy.node import Node

import socket
from struct import unpack
import math

from geometry_msgs.msg import PoseStamped


def quaternion_from_euler(roll: float, pitch: float, yaw: float):
    """
    Convert Euler angles (roll, pitch, yaw) in radians to quaternion (x, y, z, w).
    Convention: intrinsic rotations about X (roll), then Y (pitch), then Z (yaw).
    This matches the common ROS tf convention used by tf_transformations.
    """
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return (qx, qy, qz, qw)


class Vicon:
    def __init__(self, IP=None, PORT=None, timeout_s=0.001):
        if IP is None:
            IP = "0.0.0.0"
        if PORT is None:
            PORT = 51001
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((IP, PORT))
        self.sock.settimeout(timeout_s)

    def __del__(self):
        try:
            self.sock.close()
        except Exception:
            pass

    def getViconUpdate(self):
        try:
            data, _ = self.sock.recvfrom(256)
        except socket.timeout:
            return None

        # raw data in mm, convert to m
        raw_name = data[8:32]
        itemName = raw_name.decode("ascii", errors="ignore").strip("\x00").strip()
        if itemName != "jeffrey_quad_1":
            return None

        x = unpack("d", data[32:40])[0] / 1000.0
        y = unpack("d", data[40:48])[0] / 1000.0
        z = unpack("d", data[48:56])[0] / 1000.0

        # euler angles, rad, rotation order: rx,ry,rz (as provided by your Vicon stream)
        rx = unpack("d", data[56:64])[0]
        ry = unpack("d", data[64:72])[0]
        rz = unpack("d", data[72:80])[0]

        return (x, y, z, rx, ry, rz)


class PublishQuadPose(Node):
    def __init__(self):
        super().__init__("publish_quad_pose")
        self.vicon_pose_publisher = self.create_publisher(PoseStamped, "/vicon_pose", 10)
        self.vi = Vicon()
        self.create_timer(0.005, self.publish_vicon_data)

    def publish_vicon_data(self):
        upd = self.vi.getViconUpdate()
        if upd is None:
            return

        x, y, z, rx, ry, rz = upd

        quad_pose = PoseStamped()
        quad_pose.header.stamp = self.get_clock().now().to_msg()

        # Usually, PoseStamped should be in a fixed/world frame (e.g., "map" or "vicon").
        # "base_link" is typically the moving robot frame. Adjust if needed.
        quad_pose.header.frame_id = "map"

        quad_pose.pose.position.x = x
        quad_pose.pose.position.y = y
        quad_pose.pose.position.z = z

        qx, qy, qz, qw = quaternion_from_euler(rx, ry, rz)
        quad_pose.pose.orientation.x = qx
        quad_pose.pose.orientation.y = qy
        quad_pose.pose.orientation.z = qz
        quad_pose.pose.orientation.w = qw

        self.vicon_pose_publisher.publish(quad_pose)


def main(args=None):
    rclpy.init(args=args)
    node = PublishQuadPose()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
