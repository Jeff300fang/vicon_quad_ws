import rclpy
from rclpy.node import Node

import socket
from struct import unpack
from math import radians
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf_transformations import quaternion_from_euler

class Vicon:
    def __init__(self,IP=None,PORT=None, timeout_s=0.001):
        if IP is None:
            IP = "0.0.0.0"
        if PORT is None:
            PORT = 51001
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((IP, PORT))
        self.sock.settimeout(timeout_s)
        
    def __del__(self):
        self.sock.close()

    def getViconUpdate(self):
        try:
            data, _ = self.sock.recvfrom(256)
        except socket.timeout:
            return None
        # raw data in mm, convert to m
        x = unpack('d',data[32:40])[0]/1000
        y = unpack('d',data[40:48])[0]/1000
        z = unpack('d',data[48:56])[0]/1000
        # euler angles,rad, rotation order: rx,ry,rz, using intermediate frame
        rx = unpack('d',data[56:64])[0]
        ry = unpack('d',data[64:72])[0]
        rz = unpack('d',data[72:80])[0]
        #print(x,y,z,degrees(rx),degrees(ry),degrees(rz))
        return (x,y,z,rx,ry,rz)

class PublishQuadPose(Node):
    def __init__(self):
        super().__init__('publish_quad_pose')
        self.vicon_pose_publisher = self.create_publisher(
            PoseWithCovarianceStamped,
            '/vicon_pose',
            10
        )
        self.vi = Vicon()
        self.create_timer(0.005, self.publish_vicon_data)
    
    def publish_vicon_data(self):
        upd = self.vi.getViconUpdate()
        if upd is None:
            return
        x, y, z, rx, ry, rz = upd
        quad_pose = PoseWithCovarianceStamped()
        quad_pose.header.stamp = self.get_clock().now().to_msg()
        quad_pose.header.frame_id = 'base_link'  # might be bad practice, better to use map?
        quad_pose.pose.pose.position.x = x
        quad_pose.pose.pose.position.y = y
        quad_pose.pose.pose.position.z = z
        # IMPORTANT: THESE ARE PROBABLY NOT IN RADIANS?
        rx_rad = radians(rx)
        ry_rad = radians(ry)
        rz_rad = radians(rz)
        qx, qy, qz, qw = quaternion_from_euler(rx_rad, ry_rad, rz_rad)

        quad_pose.pose.pose.orientation.x = qx
        quad_pose.pose.pose.orientation.y = qy
        quad_pose.pose.pose.orientation.z = qz
        quad_pose.pose.pose.orientation.w = qw

        self.vicon_pose_publisher.publish(quad_pose)


def main(args=None):
    rclpy.init(args=args)
    node = PublishQuadPose()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
