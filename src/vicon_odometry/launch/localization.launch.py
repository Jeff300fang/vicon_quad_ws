from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python import get_package_share_directory
import os

def generate_launch_description():
    pkg_share = get_package_share_directory('vicon_odometry')
    robot_localization_file_path = os.path.join(pkg_share, 'config', 'ekf.yaml')
    return LaunchDescription([
        # Node(
        #     package='tf2_ros',
        #     executable='static_transform_publisher',
        #     name='static_odom_to_base_link',
        #     arguments=[
        #         '0', '0', '0',      # x y z
        #         '0', '0', '0',      # roll pitch yaw (radians)
        #         'odom',
        #         'base_link'
        #     ],
        #     output='screen'
        # ),
        # Node(
        #     package='robot_localization',
        #     executable='ekf_node',
        #     name='ekf_filter_node',
        #     parameters=[robot_localization_file_path],
        # ),
        Node(
            package='vicon_odometry',
            executable='publish_quad_odometry',
            name='publish_quad_odometry',
        ),
        Node(
            package='vicon_odometry',
            executable='publish_quad_pose',
            name='publish_quad_pose',
        ),
    ])