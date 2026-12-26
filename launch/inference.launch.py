"""Run PointPillars inference, RViz2, and the source MCAP together."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# Pass checkpoint:= and bag_path:= when launching on a new machine.
DEFAULT_CHECKPOINT = ""
DEFAULT_BAG = ""


def generate_launch_description():
    share = get_package_share_directory("3DLOD")
    rviz_config = os.path.join(share, "rviz", "pointpillars.rviz")

    checkpoint = LaunchConfiguration("checkpoint")
    bag_path = LaunchConfiguration("bag_path")
    threshold = LaunchConfiguration("score_threshold")

    inference = Node(
        package="3DLOD",
        executable="inference_node",
        name="lidar_detection_node",
        output="screen",
        parameters=[
            {
                "checkpoint": checkpoint,
                "input_topic": "/point_cloud_raw",
                "output_topic": "/pointpillars/detections",
                "score_threshold": ParameterValue(threshold, value_type=float),
                "use_sim_time": True,
            }
        ],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="pointpillars_rviz",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
    )
    bag_player = ExecuteProcess(
        cmd=[
            "ros2", "bag", "play", bag_path, "-r", "1","--clock",
            "--topics", "/point_cloud_raw", "/tf", "/tf_static",
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("checkpoint", default_value=DEFAULT_CHECKPOINT),
            DeclareLaunchArgument("bag_path", default_value=DEFAULT_BAG),
            DeclareLaunchArgument("score_threshold", default_value="0.002"),
            inference,
            rviz,
            TimerAction(period=3.0, actions=[bag_player]),
        ]
    )
