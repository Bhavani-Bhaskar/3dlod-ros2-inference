"""Run the two-class Pedestrian/Trees PointPillars node, RViz2, and an MCAP bag."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# Pass bag_path:=/absolute/path/to/your/rosbag_directory when launching.
DEFAULT_BAG = ""


def generate_launch_description():
    share = get_package_share_directory("3DLOD")
    rviz_config = os.path.join(share, "rviz", "hf_pointpillars_pedestrian_tree.rviz")

    bag_path = LaunchConfiguration("bag_path")
    input_topic = LaunchConfiguration("input_topic")
    checkpoint = LaunchConfiguration("checkpoint")
    pedestrian_threshold = LaunchConfiguration("pedestrian_threshold")
    tree_threshold = LaunchConfiguration("tree_threshold")
    playback_rate = LaunchConfiguration("playback_rate")
    start_delay = LaunchConfiguration("start_bag_delay")
    use_rviz = LaunchConfiguration("use_rviz")
    device = LaunchConfiguration("device")
    intensity_divisor = LaunchConfiguration("intensity_divisor")

    detector = Node(
        package="3DLOD",
        executable="hf_pointpillars_pedestrian_tree_node",
        name="hf_pointpillars_pedestrian_tree_node",
        output="screen",
        parameters=[
            {
                "input_topic": input_topic,
                "output_topic": "/hf_pointpillars/pedestrian_tree_detections",
                "checkpoint": checkpoint,
                "pedestrian_threshold": ParameterValue(
                    pedestrian_threshold, value_type=float
                ),
                "tree_threshold": ParameterValue(
                    tree_threshold, value_type=float
                ),
                "nms_iou_threshold": 0.01,
                "max_detections": 100,
                "device": device,
                "intensity_divisor": ParameterValue(
                    intensity_divisor, value_type=float
                ),
                "use_sim_time": True,
            }
        ],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="hf_pointpillars_pedestrian_tree_rviz",
        output="screen",
        arguments=["-d", rviz_config],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(use_rviz),
    )
    bag_player = ExecuteProcess(
        cmd=[
            "ros2", "bag", "play", bag_path,
            "-r", playback_rate,
            "--clock",
            "--topics", input_topic, "/tf", "/tf_static",
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("bag_path", default_value=DEFAULT_BAG),
            DeclareLaunchArgument("input_topic", default_value="/point_cloud_raw"),
            DeclareLaunchArgument("checkpoint", default_value=""),
            DeclareLaunchArgument("pedestrian_threshold", default_value="0.30"),
            DeclareLaunchArgument("tree_threshold", default_value="0.30"),
            DeclareLaunchArgument("device", default_value="auto"),
            DeclareLaunchArgument("intensity_divisor", default_value="255.0"),
            DeclareLaunchArgument("playback_rate", default_value="0.5"),
            DeclareLaunchArgument("start_bag_delay", default_value="8.0"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            SetEnvironmentVariable("OMP_NUM_THREADS", "4"),
            detector,
            rviz,
            TimerAction(period=start_delay, actions=[bag_player]),
        ]
    )
