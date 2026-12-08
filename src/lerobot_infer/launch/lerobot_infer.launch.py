from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from lerobot_infer.config import PARAMETERS


def generate_launch_description():
    arguments = [
        DeclareLaunchArgument(name, default_value=str(value).lower() if isinstance(value, bool) else str(value))
        for name, value in PARAMETERS.items()
    ]
    parameters = {
        name: ParameterValue(LaunchConfiguration(name), value_type=type(value))
        for name, value in PARAMETERS.items()
    }
    return LaunchDescription([
        *arguments,
        Node(package="lerobot_infer", executable="lerobot_infer", parameters=[parameters], output="screen"),
    ])
