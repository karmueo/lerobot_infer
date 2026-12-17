from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from lerobot_infer.config import load_config as load_inference
from lerobot_control.config import load_config as load_control


def _launch(context):
    supplied = [arg.split(":=", 1)[0] for arg in context.argv if ":=" in arg]
    if set(supplied) - {"config", "control_config"} or len(set(supplied)) != len(supplied):
        raise ValueError("Only config:= and control_config:= are supported, once each")
    path = Path(LaunchConfiguration("config").perform(context)).expanduser().resolve()
    params = dict(load_inference(path), config_path=str(path))
    control = load_control(LaunchConfiguration("control_config").perform(context))
    if control["control_enabled"] and params["device"] == "cpu":
        raise ValueError("CPU inference is for prediction only")
    typed = {k: ParameterValue(v, value_type=str) if isinstance(v, str) else v for k, v in params.items()}
    return [
        LogInfo(msg=f"config={path} control={control}"),
        Node(package="lerobot_infer", executable="lerobot_infer", parameters=[typed], output="screen"),
        Node(package="lerobot_control", executable="lerobot_control", parameters=[control], output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config", description="Inference YAML"),
        DeclareLaunchArgument("control_config", description="Control YAML"),
        OpaqueFunction(function=_launch),
    ])
