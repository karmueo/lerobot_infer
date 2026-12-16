from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from lerobot_infer.config import PARAMETERS, load_config


def _parameters(context):
    # Humble accepts undeclared arguments. Never silently ignore an old control override.
    supplied = [arg.split(":=", 1)[0] for arg in context.argv if ":=" in arg]
    extra = set(supplied) - {"config"}
    extra.update(context.launch_configurations.keys() & (PARAMETERS.keys() | {"experiment"}))
    if extra or supplied.count("config") > 1:
        raise ValueError(f"Only one config:=<yaml> is supported. Unexpected arguments: {sorted(extra or supplied)}")
    path = Path(LaunchConfiguration("config").perform(context)).expanduser().resolve()
    return dict(load_config(path), config_path=str(path))


def _launch(context):
    params = _parameters(context)
    model_key = "checkpoint_path" if params["backend"] == "torch" else "export_path"
    summary = " ".join(f"{k}={params[k]}" for k in (
        "config_path", "policy_type", "action_space", model_key, "control_enabled", "execution_mode", "replan_steps", "max_execution_steps",
    ))
    # Preserve strings that resemble YAML numbers or booleans.
    typed = {k: ParameterValue(v, value_type=str) if isinstance(v, str) else v for k, v in params.items()}
    return [
        LogInfo(msg=summary),
        Node(package="lerobot_infer", executable="lerobot_infer", parameters=[typed], output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("config", description="Path to a complete lerobot_infer YAML configuration"),
        OpaqueFunction(function=_launch),
    ])
