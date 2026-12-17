"""Read-only hardware settings, independent of the model checkpoint."""

import math

from lerobot_infer.config import load_yaml

PARAMETERS = {
    "control_enabled": False,
    "arm_command_mode": "canfd",
    "velocity_limit_mode": "uniform",
    "velocity_scale": 0.25,
    "emergency_ack_timeout_s": 2.0,
    "prediction_timeout_s": 0.25,
}


def validate(params):
    if params["arm_command_mode"] not in ("movej", "canfd"):
        raise ValueError("Select arm_command_mode movej/canfd")
    if params["velocity_limit_mode"] not in ("per_joint", "uniform"):
        raise ValueError("Select velocity_limit_mode per_joint/uniform")
    if not 0 < params["velocity_scale"] <= 1:
        raise ValueError("velocity_scale must be in (0, 1]")
    for key in ("emergency_ack_timeout_s", "prediction_timeout_s"):
        if not math.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")


def load_config(path):
    return load_yaml(path, PARAMETERS, {}, validate)
