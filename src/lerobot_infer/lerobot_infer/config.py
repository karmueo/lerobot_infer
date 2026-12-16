import math
from pathlib import Path

_ROOT = "/home/scl/work/lerobot"

# 旧版完整 ACT 配置没有这些字段，硬件和调度参数仍需逐项填写。
MODEL_DEFAULTS = {
    "dp_optimize": False,
    "dp_num_inference_steps": 50,
    "policy_type": "act",
    "action_space": "joint",
    "robot_tcp_calibration": "",
}

PARAMETERS = {
    **MODEL_DEFAULTS,
    "backend": "torch",
    "checkpoint_path": "",
    "export_path": "",
    "trt_precision": "fp32",
    "device": "cuda:0",
    "torch_precision": "fp32",
    "model_warmup_steps": 0,
    "cuda_keepalive": False,
    "profiling_enabled": False,
    "arm_action_source": "command",
    "gripper_motor_id": 1,
    "gripper_action_source": "unspecified",
    "action_offset_steps": 1,
    "execution_mode": "fifo",
    "prediction_steps": 50,
    "trajectory_fps": 30,
    "control_frequency": 30,
    "replan_steps": 5,
    "max_execution_steps": 21,
    "velocity_limit_mode": "per_joint",
    "worker_python": f"{_ROOT}/.venv/bin/python",
    "record_enabled": False,
    "record_dir": "outputs",
    "control_enabled": True,
    "arm_command_mode": "canfd",
    "velocity_scale": 0.25,
    "inference_timeout_s": 1.0,
    "model_startup_timeout_s": 120.0,
    "emergency_ack_timeout_s": 2.0,
}

JOINT_NAMES = tuple(f"joint{axis}" for axis in range(1, 8))
JOINT_COUNT = len(JOINT_NAMES)
STATE_DIMS = (JOINT_COUNT, JOINT_COUNT + 1)
IMAGE_KEY = "observation.images.right_wrist"
IMAGE_SHAPE = (3, 1080, 1920)
ACTION_STEPS = 10
PREFETCH_STEPS = ACTION_STEPS // 2
CHUNK_SIZE = 50
DP_ACTION_STEPS = 8
PERIOD = 1 / 30
FEEDBACK_AGE = 0.25
SYNC_SLOP_NS = 50_000_000
# RM75 limits from the FastUMI rm_75_kinematic.urdf.
POSITION_LIMITS = (3.1, 2.268, 3.1, 2.355, 3.1, 2.233, 6.28)
JOINT_SPEEDS = (3.14, 3.14, 3.92, 3.92, 3.92, 3.92, 3.92)


def expected_output_steps(params):
    """TensorRT exports return only the executable prefix of the ACT chunk."""
    return ACTION_STEPS if params["backend"] == "tensorrt" else params["prediction_steps"]


def checkpoint_dir(path: Path) -> Path:
    for candidate in (path, path / "pretrained_model", path / "last" / "pretrained_model"):
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
    raise FileNotFoundError(f"No LeRobot checkpoint found at {path}")


def load_config(path, *, prediction_only=False):
    """Load a complete, flat config without implicit hardware defaults."""
    import yaml

    path = Path(path).expanduser().resolve()
    try:
        loader = yaml.SafeLoader(path.read_text(encoding="utf-8"))
        try:
            root = loader.get_single_node()
            if not isinstance(root, yaml.MappingNode) or root.tag != "tag:yaml.org,2002:map":
                raise ValueError("Expected a single YAML mapping")
            params = {}
            for key, value in root.value:
                name = loader.construct_object(key)
                if not isinstance(name, str) or name not in PARAMETERS:
                    raise ValueError(f"Unknown parameter {name!r}")
                if name in params:
                    raise ValueError(f"Duplicate parameter {name}")
                item = loader.construct_object(value)
                expected = type(PARAMETERS[name])
                if expected is float and type(item) is int:
                    item = float(item)
                if type(item) is not expected:
                    raise ValueError(f"{name} must be {expected.__name__}")
                if expected is bool and value.value.lower() not in ("true", "false"):
                    raise ValueError(f"{name} must be true or false")
                params[name] = item
        finally:
            loader.dispose()
        params = {**MODEL_DEFAULTS, **params}
        missing = PARAMETERS.keys() - params.keys()
        if missing:
            raise ValueError(f"Missing parameters: {', '.join(sorted(missing))}")
        if prediction_only and params["control_enabled"]:
            raise ValueError("Prediction requires control_enabled: false")
        validate_execution(params)
        return params
    except (OSError, yaml.YAMLError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def validate_dp_options(optimize, steps, device, *, train_steps=100):
    if type(steps) is not int or not 1 <= steps <= train_steps:
        raise ValueError(f"dp_num_inference_steps must be an integer in [1, {train_steps}]")
    if optimize and not device.startswith("cuda"):
        raise ValueError("dp_optimize requires CUDA")


def validate_execution(params):
    if params["execution_mode"] not in ("fifo", "timestamp"):
        raise ValueError("Select execution_mode fifo/timestamp")
    if params["velocity_limit_mode"] not in ("per_joint", "uniform"):
        raise ValueError("Select velocity_limit_mode per_joint/uniform")
    policy = params["policy_type"]
    space = params["action_space"]
    if policy == "act" and space == "joint":
        if (params["arm_action_source"] != "command"
                or params["gripper_action_source"] not in ("unspecified", "command", "future_state")):
            raise ValueError("Expected joint commands and a known gripper label type")
        if params["prediction_steps"] != CHUNK_SIZE:
            raise ValueError("Expected 50 ACT predictions")
    elif policy == "diffusion" and space == "episode_start_tcp":
        validate_dp_options(params["dp_optimize"], params["dp_num_inference_steps"], params["device"])
        if params["backend"] != "torch":
            raise ValueError("TCP diffusion requires PyTorch")
        if params["prediction_steps"] != DP_ACTION_STEPS:
            raise ValueError(f"Expected {DP_ACTION_STEPS} executable TCP predictions")
        if not params["robot_tcp_calibration"].strip():
            raise ValueError("TCP requires robot_tcp_calibration")
        if any(params[k] != "future_state" for k in ("arm_action_source", "gripper_action_source")):
            raise ValueError("TCP and gripper labels must both use future_state")
    else:
        raise ValueError(f"Unsupported policy_type/action_space: {policy}/{space}")
    if params["action_offset_steps"] != 1:
        raise ValueError("Only next-frame targets are supported")
    if params["trajectory_fps"] != 30 or params["control_frequency"] != 30:
        raise ValueError("Only 30 Hz observations and control are supported")
    if not 1 <= params["replan_steps"] < params["max_execution_steps"] <= params["prediction_steps"]:
        raise ValueError("Expected 1 <= replan_steps < max_execution_steps <= prediction_steps")
    if params["model_warmup_steps"] < 0:
        raise ValueError("Warmup count must be nonnegative")
    if params["execution_mode"] == "timestamp" and params["backend"] != "torch":
        raise ValueError("Timestamp scheduling requires full PyTorch chunks")
    if params["gripper_motor_id"] not in (0, 1):
        raise ValueError("gripper_motor_id must be 1 (left) or 0 (right)")
    if params["arm_command_mode"] not in ("movej", "canfd"):
        raise ValueError("Select arm_command_mode movej/canfd")
    for key in ("velocity_scale", "inference_timeout_s", "emergency_ack_timeout_s", "model_startup_timeout_s"):
        if not math.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if params["velocity_scale"] > 1:
        raise ValueError("velocity_scale must be in (0, 1]")
    if params["backend"] not in ("torch", "tensorrt"):
        raise ValueError("Select backend torch/tensorrt")
    for key in ("trt_precision", "torch_precision"):
        if params[key] not in ("fp32", "fp16"):
            raise ValueError(f"{key} must be fp32 or fp16")
    device = params["device"]
    is_cuda = device == "cuda" or (device.startswith("cuda:") and device[5:].isdecimal())
    if not is_cuda and (device != "cpu" or params["control_enabled"] or params["backend"] != "torch"):
        raise ValueError("Select a CUDA device or use PyTorch CPU with control_enabled: false")
    if params["torch_precision"] == "fp16" and (not is_cuda or params["backend"] != "torch"):
        raise ValueError("torch_precision fp16 requires PyTorch on CUDA")
    model_key = "checkpoint_path" if params["backend"] == "torch" else "export_path"
    for key in ("worker_python", model_key, "record_dir"):
        if not params[key].strip():
            raise ValueError(f"{key} cannot be empty")
