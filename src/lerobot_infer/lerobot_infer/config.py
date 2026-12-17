"""读取并校验推理配置，提供模型参数和观测同步常量。"""

import math
from pathlib import Path

# 旧版完整 ACT 配置没有这些字段，调度参数仍需逐项填写。
MODEL_DEFAULTS = {
    "image_topic": "/usb_camera/image_raw/compressed",  # 兼容旧版单相机配置。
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
    "worker_python": "/opt/infer/bin/python",
    "record_enabled": False,
    "record_dir": "outputs",
    "inference_timeout_s": 1.0,
    "model_startup_timeout_s": 120.0,
}

# 推理 YAML 路径与 ROS 参数名的对应关系。
CONFIG_PATHS = {
    "policy_type": "policy.type",
    "action_space": "policy.action_space",
    "dp_optimize": "policy.diffusion.optimize",
    "dp_num_inference_steps": "policy.diffusion.num_inference_steps",
    "backend": "model.backend",
    "checkpoint_path": "model.torch.checkpoint_path",
    "torch_precision": "model.torch.precision",
    "export_path": "model.tensorrt.export_path",
    "trt_precision": "model.tensorrt.precision",
    "worker_python": "runtime.worker_python",
    "device": "runtime.device",
    "model_warmup_steps": "runtime.warmup_steps",
    "cuda_keepalive": "runtime.cuda_keepalive",
    "image_topic": "observation.image_topic",
    "robot_tcp_calibration": "observation.robot_tcp_calibration",
    "gripper_motor_id": "observation.gripper_motor_id",
    "arm_action_source": "action.arm_source",
    "gripper_action_source": "action.gripper_source",
    "action_offset_steps": "action.offset_steps",
    "execution_mode": "execution.mode",
    "prediction_steps": "execution.prediction_steps",
    "trajectory_fps": "execution.trajectory_fps",
    "control_frequency": "execution.control_frequency",
    "replan_steps": "execution.replan_steps",
    "max_execution_steps": "execution.max_execution_steps",
    "inference_timeout_s": "timeout.inference_s",
    "model_startup_timeout_s": "timeout.model_startup_s",
    "record_enabled": "diagnostics.recording.enabled",
    "record_dir": "diagnostics.recording.directory",
    "profiling_enabled": "diagnostics.profiling.enabled",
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


def load_config(path):
    """读取分层推理配置，返回 ROS 参数字典，配置无效时抛出 ValueError。"""
    defaults = {name: MODEL_DEFAULTS[name] for name in (
        "dp_optimize", "dp_num_inference_steps", "robot_tcp_calibration",
    )}
    return load_yaml(path, PARAMETERS, defaults, validate_execution, paths=CONFIG_PATHS)


def _read_mapping(loader, node, schema, parameters, params, prefix=""):
    """按字段树递归读取 YAML 节点，将校验后的值写入 params，错误时报告完整路径。"""
    import yaml

    if not isinstance(node, yaml.MappingNode) or node.tag != "tag:yaml.org,2002:map":
        raise ValueError(f"{prefix or 'YAML root'} must be a mapping")
    seen = set()
    for key, value in node.value:
        name = loader.construct_object(key)
        field = f"{prefix}.{name}" if prefix else str(name)
        if not isinstance(name, str) or name not in schema:
            raise ValueError(f"Unknown parameter {field}")
        if name in seen:
            raise ValueError(f"Duplicate parameter {field}")
        seen.add(name)
        target = schema[name]
        if isinstance(target, dict):
            _read_mapping(loader, value, target, parameters, params, field)
            continue

        expected = type(parameters[target])
        item = loader.construct_object(value)
        if expected is float and type(item) is int:
            item = float(item)
        if type(item) is not expected:
            raise ValueError(f"{field} must be {expected.__name__}")
        if expected is bool and value.value.lower() not in ("true", "false"):
            raise ValueError(f"{field} must be true or false")
        params[target] = item


def load_yaml(path, parameters, defaults, validate, *, paths=None):
    """按可选字段路径读取配置，补齐默认值并校验，返回扁平字典或抛出 ValueError。"""
    import yaml

    # 未指定路径时，控制配置和历史离线分析仍按顶层参数名读取。
    if paths is None:
        paths = {name: name for name in parameters}
    schema = {}
    for name, field in paths.items():
        *groups, leaf = field.split(".")
        branch = schema
        for group in groups:
            branch = branch.setdefault(group, {})
        branch[leaf] = name

    path = Path(path).expanduser().resolve()
    try:
        loader = yaml.SafeLoader(path.read_text(encoding="utf-8"))
        try:
            params = dict(defaults)
            _read_mapping(loader, loader.get_single_node(), schema, parameters, params)
        finally:
            loader.dispose()
        missing = sorted(paths[name] for name in parameters.keys() - params.keys())
        if missing:
            raise ValueError(f"Missing parameters: {', '.join(missing)}")
        validate(params)
        return params
    except (OSError, yaml.YAMLError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def validate_dp_options(optimize, steps, device, *, train_steps=100):
    """根据训练步数和设备检查扩散策略选项，不满足约束时抛出 ValueError。"""
    if type(steps) is not int or not 1 <= steps <= train_steps:
        raise ValueError(f"policy.diffusion.num_inference_steps (dp_num_inference_steps) must be an integer in [1, {train_steps}]")
    if optimize and not device.startswith("cuda"):
        raise ValueError("policy.diffusion.optimize requires CUDA on runtime.device")


def validate_execution(params):
    """检查扁平参数中的策略、调度和设备约束，无效时抛出 ValueError。"""
    if params["execution_mode"] not in ("fifo", "timestamp"):
        raise ValueError("execution.mode must be fifo or timestamp")
    policy = params["policy_type"]
    space = params["action_space"]
    if policy == "act" and space == "joint":
        if (params["arm_action_source"] != "command"
                or params["gripper_action_source"] not in ("unspecified", "command", "future_state")):
            raise ValueError("ACT requires action.arm_source=command and a valid action.gripper_source")
        if params["prediction_steps"] != CHUNK_SIZE:
            raise ValueError("execution.prediction_steps must be 50 for ACT")
    elif policy == "diffusion" and space == "episode_start_tcp":
        validate_dp_options(params["dp_optimize"], params["dp_num_inference_steps"], params["device"])
        if params["backend"] != "torch":
            raise ValueError("TCP diffusion requires model.backend=torch")
        if params["prediction_steps"] != DP_ACTION_STEPS:
            raise ValueError(f"execution.prediction_steps must be {DP_ACTION_STEPS} for TCP")
        if not params["robot_tcp_calibration"].strip():
            raise ValueError("TCP requires observation.robot_tcp_calibration")
        if any(params[k] != "future_state" for k in ("arm_action_source", "gripper_action_source")):
            raise ValueError("action.arm_source and action.gripper_source must both be future_state for TCP")
    else:
        raise ValueError(f"Unsupported policy.type/policy.action_space: {policy}/{space}")
    if params["action_offset_steps"] != 1:
        raise ValueError("action.offset_steps must be 1")
    if params["trajectory_fps"] != 30 or params["control_frequency"] != 30:
        raise ValueError("execution.trajectory_fps and execution.control_frequency must be 30")
    if not 1 <= params["replan_steps"] < params["max_execution_steps"] <= params["prediction_steps"]:
        raise ValueError(
            "Expected 1 <= execution.replan_steps < execution.max_execution_steps <= execution.prediction_steps"
        )
    if params["model_warmup_steps"] < 0:
        raise ValueError("runtime.warmup_steps must be nonnegative")
    if params["execution_mode"] == "timestamp" and params["backend"] != "torch":
        raise ValueError("execution.mode=timestamp requires model.backend=torch")
    if params["gripper_motor_id"] not in (0, 1):
        raise ValueError("observation.gripper_motor_id must be 1 (left) or 0 (right)")
    for key in ("inference_timeout_s", "model_startup_timeout_s"):
        if not math.isfinite(params[key]) or params[key] <= 0:
            raise ValueError(f"{CONFIG_PATHS[key]} must be finite and positive")
    if params["backend"] not in ("torch", "tensorrt"):
        raise ValueError("model.backend must be torch or tensorrt")
    for key in ("trt_precision", "torch_precision"):
        if params[key] not in ("fp32", "fp16"):
            raise ValueError(f"{CONFIG_PATHS[key]} must be fp32 or fp16")
    device = params["device"]
    is_cuda = device == "cuda" or (device.startswith("cuda:") and device[5:].isdecimal())
    if not is_cuda and (device != "cpu" or params["backend"] != "torch"):
        raise ValueError("runtime.device must be CUDA or cpu with model.backend=torch")
    if params["torch_precision"] == "fp16" and (not is_cuda or params["backend"] != "torch"):
        raise ValueError("model.torch.precision=fp16 requires PyTorch on CUDA")
    model_key = "checkpoint_path" if params["backend"] == "torch" else "export_path"
    for key in ("worker_python", model_key, "record_dir", "image_topic"):
        if not params[key].strip():
            raise ValueError(f"{CONFIG_PATHS[key]} cannot be empty")
