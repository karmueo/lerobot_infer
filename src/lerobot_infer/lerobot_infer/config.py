from pathlib import Path

_RUN = "act_rm75b_joints_20261207_144605_597387410"
_ROOT = "/home/scl/work/lerobot"

PARAMETERS = {
    "backend": "torch",
    "checkpoint_path": f"{_ROOT}/outputs/train/{_RUN}/checkpoints",
    "export_path": f"{_ROOT}/outputs/export/{_RUN}/030000",
    "trt_precision": "fp32",
    "device": "cuda:0",
    "worker_python": f"{_ROOT}/.venv/bin/python",
    "control_enabled": True,
    "velocity_scale": 0.25,
    "inference_timeout_s": 1.0,
    "model_startup_timeout_s": 120.0,
    "emergency_ack_timeout_s": 2.0,
}

JOINT_NAMES = tuple(f"joint{axis}" for axis in range(1, 8))
IMAGE_KEY = "observation.images.right_wrist"
IMAGE_SHAPE = (3, 1080, 1920)
ACTION_STEPS = 10
CHUNK_SIZE = 50
PERIOD = 1 / 30
FEEDBACK_AGE = 0.25
SYNC_SLOP_NS = 50_000_000
# RM75 limits from the FastUMI rm_75_kinematic.urdf.
POSITION_LIMITS = (3.1, 2.268, 3.1, 2.355, 3.1, 2.233, 6.28)
JOINT_SPEEDS = (3.14, 3.14, 3.92, 3.92, 3.92, 3.92, 3.92)


def checkpoint_dir(path: Path) -> Path:
    for candidate in (path, path / "pretrained_model", path / "last" / "pretrained_model"):
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
    raise FileNotFoundError(f"No ACT checkpoint found at {path}")
