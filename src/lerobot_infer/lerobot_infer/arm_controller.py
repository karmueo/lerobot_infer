"""校验 RM75 关节角，提供关节动作解析及离线模拟与控制共用的限速逻辑。"""

import math

from .config import JOINT_COUNT, JOINT_SPEEDS, PERIOD, POSITION_LIMITS, STATE_DIMS


def within_limits(joints):
    return len(joints) == len(POSITION_LIMITS) and all(
        abs(q) <= limit for q, limit in zip(joints, POSITION_LIMITS)
    )


def limit_command(previous, target, elapsed, speed_scale, mode):
    """Return the bounded command and the largest requested / allowed step ratio (at least 1)."""
    if not within_limits(previous) or not within_limits(target):
        raise ValueError("Joint position exceeds RM75 limits")
    if not (math.isfinite(elapsed) and elapsed > 0 and 0 < speed_scale <= 1):
        raise ValueError("Invalid control interval or velocity scale")
    limits = [speed * speed_scale * min(elapsed, PERIOD) for speed in JOINT_SPEEDS]
    delta = [q - p for p, q in zip(previous, target)]
    scale = max(1.0, max(abs(d) / v for d, v in zip(delta, limits)))
    if mode == "uniform":
        return [p + d / scale for p, d in zip(previous, delta)], scale
    if mode == "per_joint":
        return [p + max(-v, min(v, d)) for p, d, v in zip(previous, delta, limits)], scale
    raise ValueError("Unknown velocity limit mode")


class JointActionSpace:
    """Absolute RM75 joint targets with optional gripper opening."""

    def reset(self):
        """Joint observations are independent of the episode start."""

    def matches(self, capabilities):
        dim = capabilities.get("state_dim")
        return (dim in STATE_DIMS and capabilities.get("action_dim") == dim
                and capabilities.get("uses_gripper") is (dim == JOINT_COUNT + 1))

    def observation(self, measured):
        return {"positions": measured}

    def resolve(self, action, seed, *, previous=None):
        """返回绝对关节目标和空 TCP 位姿，直接预测的关节角无需逆解初值或上一目标。"""
        return action[:JOINT_COUNT], None
