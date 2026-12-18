"""RM75B 抓取中心位姿变换和逆解校验，基座系下距离用米、角度用弧度。"""

import math
from pathlib import Path

import numpy as np
import yaml

from .arm_controller import within_limits


def check_joint_jump(joints, reference):
    """检查逆解相对参考关节角的逐轴变化，任一轴超过 0.15 rad 时拒绝。"""
    if np.max(np.abs(np.subtract(joints, reference))) > 0.15:
        raise ValueError("RM75B IK exceeds 0.15 rad jump limit")


def _matrix(q):
    """SDK quaternion order is wxyz. Reject invalid feedback before normalizing."""
    norm = np.linalg.norm(q)
    if not math.isfinite(norm) or abs(norm - 1) > 1e-4:
        raise ValueError("Invalid RM75 FK quaternion")
    w, x, y, z = np.asarray(q) / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _quaternion(r):
    """Use the largest quaternion component to avoid division by zero near pi."""
    a, b, c = np.diag(r)
    x, y, z = r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]
    xy, xz, yz = r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[1, 2] + r[2, 1]
    outer = np.array(
        [
            [1 + a + b + c, x, y, z],
            [x, 1 + a - b - c, xy, xz],
            [y, xy, 1 - a + b - c, yz],
            [z, xz, yz, 1 - a - b + c],
        ]
    )
    q = outer[np.argmax(outer.diagonal())]
    return (-q if q[0] < 0 else q) / np.linalg.norm(q)


def _rotvec(r):
    q = _quaternion(r)
    sine = np.linalg.norm(q[1:])
    return q[1:] * (2 * math.atan2(sine, q[0]) / sine if sine else 2.0)


def _rotation(vector):
    angle = np.linalg.norm(vector)
    if not math.isfinite(angle):
        raise ValueError("Invalid TCP rotation vector")
    if not angle:
        return np.eye(3)
    return _matrix([math.cos(angle / 2), *(np.asarray(vector) * (math.sin(angle / 2) / angle))])


def _transform(xyz, rotation):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, xyz
    if not np.isfinite(pose).all():
        raise ValueError("Non-finite TCP pose")
    return pose


def pose_xyzw(pose):
    w, x, y, z = _quaternion(pose[:3, :3])
    return [*pose[:3, 3].tolist(), float(x), float(y), float(z), float(w)]


def interpolate_tcp(left, right, fraction):
    # SO(3) 最短弧插值。直接插值旋转向量会在跨越 ±π 时绕远路。
    r = _rotation(left[3:6])
    delta = _rotvec(r.T @ _rotation(right[3:6]))
    action = [a + fraction * (b - a) for a, b in zip(left, right)]
    action[3:6] = _rotvec(r @ _rotation(fraction * delta)).tolist()
    return action


def load_tool(path):
    data = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    if isinstance(data, dict) and set(data) == {"T_end_tcp"}:
        matrix = data["T_end_tcp"]
    elif (
        isinstance(data, dict)
        and data.get("schema_version") == 1
        and data.get("kind") == "handumi_robot_tcp_calibration"
        and data.get("robot") == "rm75b"
        and data.get("verified") is True
    ):
        try:
            arm = data["calibration"]["arms"]["right"]
            if arm["ee_link"] != "Link7":
                raise ValueError("TCP calibration must use Link7")
            matrix = arm["ee_to_tcp"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Missing right Link7 TCP calibration: {path}") from exc
    else:
        raise ValueError(f"Invalid RM75B TCP calibration: {path}")
    tool = np.asarray(matrix, dtype=float)
    if (
        tool.shape != (4, 4)
        or not np.isfinite(tool).all()
        or not np.allclose(tool[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
        or not np.allclose(tool[:3, :3].T @ tool[:3, :3], np.eye(3), atol=1e-6, rtol=0)
        or np.linalg.det(tool[:3, :3]) <= 0
    ):
        raise ValueError(f"Expected a rigid Link7-to-TCP transform: {path}")
    return tool


class RM75Kinematics:
    """Offline SDK only. No connection to the controller."""

    def __init__(self):
        from Robotic_Arm.rm_robot_interface import Algo, rm_force_type_e, rm_robot_arm_model_e

        self.sdk = Algo(rm_robot_arm_model_e.RM_MODEL_RM_75_E, rm_force_type_e.RM_MODEL_RM_B_E)
        self.sdk.rm_algo_set_redundant_parameter_traversal_mode(False)

    def forward(self, joints):
        pose = self.sdk.rm_algo_forward_kinematics(np.degrees(joints).tolist(), 0)
        return _transform(pose[:3], _matrix(pose[3:]))

    def inverse(self, flange, seed):
        from Robotic_Arm.rm_robot_interface import rm_inverse_kinematics_params_t

        goal = [*flange[:3, 3], *_quaternion(flange[:3, :3])]
        params = rm_inverse_kinematics_params_t(np.degrees(seed).tolist(), goal, 0)
        code, joints = self.sdk.rm_algo_inverse_kinematics(params)
        if code:
            raise ValueError(f"RM75B inverse kinematics failed ({code})")
        return np.radians(joints).tolist()


class EpisodeStartTCPActionSpace:
    def __init__(self, calibration, solver=None):
        self.tool = load_tool(calibration)
        self.tool_inverse = np.linalg.inv(self.tool)
        self.solver = RM75Kinematics() if solver is None else solver
        self.reset()

    def reset(self):
        self.start = None
        self._start_xyzw = None

    def matches(self, capabilities):
        return (
            capabilities.get("state_dim") == 7
            and capabilities.get("action_dim") == 7
            and capabilities.get("uses_gripper") is True
        )

    def actual(self, joints):
        if not within_limits(joints):
            raise ValueError("Invalid measured joints for TCP observation")
        return self.solver.forward(joints) @ self.tool

    def observation(self, measured):
        if len(measured) != 8 or not 0 <= measured[-1] <= 1:
            raise ValueError("Expected seven measured joints and normalized opening")
        actual = self.actual(measured[:7])
        actual_xyzw = pose_xyzw(actual)
        if self.start is None:
            self.start = actual
            self._start_xyzw = tuple(actual_xyzw)
            relative = [0.0] * 6
        else:
            r0 = self.start[:3, :3]
            xyz = r0.T @ (actual[:3, 3] - self.start[:3, 3])
            relative = [*xyz.tolist(), *_rotvec(r0.T @ actual[:3, :3]).tolist()]
        return {
            "positions": [*relative, measured[7]],
            "measured_positions": measured,
            "actual_tcp": actual_xyzw,
            "start_tcp": list(self._start_xyzw),
        }

    def target(self, action):
        if self.start is None:
            raise ValueError("Missing episode-start TCP")
        return self.start @ _transform(action[:3], _rotation(action[3:6]))

    def resolve(self, action, seed, *, previous=None):
        """以实测关节角为初值返回关节目标和 TCP 位姿，相对上一目标跳变过大时抛出 ValueError。"""
        pose = self.target(action)
        joints = self.solve(pose, seed)
        target_tcp = pose_xyzw(pose)
        if previous is not None:
            check_joint_jump(joints, previous)
        return joints, target_tcp

    def solve(self, target, seed):
        """用给定关节角求解目标 TCP，拒绝越限、跳变或正解验回失败的结果。"""
        flange = target @ self.tool_inverse
        joints = self.solver.inverse(flange, seed)
        if not within_limits(joints):
            raise ValueError("RM75B IK exceeds joint limits")
        check_joint_jump(joints, seed)
        # 使用与采集端相同的法兰正解验回阈值，禁止下发未通过检查的逆解。
        check = self.solver.forward(joints)
        distance = np.linalg.norm(check[:3, 3] - flange[:3, 3])
        angle = np.linalg.norm(_rotvec(check[:3, :3].T @ flange[:3, :3]))
        if not (distance <= 0.003 and angle <= 0.03):
            raise ValueError(f"RM75B IK verification failed: {distance:.6g} m, {angle:.6g} rad")
        return joints
