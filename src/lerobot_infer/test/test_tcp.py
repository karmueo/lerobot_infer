"""TCP frame, trajectory and adapter checks without ROS or a robot connection."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lerobot_infer.config import PERIOD, load_config, validate_dp_options, validate_execution
from lerobot_infer.model import DiffusionModel, ModelSettings, create_model
from lerobot_infer.recording import aligned_frame
from lerobot_infer.tcp import (
    EpisodeStartTCPActionSpace,
    _matrix,
    _rotation,
    _rotvec,
    _transform,
    load_tool,
    pose_xyzw,
)
from lerobot_infer.trajectory import ActionSchedule, StartupRetry


CONFIG = Path(__file__).parents[1] / "config/dp_tcp.yaml"


def test_shipped_dp_profile_is_prediction_only():
    params = load_config(CONFIG, prediction_only=True)
    assert params["control_enabled"] is False
    assert params["policy_type"] == "diffusion"
    assert Path(params["checkpoint_path"]).parts[-3:] == ("checkpoints", "last", "pretrained_model")


@pytest.fixture
def preview_yaml(tmp_path):
    # 现场配置可能已开启实机和 timestamp，测试固定使用隔离的仅预测配置。
    params = yaml.safe_load(CONFIG.read_text())
    params.update(control_enabled=False, execution_mode="fifo", dp_optimize=True)
    params.pop("dp_num_inference_steps", None)
    path = tmp_path / "preview.yaml"
    path.write_text(yaml.safe_dump(params))
    return path


def test_profiles_and_legacy_config(control_yaml, preview_yaml):
    params = load_config(preview_yaml, prediction_only=True)
    assert params["policy_type"] == "diffusion" and params["prediction_steps"] == 8
    assert params["dp_optimize"] and params["dp_num_inference_steps"] == 50
    act = yaml.safe_load(control_yaml.read_text())
    for key in ("policy_type", "action_space", "robot_tcp_calibration"):
        act.pop(key, None)
    control_yaml.write_text(yaml.safe_dump(act))
    old = load_config(control_yaml)
    assert old["policy_type"] == "act" and old["action_space"] == "joint"
    with pytest.raises(ValueError, match="Unsupported"):
        create_model(ModelSettings("torch", "", "", "", "cpu", policy_type="smolvla"))


@pytest.mark.parametrize(
    "change",
    [
        dict(dp_num_inference_steps=0),
        dict(dp_num_inference_steps=101),
        dict(dp_num_inference_steps=True),
        dict(device="cpu", dp_optimize=True),
        dict(policy_type="act"),
        dict(action_space="joint"),
        dict(robot_tcp_calibration=""),
        dict(backend="tensorrt"),
        dict(arm_action_source="command"),
        dict(gripper_action_source="command"),
        dict(action_offset_steps=0),
        dict(control_enabled=True, execution_mode="invalid"),
        dict(max_execution_steps=9),
        dict(replan_steps=8),
        dict(prediction_steps=16),
        dict(policy_type="pi05"),
    ],
)
def test_reject_invalid_tcp_profiles(change, preview_yaml):
    with pytest.raises(ValueError):
        validate_execution(dict(load_config(preview_yaml), **change))


class Solver:
    """A translated flange with a nontrivial base rotation."""

    def forward(self, joints):
        return _transform([joints[0], joints[1], 0.5], _rotation([0, 0, math.pi / 2 + joints[2]]))

    def inverse(self, flange, seed):
        return [*flange[:2, 3], _rotvec(flange[:3, :3])[2] - math.pi / 2, *seed[3:]]


@pytest.fixture
def space(tmp_path):
    path = tmp_path / "tool.yaml"
    offset = _transform([0.01, -0.02, 0.23], _rotation([math.pi / 2, 0.0, 0.0]))
    path.write_text(yaml.safe_dump({"T_end_tcp": offset.tolist()}))
    return EpisodeStartTCPActionSpace(path, Solver())


def test_fixed_anchor_and_inverse_with_calibrated_tool(space):
    q0 = [0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0]
    first = space.observation([*q0, 0.7])
    assert first["positions"] == [0.0] * 6 + [0.7]
    assert first["actual_tcp"] == first["start_tcp"]
    # 机械臂沿基座 y 移动，起点坐标系中沿 x 移动。
    q1 = [0.1, 0.24, 0.0, 0.0, 0.0, 0.0, 0.0]
    second = space.observation([*q1, 0.6])
    assert second["positions"] == pytest.approx([0.04, 0, 0, 0, 0, 0, 0.6])
    q2 = [0.12, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0]
    third = space.observation([*q2, 0.3])
    assert third["start_tcp"] == first["start_tcp"]
    assert third["positions"][3:6] == pytest.approx([0, 0.1, 0])
    for q, frame in [(q2, third), (q1, second), (q2, third)]:
        target = space.target(frame["positions"])
        assert pose_xyzw(target) == pytest.approx(frame["actual_tcp"])
        assert space.solve(target, q0) == pytest.approx(q)
    space.reset()
    with pytest.raises(ValueError, match="episode-start"):
        space.target(first["positions"])
    restarted = space.observation([*q2, 0.1])
    assert restarted["positions"] == [0.0] * 6 + [0.1]
    assert restarted["start_tcp"] == third["actual_tcp"]
    restarted["start_tcp"][0] = -1
    assert space.observation([*q1, 0.2])["start_tcp"] == third["actual_tcp"]


@pytest.mark.parametrize(
    "v", [[0.0, 0.0, 0.0], [1e-10, -2e-10, 0], [math.pi, 0, 0], [0, -math.pi, 0], [0, 0, math.pi], [2, -2, 2]]
)
def test_rotation_conventions(v):
    r = _rotation(v)
    np.testing.assert_allclose(_rotation(_rotvec(r)), r, atol=1e-12)
    pose = pose_xyzw(_transform([0, 0, 0], r))
    np.testing.assert_allclose(_matrix([pose[-1], *pose[3:6]]), r, atol=1e-12)


def test_invalid_poses_and_inverse(space, tmp_path):
    for bad in (np.eye(3), np.diag([-1, 1, 1, 1]), np.diag([1, 1, 2, 1]), np.full((4, 4), np.nan)):
        path = tmp_path / "invalid.yaml"
        path.write_text(yaml.safe_dump({"T_end_tcp": bad.tolist()}))
        with pytest.raises(ValueError, match="rigid"):
            load_tool(path)
    with pytest.raises(ValueError):
        _matrix([0, 0, 0, 0])
    with pytest.raises(ValueError):
        space.observation([math.nan] + [0.0] * 7)
    space.observation([0.0] * 8)
    target = space.target([0.0] * 7)
    for invalid in (math.nan, 4.0, 0.151, 0.01):
        space.solver.inverse = lambda pose, seed: [invalid] + [0.0] * 6
        with pytest.raises(ValueError, match="IK"):
            space.solve(target, [0.0] * 7)


@pytest.mark.parametrize(
    "axis, allowed, rejected, reason",
    [
        (0, 0.0029, 0.0031, "verification"),
        (2, 0.029, 0.031, "verification"),
        (6, 0.15, 0.151, "jump limit"),
    ],
)
def test_ik_limits_are_independent(space, axis, allowed, rejected, reason):
    # 模拟正解的第 1、3 轴分别只影响平移和旋转，第 7 轴不改变法兰位姿。
    seed = [0.0] * 7
    target = space.actual(seed)
    solution = seed.copy()
    space.solver.inverse = lambda flange, previous: solution
    solution[axis] = allowed
    assert space.solve(target, seed) == solution
    solution[axis] = rejected
    with pytest.raises(ValueError, match=reason):
        space.solve(target, seed)


def test_timestamp_tcp_shortest_arc_and_deadlines():
    schedule = ActionSchedule(dict(load_config(CONFIG), execution_mode="timestamp"))
    left = [0, 0, 0, 0, 0, math.radians(179), 0.2]
    right = [0.1, 0, 0, 0, 0, math.radians(-179), 0.6]
    steps = [left] + [right] * 7
    with pytest.raises(ValueError, match="expired"):
        schedule.accept(1, 0, steps, 0, 1.54)
    with pytest.raises(StartupRetry):
        schedule.accept(2, 2, steps, 0, 2.15)
    schedule.accept(3, 3, steps, 0, 3.04)
    action = schedule.sample(3 + 1.5 * PERIOD).action
    assert action[0] == pytest.approx(0.05)
    assert abs(action[5]) == pytest.approx(math.pi)
    assert action[6] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="exhausted"):
        schedule.sample(3.27)


def test_preview_covers_all_eight_steps(preview_yaml):
    schedule = ActionSchedule(load_config(preview_yaml))
    steps = [[i / 100] * 7 for i in range(8)]
    schedule.accept(1, 0, steps, 0, 5)
    for i, expected in enumerate(steps):
        assert schedule.due == (i >= 4)
        assert schedule.sample(5 + i * PERIOD).action == expected
    assert schedule.sample(6) is None


@pytest.mark.parametrize("steps", [50, 100])
def test_ddpm_inference_cannot_exceed_training_steps(steps):
    validate_dp_options(False, steps, "cpu", train_steps=steps)
    with pytest.raises(ValueError, match="dp_num_inference_steps"):
        validate_dp_options(False, steps + 1, "cpu", train_steps=steps)


def test_tcp_pose_processors_require_shared_anchor_and_matching_layout():
    config = SimpleNamespace(use_relative_pose=False, n_obs_steps=2,
                             relative_pose_state_starts=[0], relative_pose_action_starts=None)
    check = DiffusionModel._validate_pose_pair
    check(config, [], [])
    layout = dict(enabled=True, format_version=2, state_pose_starts=[0], resolved_action_pose_starts=[0])
    pre = SimpleNamespace(**layout, n_obs_steps=2, serial_observation=False)
    post = SimpleNamespace(**layout, relative_step=pre)
    with pytest.raises(ValueError):
        check(config, [pre], [post])
    config.use_relative_pose = True
    check(config, [pre], [post])
    for inputs, outputs in [([], []), ([pre], []), ([pre, pre], [post])]:
        with pytest.raises(ValueError):
            check(config, inputs, outputs)
    for change in [dict(relative_step=None), dict(enabled=False), dict(resolved_action_pose_starts=[1])]:
        with pytest.raises(ValueError):
            check(config, [pre], [SimpleNamespace(**{**vars(post), **change})])


def test_aligned_frame_uses_calibrated_published_command_or_marks_gap(space):
    measured = [0.] * 7
    command = [0.1, 0.2, 0.3] + [0.] * 4
    commands = [(90, command), (110, measured)]
    opening = SimpleNamespace(opening=0.4)
    frame = aligned_frame(100, measured, opening, commands, [(90, 0.5), (110, 0.7)], space)
    assert frame["command"] == [*command, 0.5]
    assert frame["actual_tcp"] == pytest.approx(pose_xyzw(space.actual(measured)))
    assert frame["target_tcp"] == pytest.approx(pose_xyzw(space.actual(command)))
    assert space.start is None
    command[0] = math.nan
    assert aligned_frame(100, measured, opening, commands, [(90, 0.5)], space) is None
