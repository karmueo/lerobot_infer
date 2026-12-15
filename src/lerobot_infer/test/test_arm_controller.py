import math

import pytest

from lerobot_infer.arm_controller import limit_command
from lerobot_infer.config import JOINT_SPEEDS, PERIOD


@pytest.mark.parametrize("dt", [PERIOD / 2, PERIOD, PERIOD * 10])
@pytest.mark.parametrize("mode", ["uniform", "per_joint"])
def test_velocity_and_direction(dt, mode):
    goal = [0.1, -0.05, 0.01, 0.02, 0.03, 0.001, 0.0]
    out, scale = limit_command([0.0] * 7, goal, dt, 0.25, mode)
    assert scale > 1
    assert all(abs(q) <= speed * 0.25 * min(PERIOD, dt) + 1e-12 for q, speed in zip(out, JOINT_SPEEDS))
    if mode == "uniform":
        assert out == pytest.approx([d / scale for d in goal])
    else:
        assert out[5] == goal[5]
    small = [0.001] * 7
    assert limit_command([0.0] * 7, small, dt, 0.25, mode) == (small, 1.0)


@pytest.mark.parametrize("value", [math.inf, math.nan, 3.2])
def test_invalid_position(value):
    with pytest.raises(ValueError):
        limit_command([0.] * 7, [value] * 7, PERIOD, 0.25, "uniform")
