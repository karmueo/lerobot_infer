from io import BytesIO
from pathlib import Path
import random

import pytest

from lerobot_infer.config import PARAMETERS, PERIOD, load_config, validate_execution
from lerobot_infer.protocol import receive, send
from lerobot_infer.trajectory import ActionSchedule, PredictedTrajectory, StartupRetry


def schedule(**params):
    config = dict(PARAMETERS, checkpoint_path="fake-model", execution_mode="timestamp")
    config.update(params)
    validate_execution(config)
    return ActionSchedule(config)


def block(value, grip=1.0):
    return [[value] * 7 + [grip] for _ in range(50)]


def test_time_grid_and_horizon():
    t = PredictedTrajectory(1, 0, [[i / 100] * 7 for i in range(1, 51)], 21)
    assert t.sample(0) is None
    assert t.sample(PERIOD) == pytest.approx([0.01] * 7)
    assert t.sample(0.2) == pytest.approx([0.06] * 7)
    assert t.sample(PERIOD * 6.5) == pytest.approx([0.065] * 7)
    assert t.sample(t.end) == pytest.approx([0.21] * 7)
    assert t.sample(t.end + 1e-6) is None


def test_new_trajectory_replaces_arm_and_gripper_at_current_time():
    buf = schedule()
    buf.accept(1, 0, block(0), 0, 0.1)
    buf.requested()
    steps = [[0.5 + i / 100] * 7 + [0.25] for i in range(50)]
    buf.accept(2, 0.1, steps, 0, 0.25)
    sample = buf.sample(0.25)
    assert sample.request_id == 2 and not buf.due
    assert sample.action == pytest.approx([0.535] * 7 + [0.25])
    buf.accept(3, 0.3, block(-0.5, 0.75), 0, 0.31)
    assert buf.sample(0.31) is None
    assert buf.sample(0.3 + PERIOD).action == [-0.5] * 7 + [0.75]
    assert buf.sample(0.9).request_id == 3
    buf.clear()
    assert buf.sample(0.95) is None and buf.due


@pytest.mark.parametrize("delay", [3, 9, "random"])
def test_single_request_and_no_gaps_under_jitter(delay):
    rng = random.Random(7)
    buf = schedule()
    pending = None
    last_request = -5
    for tick in range(1000):
        now = tick * PERIOD
        if pending and pending[0] == tick:
            buf.accept(tick, pending[1], block(tick / 1000), 0, now)
            pending = None
        sample = buf.sample(now)
        if tick >= 9:
            assert sample and sample.remaining >= 0
        if buf.due and pending is None:
            assert tick - last_request >= 5
            last_request = tick
            buf.requested()
            pending = (tick + (rng.randint(3, 9) if delay == "random" else delay), now - 0.025)


def test_rejects_expired_unordered_and_out_of_bounds_trajectories():
    buf = schedule()
    buf.accept(1, 0, block(0), 0, 0.1)
    for stamp, q in [(0, 0), (-0.1, 0), (0.1, 3.2)]:
        with pytest.raises(ValueError):
            buf.accept(2, stamp, block(q), 0, 0.2)
    with pytest.raises(ValueError, match="expired"):
        buf.accept(3, 0.1, block(0), 0, 1)
    with pytest.raises(ValueError, match="exhausted"):
        buf.sample(0.8)


def test_profile_and_protocol():
    p = load_config(Path(__file__).parents[1] / "config/t4_control.yaml")
    validate_execution(p)
    with pytest.raises(ValueError):
        schedule(backend="tensorrt")
    with pytest.raises(ValueError):
        schedule(arm_action_source="future_state")
    meta = dict(actions=block(-1.234567891234567e-37), timings={"test": 0.1})
    stream = BytesIO()
    send(stream, meta)
    stream.seek(0)
    assert receive(stream) == (meta, b"")


@pytest.mark.parametrize("first_age, second_age", [(0.50293, 0.33584), (0.49254, 0.32443)])
def test_cold_start_replans_before_moving(first_age, second_age):
    # Observed ages at polling in the two 2026-12-14 hardware runs.
    buf = schedule()
    buf.requested()
    with pytest.raises(StartupRetry, match="startup coverage"):
        buf.accept(1, 0, block(0.4), 0, first_age)
    assert not buf.started and buf.due and buf.sample(first_age) is None
    buf.requested()
    second_stamp = first_age - 0.01
    now = second_stamp + second_age
    buf.accept(2, second_stamp, block(0.1), 0, now)
    sample = buf.sample(now)
    assert sample.request_id == 2 and sample.action[0] == pytest.approx(0.1)
    assert sample.remaining == pytest.approx(0.7 - second_age)
    with pytest.raises(ValueError, match="horizon exhausted"):
        buf.sample(second_stamp + 0.701)


def test_startup_retry_is_bounded_and_cleared_on_stop():
    buf = schedule()
    for _ in range(2):
        with pytest.raises(StartupRetry):
            buf.accept(1, 0, block(0), 0, 0.5)
        with pytest.raises(ValueError, match="stopped before first command") as exc:
            buf.accept(2, 0.5, block(0), 0, 0.9)
        assert not isinstance(exc.value, StartupRetry)
        assert buf.sample(0.9) is None and not buf.started
        buf.clear()
    buf.accept(1, 0, block(0), 0, 0.35)
    assert buf.sample(0.35).request_id == 1
    # The startup reserve does not apply to subsequent predictions.
    buf.accept(2, 0.2, block(0.1), 0, 0.6)
    assert buf.sample(0.6).request_id == 2
