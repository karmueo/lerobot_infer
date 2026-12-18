"""按单调时钟采样预测轨迹，独立于模型请求和 ROS 回调。"""

from collections import deque
from dataclasses import dataclass
import math

from .arm_controller import within_limits
from .config import ACTION_STEPS, JOINT_COUNT, PERIOD


# Times are in seconds. Account for roundoff at the exact last sampling instant.
_EPS = 1e-9


class StartupRetry(ValueError):
    """Retry once if the first prediction has too little time left."""


@dataclass(frozen=True)
class PredictedTrajectory:
    request_id: int
    observation_time: float
    steps: list
    horizon: int
    tcp: bool = False

    @property
    def start(self):
        return self.observation_time + PERIOD

    @property
    def end(self):
        return self.observation_time + self.horizon * PERIOD

    def sample(self, now):
        if not self.start - _EPS <= now <= self.end + _EPS:
            return None
        index = min(self.horizon - 1, max(0.0, (now - self.observation_time) / PERIOD - 1))
        left = int(index)
        if left == self.horizon - 1:
            return self.steps[left]
        if self.tcp:
            from .tcp import interpolate_tcp
            return interpolate_tcp(self.steps[left], self.steps[left + 1], index - left)
        return [a + (index - left) * (b - a) for a, b in zip(self.steps[left], self.steps[left + 1])]


@dataclass(frozen=True)
class Sample:
    request_id: int
    action: list
    remaining: float


class ActionSchedule:
    """维护单个回合的可用轨迹与尚未到达首个采样点的预测。"""

    def __init__(self, params):
        self.timestamp = params["execution_mode"] == "timestamp"
        self.horizon = params["max_execution_steps"]
        self.tcp = params["action_space"] == "episode_start_tcp"
        self.fifo_steps = self.horizon if self.tcp else ACTION_STEPS
        self.fifo = deque()
        self.upcoming = deque()
        self.clear()

    def clear(self):
        self.fifo.clear()
        self.trajectory = None
        self.upcoming.clear()
        self.started = False
        self.startup_retried = False

    def accept(self, request_id, observation_time, steps, overlap, now):
        """接收预测，FIFO 跳过已排队部分，时间戳模式按首个动作时间切换。"""
        if not self.timestamp:
            self.fifo.extend((request_id, step) for step in steps[overlap:self.fifo_steps])
            return
        new = PredictedTrajectory(request_id, observation_time, steps, self.horizon, self.tcp)
        if len(steps) < self.horizon or new.end + _EPS < now:
            raise ValueError("Predicted trajectory already expired or incomplete")
        if not self.tcp and not all(within_limits(q[:JOINT_COUNT]) for q in steps[:self.horizon]):
            raise ValueError("ACT trajectory exceeds joint limits")
        # Only one inference can be in flight. Before the first command, reserve
        # half the observation's horizon for the next prediction to arrive.
        remaining = new.end - now
        reserve = self.horizon * PERIOD / 2
        if self.trajectory is None and remaining + _EPS < reserve:
            detail = f"Prediction startup coverage {remaining * 1000:.0f} ms below {reserve * 1000:.0f} ms"
            if self.startup_retried:
                raise ValueError(f"{detail} after retry; stopped before first command")
            self.startup_retried = True
            raise StartupRetry(f"{detail}; retrying once with a fresh observation")
        latest = self.upcoming[-1] if self.upcoming else self.trajectory
        if latest is not None and observation_time <= latest.observation_time:
            raise ValueError("Out-of-order trajectory")
        if self.trajectory is None or new.start <= now + _EPS:
            self.upcoming.clear()
            self.trajectory = new
        else:
            self.upcoming.append(new)

    def sample(self, now):
        """返回当前可用的最新动作，未到首个动作时刻时继续使用有效旧轨迹。"""
        if not self.timestamp:
            if not self.fifo:
                return None
            rid, action = self.fifo.popleft()
            self.started = True
            return Sample(rid, action, len(self.fifo) * PERIOD)
        while self.upcoming and self.upcoming[0].start <= now + _EPS:
            self.trajectory = self.upcoming.popleft()
        latest = self.trajectory
        if latest is None:
            return None
        if not math.isfinite(now) or now > latest.end + _EPS:
            raise ValueError(
                f"Prediction execution horizon exhausted (request {latest.request_id}, "
                f"observation age {(now - latest.observation_time) * 1000:.0f} ms, "
                f"horizon {latest.horizon * PERIOD * 1000:.0f} ms)"
            )
        action = latest.sample(now)
        if action is None:
            return None
        self.started = True
        return Sample(latest.request_id, action, max(0.0, latest.end - now))
