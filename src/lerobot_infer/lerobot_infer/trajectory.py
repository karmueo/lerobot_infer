"""Monotonic-time ACT sampling. No ROS, model or device dependencies."""

from collections import deque
from dataclasses import dataclass
import math

from .arm_controller import within_limits
from .config import ACTION_STEPS, JOINT_COUNT, PERIOD, PREFETCH_STEPS


# Times are in seconds. Account for roundoff at the exact last sampling instant.
_EPS = 1e-9


class UpdateRejected(ValueError):
    """Request a fresh observation without extending any trajectory deadline."""


@dataclass(frozen=True)
class PredictedTrajectory:
    request_id: int
    observation_time: float
    steps: list
    horizon: int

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
        return [a + (index - left) * (b - a) for a, b in zip(self.steps[left], self.steps[left + 1])]


@dataclass(frozen=True)
class Sample:
    request_id: int
    raw: list
    action: list
    remaining: float


class ActionSchedule:
    """One active generation. The caller discards this buffer on every stop."""

    def __init__(self, params):
        self.timestamp = params["execution_mode"] == "timestamp"
        self.replan = params["replan_steps"]
        self.horizon = params["max_execution_steps"]
        self.blend = params["trajectory_blend_duration_s"] if params["trajectory_blend_enabled"] else 0
        self.max_delta = params["max_update_delta_rad"]
        self.fifo = deque()
        self.clear()

    def clear(self):
        self.fifo.clear()
        self.layers = []
        self.ticks_until_request = 0
        self.started = False
        self.startup_retried = False

    @property
    def due(self):
        return self.ticks_until_request <= 0 if self.timestamp else len(self.fifo) <= PREFETCH_STEPS

    def requested(self):
        self.ticks_until_request = self.replan
        return len(self.fifo)

    def accept(self, request_id, observation_time, steps, overlap, now):
        if not self.timestamp:
            self.fifo.extend((request_id, step) for step in steps[overlap:ACTION_STEPS])
            return
        new = PredictedTrajectory(request_id, observation_time, steps, self.horizon)
        if len(steps) < self.horizon or new.end + _EPS < now:
            raise ValueError("ACT trajectory already expired or incomplete")
        if not all(within_limits(q[:JOINT_COUNT]) for q in steps[:self.horizon]):
            raise ValueError("ACT trajectory exceeds joint limits")
        # Only one inference can be in flight. Before the first command, reserve
        # half the observation's horizon for the next prediction to arrive.
        remaining = new.end - now
        reserve = self.horizon * PERIOD / 2
        if not self.layers and remaining + _EPS < reserve:
            detail = f"ACT startup coverage {remaining * 1000:.0f} ms below {reserve * 1000:.0f} ms"
            if self.startup_retried:
                raise ValueError(f"{detail} after retry; stopped before first command")
            self.startup_retried = True
            self.ticks_until_request = 0
            raise UpdateRejected(f"{detail}; retrying once with a fresh observation")
        start = max(now, new.start)
        duration = 0
        if self.layers:
            old = self.layers[-1][0]
            if new.observation_time <= old.observation_time:
                raise ValueError("Out-of-order trajectory")
            if old.end + _EPS < start:
                raise ValueError("No valid trajectory overlap")
            duration = max(0.0, min(self.blend, old.end - start))
            # Check the incoming reference against the effective, possibly blended plan.
            end = min(start + duration, old.end)
            for t in self._update_probes(new, start, end):
                previous = self._at(t)
                target = new.sample(t)
                if previous and max(abs(a - b) for a, b in zip(
                    previous.action[:JOINT_COUNT], target[:JOINT_COUNT]
                )) > self.max_delta:
                    self.ticks_until_request = 0
                    raise UpdateRejected("Excessive ACT trajectory update")
        if start <= now and not duration:
            self.layers.clear()
        self.layers.append((new, start, duration))

    def _update_probes(self, new, start, end):
        # Reply times and camera timestamps need not lie on the same grid.
        probes = {start, end}
        probes.update(start + k * PERIOD for k in range(1, math.ceil((end - start) / PERIOD)))
        for trajectory, begin, duration in [*self.layers, (new, start, end - start)]:
            probes.update(t for t in (begin, begin + duration) if start < t < end)
            for step in range(1, trajectory.horizon + 1):
                t = trajectory.observation_time + step * PERIOD
                if start < t < end:
                    probes.add(t)
        return sorted(probes)

    def _at(self, now):
        result = None
        for trajectory, start, duration in self.layers:
            if now < start:
                break
            raw = trajectory.sample(now)
            if raw is None:
                continue
            action = raw
            if result is not None and now < start + duration:
                u = (now - start) / duration
                weight = u * u * (3 - 2 * u)
                # Only blend arm positions. The newest gripper label keeps its own timing.
                action = [a + weight * (b - a) for a, b in zip(
                    result.action[:JOINT_COUNT], raw[:JOINT_COUNT]
                )] + raw[JOINT_COUNT:]
            result = Sample(trajectory.request_id, raw, action, max(0.0, trajectory.end - now))
        return result

    def sample(self, now):
        self.ticks_until_request -= 1
        if not self.timestamp:
            if not self.fifo:
                return None
            rid, action = self.fifo.popleft()
            self.started = True
            return Sample(rid, action, action, len(self.fifo) * PERIOD)
        if not self.layers:
            return None
        latest = self.layers[-1][0]
        if not math.isfinite(now) or now > latest.end + _EPS:
            raise ValueError(
                f"ACT execution horizon exhausted (request {latest.request_id}, "
                f"observation age {(now - latest.observation_time) * 1000:.0f} ms, "
                f"horizon {latest.horizon * PERIOD * 1000:.0f} ms)"
            )
        # An update may itself arrive during a transition. Retain only contributing layers.
        while len(self.layers) > 1 and now >= self.layers[1][1] + self.layers[1][2]:
            self.layers.pop(0)
        result = self._at(now)
        if result:
            self.started = True
        return result
