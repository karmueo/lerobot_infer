"""Common time and feedback checks for the two ROS nodes."""

from dataclasses import dataclass

from .config import FEEDBACK_AGE, PERIOD, SYNC_SLOP_NS


def _result(response, success, message):
    response.success = success
    response.message = message
    return response


def _stamp(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _fresh_stamp(stamp, ros_now):
    return -SYNC_SLOP_NS <= ros_now - stamp <= FEEDBACK_AGE * 1_000_000_000


def _fresh_sample(stamp, received, now, ros_now):
    return now - received <= FEEDBACK_AGE and _fresh_stamp(stamp, ros_now)


def _closest_feedback(samples, image_stamp, now, ros_now, offsets=None):
    matches = (
        (stamp - image_stamp, value)
        for stamp, received, value in reversed(samples)
        if abs(stamp - image_stamp) <= SYNC_SLOP_NS and _fresh_sample(stamp, received, now, ros_now)
    )
    offset, value = min(matches, key=lambda match: abs(match[0]), default=(None, None))
    if offsets is not None:
        offsets.append(offset)
    return value


@dataclass
class FeedbackRecovery:
    """Wait for a continuous stream of new, synchronized observations before rearming."""

    lost_at: float
    generation: int
    since: float | None = None
    last_progress: float = 0.0
    last_stamp: int = 0
    ready: bool = False

    def update(self, now, stamp):
        if not stamp or now - self.last_progress > 3 * PERIOD or stamp < self.last_stamp:
            self.since = None
            self.ready = False
        if stamp > self.last_stamp:
            if self.since is None:
                self.since = now
            self.last_progress = now
            self.ready = now - self.since >= 0.5
        self.last_stamp = stamp
