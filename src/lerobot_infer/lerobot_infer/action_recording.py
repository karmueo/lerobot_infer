"""Join delivered control reports with observations without influencing prediction."""

from collections import deque
import time

from lerobot_interfaces.msg import PublishedAction
from std_msgs.msg import Float32

from .feedback import _closest_feedback
from .recording import aligned_frame


class ActionRecording:
    def __init__(self, node):
        self.node = node
        self.commands = deque(maxlen=16)
        self.openings = deque(maxlen=16)
        self.pending = None
        self.last_sequence = 0
        node.create_subscription(PublishedAction, "/lerobot_control/published_action", self._published, 16)
        node.create_subscription(Float32, "/motion_control/gripper_command", self._manual, 10)

    def _manual(self, msg):
        if self.node.ready and not self.node.uses_gripper and 0 <= msg.data <= 1:
            self.openings.append((self.node.get_clock().now().nanoseconds, msg.data))

    def _published(self, msg):
        node = self.node
        stamp = msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec
        if not msg.has_joints:
            if msg.has_opening and not node.uses_gripper and msg.session_id in (0, node.session_id):
                self.openings.append((stamp, msg.opening))
            return
        if not node.running or msg.session_id != node.session_id or not self.last_sequence < msg.sequence <= node.sequence:
            return
        self.last_sequence = msg.sequence
        command = msg.joints.tolist()
        self.commands.append((stamp, command))
        if msg.has_opening:
            self.openings.append((stamp, msg.opening))
        node.recorder.put("published", generation=node.generation, session_id=msg.session_id,
                          sequence=msg.sequence, stamp_ns=stamp, command=command, scale=msg.scale,
                          opening=msg.opening if msg.has_opening else None)

    def image(self, stamp, msg):
        if self.node.recorder.finished.is_set():
            return
        self._flush()
        self.pending = (stamp, bytes(msg.data)) if self.commands else None

    def end(self):
        self._flush()
        self.commands.clear()
        self.last_sequence = 0
        if self.node.model_gripper:
            self.openings.clear()

    def _flush(self):
        if self.pending is None:
            return
        node = self.node
        stamp, jpeg = self.pending
        self.pending = None
        now, ros_now = time.monotonic(), node.get_clock().now().nanoseconds
        joints = _closest_feedback(node.joints, stamp, now, ros_now)
        opening = _closest_feedback(node.selected_gripper_states, stamp, now, ros_now)
        frame = aligned_frame(stamp, joints, opening, self.commands, self.openings,
                              node.action_space if node.schedule.tcp else None)
        if frame is None:
            node.recorder.put("gap", generation=node.generation)
        else:
            node.recorder.put("frame", jpeg, generation=node.generation, **frame)
