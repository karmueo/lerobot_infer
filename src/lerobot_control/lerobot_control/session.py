"""Non-blocking session RPCs. Service replies and status use independent DDS streams."""

from dataclasses import dataclass
from enum import Enum, auto
import time

from rclpy.task import Future
from lerobot_interfaces.srv import SetSession


class ControlState(Enum):
    IDLE = auto()
    STARTING = auto()
    COMMITTING = auto()
    RUNNING = auto()
    STOPPING = auto()
    RECOVERING = auto()
    HOMING = auto()
    SAVING = auto()
    ESTOPPED = auto()
    FAULT = auto()


@dataclass
class SessionCall:
    request: SetSession.Request
    result: Future
    deadline: float

    @classmethod
    def send(cls, client, calls, request):
        result = Future()
        try:
            if not client.service_is_ready():
                result.set_result((False, "推理会话服务不可用。"))
                return result
            upstream = client.call_async(request)
        except Exception as exc:
            result.set_result((False, str(exc)))
        else:
            calls[upstream] = cls(request, result, time.monotonic() + 2.0)
        return result

    def poll(self, client, upstream, status, now):
        if now >= self.deadline:
            if not upstream.done():
                client.remove_pending_request(upstream)
            self.result.set_result((False, "等待推理会话回复或状态超时。"))
            return
        if not upstream.done():
            return
        try:
            reply = upstream.result()
        except Exception as exc:
            self.result.set_result((False, str(exc)))
            return
        if not reply.success:
            self.result.set_result((False, reply.message))
            return
        if status is None or status.session_id != self.request.session_id:
            return
        if not self.request.start:
            if status.running or status.prepared:
                return
        elif self.request.phase == self.request.PREPARE:
            if not status.prepared:
                self.result.set_result((False, "推理准备已取消。"))
                return
        elif not status.running:
            if status.prepared:
                return
            self.result.set_result((False, "启动期间推理会话已停止。"))
            return
        self.result.set_result((True, reply.message))
