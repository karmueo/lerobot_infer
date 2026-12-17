"""在交互终端中通过按键调用 LeRobot 推理服务。"""

from functools import partial
import os
import select
import sys
import termios
import tty

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger


KEY_SERVICES = {
    b"s": ("start_inference", "开始推理（按控制配置决定是否下发实机）"),
    b"e": ("stop_inference", "停止下发和推理"),
    b"b": ("emergency_stop", "紧急停止"),
    b"c": ("clear_emergency_stop", "解除急停锁定"),
    b"i": ("set_initial_pose", "保存初始位姿"),
    b"h": ("return_home", "先打开夹爪，再返回初始位姿（H 也可）"),
}

KEY_HELP = "\n".join([
    "┌── LeRobot 键盘控制 ────────────────",
    *(f"│  {key.decode():<7} {label}" for key, (_, label) in KEY_SERVICES.items()),
    "│  Ctrl+C  退出",
    "└── 直接按键，无需回车 ──────────────",
])


def _show_result(status, label, detail=""):
    lines = [f"\n【{status}】{label}"]
    lines.extend(f"  {line}" for line in detail.splitlines())
    lines.append(KEY_HELP)
    print("\n".join(lines), flush=True)


class KeyboardNode(Node):
    def __init__(self, input_fd):
        super().__init__("infer_karboard")
        self.input_fd = input_fd
        self.clients_by_key = {
            key: self.create_client(Trigger, f"/lerobot_infer/{service}")
            for key, (service, _) in KEY_SERVICES.items()
        }
        self.create_subscription(
            String, "/lerobot_infer/feedback_notice", lambda msg: print(f"\n【反馈】{msg.data}", flush=True), 5
        )
        self.create_timer(0.02, self._poll_input, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _poll_input(self):
        readable, _, _ = select.select([self.input_fd], [], [], 0)
        if not readable:
            return

        key = os.read(self.input_fd, 1)
        if not key:
            raise EOFError

        if key == b"H":
            key = b"h"
        client = self.clients_by_key.get(key)
        if client is not None:
            self._send_request(client, KEY_SERVICES[key][1])

    def _send_request(self, client, label):
        if not client.service_is_ready():
            _show_result("服务未就绪", label, f"请在服务 {client.srv_name} 就绪后重试。")
            return

        try:
            future = client.call_async(Trigger.Request())
        except Exception as exc:
            _show_result("发送失败", label, f"错误详情：{exc}")
            return

        print(f"\n【执行中】{label}", flush=True)
        future.add_done_callback(partial(self._report_response, label))

    def _report_response(self, label, future):
        try:
            response = future.result()
        except Exception as exc:
            _show_result("请求失败", label, f"错误详情：{exc}")
            return

        _show_result("成功" if response.success else "失败", label, response.message)


def main():
    input_fd = sys.stdin.fileno()
    if not os.isatty(input_fd):
        raise SystemExit("请在交互终端中运行 infer_karboard。")

    terminal_settings = termios.tcgetattr(input_fd)
    rclpy.init()
    node = None
    try:
        node = KeyboardNode(input_fd)
        tty.setcbreak(input_fd)
        print(KEY_HELP, flush=True)
        rclpy.spin(node)
    except (EOFError, KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            termios.tcsetattr(input_fd, termios.TCSADRAIN, terminal_settings)
        finally:
            if node is not None:
                node.destroy_node()
            rclpy.try_shutdown()
