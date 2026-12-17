"""Own the operator services and the only path from predictions to driver commands."""

from dataclasses import dataclass
from functools import partial
from secrets import randbits
import time

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.task import Future
from rm_ros_interfaces.msg import Dex1Opening, Jointpos, Movej
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Empty as EmptyMessage, String
from std_srvs.srv import SetBool, Trigger

from lerobot_interfaces.msg import InferenceStatus, PredictedAction, PublishedAction
from lerobot_interfaces.srv import SetSession
from lerobot_infer.arm_controller import limit_command, within_limits
from lerobot_infer.config import FEEDBACK_AGE, JOINT_COUNT, JOINT_NAMES, PERIOD, SYNC_SLOP_NS
from lerobot_infer.feedback import FeedbackRecovery, _fresh_sample, _result, _stamp

from .config import PARAMETERS, validate
from .session import ControlState as State, SessionCall


def _ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


@dataclass
class DriverRequest:
    result: Future
    deadline: float
    upstream: Future | None = None
    opening_feedback: Dex1Opening | None = None

    def finish(self, success, message):
        if self.result.done():
            return
        self.result.set_result((success, message))


class ControlNode(Node):
    def __init__(self, **kwargs):
        super().__init__("lerobot_control", **kwargs)
        descriptor = ParameterDescriptor(read_only=True)
        self.params = {k: self.declare_parameter(k, v, descriptor).value for k, v in PARAMETERS.items()}
        validate(self.params)
        self.control = self.params["control_enabled"]
        self.arm_command_mode = self.params["arm_command_mode"]
        self.speed_scale = self.params["velocity_scale"]
        self.ack_timeout = self.params["emergency_ack_timeout_s"]
        self.state = State.FAULT
        self.stop_confirmed = self.ack_ambiguous = False
        self.stop_pending = None
        self.unconfirmed_stop = 0
        self.ack = self.pose_request = self.recovery = None
        self.status = self.joint = None
        self.gripper_states = {}
        self.session_id = 0
        self.previous_command = self.previous_tick = None
        self.last_stamp = self.last_sequence = 0
        self.deadline = None
        self.session_calls = {}
        self.feedback_notice = self.create_publisher(String, "/lerobot_infer/feedback_notice", 5)
        self.session = self.create_client(SetSession, "/lerobot_infer/set_session")
        self.create_subscription(InferenceStatus, "/lerobot_infer/status", self._on_status, 1)
        self.create_subscription(PredictedAction, "/lerobot_infer/predicted_action", self._on_action, 1)
        if self.control:
            self._connect_driver()
        # All transitions run on a single executor. Awaited service calls must
        # still allow a stop or emergency callback to run immediately.
        group = ReentrantCallbackGroup()
        for service_type, name, callback in (
            (Trigger, "start_inference", self._start_inference),
            (Trigger, "stop_inference", self._stop_inference),
            (Trigger, "emergency_stop", self._emergency_stop),
            (Trigger, "clear_emergency_stop", self._clear_emergency_stop),
            (Trigger, "set_initial_pose", self._set_initial_pose),
            (Trigger, "return_home", self._return_home),
            (SetBool, "set_gripper_open", self._set_gripper_open),
        ):
            self.create_service(service_type, f"/lerobot_infer/{name}", callback, callback_group=group)
        self.create_timer(0.01, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"control_enabled={self.control}, waiting for start")
        if self.control:
            self.get_logger().warning("实机控制已启用，按 s 将下发运动目标。")

    def _connect_driver(self):
        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, "/joint_states", self._on_joints, sensor)
        self.grippers = {}
        qos = QoSProfile(depth=1, lifespan=Duration(seconds=FEEDBACK_AGE))
        for side in ("left", "right", "aggregate"):
            aggregate = side == "aggregate"
            state = "gripper_feedback" if aggregate else f"{side}_gripper_state"
            command = "gripper_target" if aggregate else f"{side}_gripper_command"
            self.create_subscription(Dex1Opening, f"/motion_control/{state}",
                                     partial(self._on_gripper, side), sensor)
            self.grippers[side] = self.create_publisher(Dex1Opening, f"/motion_control/{command}", qos)
        if self.arm_command_mode == "canfd":
            self.arm = self.create_publisher(Jointpos, "/rm_driver/movej_canfd_cmd", 1)
        else:
            self.arm = self.create_publisher(Movej, "/rm_driver/movej_cmd", 1)
        self.move_stop = self.create_publisher(EmptyMessage, "/rm_driver/move_stop_cmd", 1)
        self.create_subscription(Bool, "/rm_driver/move_stop_result", self._on_move_stop_result, 10)
        self.save_pose = self.create_client(Trigger, "/robot_control/set_initial_pose")
        self.go_home = self.create_client(Trigger, "/robot_control/return_home")
        self.published = self.create_publisher(PublishedAction, "~/published_action", 16)

    @property
    def running(self):
        return self.state is State.RUNNING

    @property
    def estopped(self):
        return self.state is State.ESTOPPED

    @property
    def pending_start(self):
        return self.session_id if self.state is State.STARTING else None

    @property
    def active(self):
        return self.state is State.STARTING or self.accepts_actions

    @property
    def accepts_actions(self):
        return self.state in (State.COMMITTING, State.RUNNING)

    def _standby(self):
        # A delayed reply must never release an emergency lock or a pose operation.
        if self.estopped or self.pose_request:
            return
        if self.stop_pending:
            self.state = State.STOPPING
        elif self.unconfirmed_stop or not self.ready or not self.inference_stopped:
            self.state = State.FAULT
        elif self.status.feedback_lost or (self.recovery and not self.recovery.ready):
            self.state = State.RECOVERING
        else:
            if self.state is State.RECOVERING:
                self.feedback_notice.publish(String(data="反馈已连续稳定 0.5 秒，确认后按 s 重新推理。"))
            self.state = State.IDLE

    @property
    def status_fresh(self):
        return self.status is not None and _fresh_sample(
            _ns(self.status.stamp), self.status_time, time.monotonic(), self.get_clock().now().nanoseconds
        )

    @property
    def ready(self):
        return self.status_fresh and self.status.ready

    @property
    def inference_stopped(self):
        return self.status_fresh and not self.status.running and not self.status.prepared

    @property
    def uses_gripper(self):
        return self.status is not None and self.status.uses_gripper

    @property
    def gripper_side(self):
        if not self.uses_gripper:
            return "aggregate"
        return "left" if self.status.gripper_motor_id == 1 else "right"

    @property
    def gripper(self):
        return self.grippers[self.gripper_side]

    def _on_status(self, msg):
        old = self.status
        self.status = msg
        self.status_time = time.monotonic()
        changed = old and (old.uses_gripper, old.gripper_motor_id, old.tcp, old.cpu) != (
            msg.uses_gripper, msg.gripper_motor_id, msg.tcp, msg.cpu)
        if self.unconfirmed_stop and self.inference_stopped and msg.session_id in (0, self.unconfirmed_stop):
            # A restarted inference process advertises zero until its first session.
            self.unconfirmed_stop = 0
        if self.active:
            ended = self.accepts_actions and (msg.session_id != self.session_id or not (msg.running or msg.prepared))
            if self.control and msg.feedback_lost and msg.session_id == self.session_id:
                self._lost_feedback("推理观测反馈中断。")
            elif changed or not self.ready or ended:
                self._stop_run("推理会话已结束或发生变化。")
        else:
            self._standby()
        if self.pose_request and self.pose_request.opening_feedback is not None and (changed or not self.ready):
            self._finish_pose(False, "模型状态变化，已取消回位。")

    def _on_joints(self, msg):
        stamp = _stamp(msg)
        if stamp <= 0 or len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        values = dict(zip(msg.name, msg.position))
        if not all(name in values for name in JOINT_NAMES):
            return
        now = time.monotonic()
        if self.joint:
            last, received, _ = self.joint
            if stamp <= last:
                if self.active or abs(self.get_clock().now().nanoseconds - last) <= SYNC_SLOP_NS:
                    return
            if stamp - last > SYNC_SLOP_NS or now - received > SYNC_SLOP_NS * 1e-9:
                self._feedback_gap(now, "机械臂反馈中断。")
        self.joint = stamp, now, [values[name] for name in JOINT_NAMES]

    def _latest_joints(self, now):
        if self.joint:
            stamp, received, joints = self.joint
            if (now - received <= SYNC_SLOP_NS * 1e-9 and within_limits(joints)
                    and abs(self.get_clock().now().nanoseconds - stamp) <= SYNC_SLOP_NS):
                return joints
        return None

    def _on_gripper(self, side, msg):
        left, right = msg.left_feedback_epoch, msg.right_feedback_epoch
        if not (left or right) or not 0 <= msg.opening <= 1:
            return
        if (side == "left" and right) or (side == "right" and left):
            return
        now = time.monotonic()
        if side in self.gripper_states and self.uses_gripper and side == self.gripper_side:
            received, old = self.gripper_states[side]
            if now - received > FEEDBACK_AGE or (left, right) != (old.left_feedback_epoch, old.right_feedback_epoch):
                self._feedback_gap(now, "夹爪反馈中断或设备已重新连接。")
        self.gripper_states[side] = now, msg

    def _fresh_gripper_feedback(self):
        sample = self.gripper_states.get(self.gripper_side)
        if sample and time.monotonic() - sample[0] <= FEEDBACK_AGE:
            return sample[1]
        return None

    def _hardware_error(self, now):
        if not self.control:
            return None
        if not self.arm.get_subscription_count() or self._latest_joints(now) is None:
            return "RM75 反馈或指令连接异常。"
        if self.uses_gripper and (not self.gripper.get_subscription_count() or self._fresh_gripper_feedback() is None):
            return "Dex1 反馈或指令连接异常。"
        return None

    def _feedback_gap(self, now, reason):
        if self.active:
            self._lost_feedback(reason)
        elif self.recovery:
            self.recovery.update(now, 0)
            self._standby()

    def _lost_feedback(self, reason):
        self.recovery = FeedbackRecovery(time.monotonic(), self.session_id)
        self._stop_run(reason)
        self.feedback_notice.publish(String(data=f"{reason} 已停止下发并清空轨迹，等待反馈稳定。"))

    def _check_recovery(self, now):
        healthy = self.ready and not self._hardware_error(now)
        if healthy and self.uses_gripper:
            healthy = self.gripper_states[self.gripper_side][0] >= self.recovery.lost_at
        stamp = self.joint[0] if healthy else 0
        self.recovery.update(now, stamp)
        if not self.active:
            self._standby()
        return self.recovery.ready

    def _call_session(self, token, *, phase=None, reason=""):
        request = SetSession.Request(session_id=token, start=phase is not None, reason=reason)
        if phase is not None:
            request.phase = phase
        return SessionCall.send(self.session, self.session_calls, request)

    def _poll_sessions(self, now):
        if not self.session_calls:
            return
        status = self.status if self.status_fresh else None
        for upstream, call in list(self.session_calls.items()):
            call.poll(self.session, upstream, status, now)
            if call.result.done():
                del self.session_calls[upstream]
        self._settle_stop()

    def _settle_stop(self):
        if self.stop_pending is None or not self.stop_pending.done():
            return
        success, message = self.stop_pending.result()
        self.stop_pending = None
        if success:
            self.unconfirmed_stop = 0
        else:
            self.feedback_notice.publish(String(data=f"已禁止下发，推理停止未确认。{message}"))
        self._standby()

    def _start_error(self):
        if not self.ready or self.status.gripper_motor_id not in (0, 1):
            return "模型状态未就绪。"
        if self.control and self.status.cpu:
            return "CPU 推理仅支持预测。"
        now = time.monotonic()
        if self.recovery and not self._check_recovery(now):
            return "等待反馈连续稳定 0.5 秒。"
        return self._hardware_error(now)

    async def _start_inference(self, _request, response):
        if self.running:
            return _result(response, True, "推理正在运行。")
        if self.state is not State.IDLE:
            return _result(response, False, f"控制节点未待机，当前状态 {self.state.name}。")
        error = self._start_error()
        if error:
            return _result(response, False, error)
        token = randbits(64) or 1
        self.session_id = token
        self.state = State.STARTING
        success, detail = await self._call_session(token, phase=SetSession.Request.PREPARE)
        if self.pending_start != token:
            return _result(response, False, "启动已取消。")
        error = self._start_error()
        if not success or error:
            if self.status.session_id == token:
                self._stop_run("start_failed")
            else:
                # A rejected PREPARE cannot start inference on its own.
                self.session_id = 0
                self._standby()
            return _result(response, False, error or detail)

        # Arm before COMMIT. A first frame can arrive before its service reply.
        self.recovery = None
        self.state = State.COMMITTING
        self.deadline = time.monotonic() + 2 * self.status.inference_timeout_s + FEEDBACK_AGE
        success, detail = await self._call_session(token, phase=SetSession.Request.COMMIT)
        if self.session_id != token:
            return _result(response, False, "启动已取消。")
        if not success:
            self._stop_run("commit_failed")
            return _result(response, False, detail)
        self.state = State.RUNNING
        return _result(response, True, "已开始推理和实机控制。" if self.control else "已开始推理，仅发布预测。")

    def _stop_run(self, reason="stopped"):
        # Disarm synchronously, before any service wait. All stop paths share one confirmation.
        token = self.session_id or self.unconfirmed_stop
        self.session_id = 0
        self.previous_command = self.previous_tick = self.deadline = None
        self.last_stamp = self.last_sequence = 0
        if not token and self.status and (self.status.running or self.status.prepared):
            token = self.status.session_id
        stopped = self.inference_stopped and self.status.session_id == token
        if token and not stopped and self.stop_pending is None:
            self.unconfirmed_stop = token
            self.stop_pending = self._call_session(token, reason=reason)
        pending = self.stop_pending
        self._settle_stop()
        self._standby()
        return pending

    async def _stop_error(self, pending):
        if pending:
            success, detail = await pending
            if not success:
                return f"推理停止未确认。{detail}"
        if self.unconfirmed_stop or not self.inference_stopped:
            return "推理停止未确认。"
        return None

    async def _stop_inference(self, _request, response):
        if self.pose_request and self.pose_request.upstream is None:
            self._finish_pose(False, "已取消回位，未向机械臂发送回位请求。")
        elif self.pose_request:
            return _result(response, False, "位姿请求已提交，回位可能仍在执行。需要停止运动请按 b。")
        error = await self._stop_error(self._stop_run())
        if error:
            return _result(response, False, f"已禁止下发。{error}")
        return _result(response, True, "已停止推理和下发。")

    def _tick(self):
        now = time.monotonic()
        self._poll_sessions(now)
        self._poll_driver(now)
        if self.active:
            self._check_run(now)
        elif self.recovery:
            self._check_recovery(now)
        elif self.state is State.IDLE and not self.status_fresh:
            self._standby()

    def _check_run(self, now):
        error = self._hardware_error(now)
        if error:
            self._lost_feedback(error)
            return False
        expired = self.accepts_actions and self.control and now >= self.deadline
        if not self.ready or expired:
            reason = "推理状态或预测动作超时，已停止下发。"
            self._stop_run(reason)
            self.feedback_notice.publish(String(data=reason))
            return False
        return True

    def _on_action(self, msg):
        if not self.control or not self.accepts_actions or msg.session_id != self.session_id:
            return
        now = time.monotonic()
        if not self._check_run(now):
            return
        stamp = _ns(msg.stamp)
        ros_now = self.get_clock().now().nanoseconds
        if (msg.sequence <= self.last_sequence or stamp <= self.last_stamp
                or not 0 <= ros_now - stamp <= SYNC_SLOP_NS or ros_now > _ns(msg.valid_until)):
            return
        if self.status.fifo and not self.last_sequence and msg.sequence != 1:
            self._stop_run("missing_fifo_start")
            self.feedback_notice.publish(String(data="FIFO 缺少首帧，已取消本轮下发。"))
            return
        target = msg.joints.tolist()
        previous = self.previous_command if self.previous_command is not None else self._latest_joints(now)
        if (msg.uses_gripper != self.uses_gripper or msg.gripper_motor_id != self.status.gripper_motor_id
                or not 0 <= msg.opening <= 1 or not within_limits(target) or previous is None
                or (self.status.tcp and max(abs(q - p) for q, p in zip(target, previous)) > 0.15)):
            self._stop_run("Invalid predicted action")
            self.feedback_notice.publish(String(data="预测动作无效，已停止下发。"))
            return
        elapsed = PERIOD if self.previous_tick is None else now - self.previous_tick
        command, scale = limit_command(previous, target, elapsed, self.speed_scale, self.params["velocity_limit_mode"])
        if self.arm_command_mode == "canfd":
            arm = Jointpos(joint=command, follow=False, expand=0.0, dof=JOINT_COUNT)
        else:
            arm = Movej(joint=command, speed=max(1, round(self.speed_scale * 100)), block=False,
                        trajectory_connect=0, dof=JOINT_COUNT)
        grip = None
        if self.uses_gripper:
            feedback = self._fresh_gripper_feedback()
            if feedback is None:
                self._lost_feedback("夹爪反馈已过期。")
                return
            grip = self._gripper_message(msg.opening, feedback)
        if self.get_clock().now().nanoseconds > min(stamp + SYNC_SLOP_NS, _ns(msg.valid_until)):
            return
        try:
            self.arm.publish(arm)
            if grip is not None:
                self.gripper.publish(grip)
        except Exception as exc:
            self._lost_feedback(f"指令发布失败，请核对驱动状态。{exc}")
            return
        self.previous_command, self.previous_tick = command, now
        self.last_sequence, self.last_stamp = msg.sequence, stamp
        self.deadline = now + self.params["prediction_timeout_s"]
        self.published.publish(PublishedAction(
            stamp=self.get_clock().now().to_msg(), session_id=self.session_id, sequence=msg.sequence,
            has_joints=True, joints=arm.joint.tolist(), scale=scale,
            has_opening=grip is not None, opening=msg.opening,
        ))

    @staticmethod
    def _gripper_message(opening, feedback):
        return Dex1Opening(opening=opening, left_feedback_epoch=feedback.left_feedback_epoch,
                           right_feedback_epoch=feedback.right_feedback_epoch)

    def _send_gripper_target(self, opening, feedback):
        self.gripper.publish(self._gripper_message(opening, feedback))
        self.published.publish(PublishedAction(stamp=self.get_clock().now().to_msg(), session_id=self.session_id,
                                               has_opening=True, opening=opening))

    async def _emergency_stop(self, _request, response):
        self.state = State.ESTOPPED
        pending = self._stop_run("emergency_stop")
        if self.pose_request:
            self.pose_request.finish(False, "位姿操作已被紧急停止请求中断。")
            if self.pose_request.upstream is None:
                self.pose_request = None

        # Dispatch both stops before awaiting either confirmation.
        driver_ok, driver_detail = True, ""
        if self.control:
            driver_ok, driver_detail = await self._stop_driver()
        error = await self._stop_error(pending)
        if error:
            return _result(response, False, f"{driver_detail}{error}保持锁定。")
        return _result(response, driver_ok, driver_detail or "已停止并锁定本地推理。")

    async def _stop_driver(self):
        if self.ack:
            return await self.ack.result
        self.stop_confirmed = False
        try:
            self.move_stop.publish(EmptyMessage())
        except Exception as exc:
            return False, f"发送轨迹停止指令失败，保持锁定。{exc}"
        # Bool results carry no request ID, so late replies cannot confirm a retry.
        if self.ack_ambiguous:
            return False, "已重发轨迹停止指令。请核对控制器状态后重启控制节点。"
        self.ack = DriverRequest(Future(), time.monotonic() + self.ack_timeout)
        return await self.ack.result

    def _clear_emergency_stop(self, _request, response):
        if not self.estopped:
            return _result(response, True, "推理未处于紧急停止锁定状态。")
        if self.ack or self.pose_request:
            return _result(response, False, "正在等待控制器操作结束，推理保持锁定。")
        if self.stop_pending or self.unconfirmed_stop or not self.inference_stopped:
            return _result(response, False, "推理停止未确认，保持锁定。")
        if self.ack_ambiguous:
            return _result(response, False, "请核对控制器状态后重启控制节点。")
        if self.control and not self.stop_confirmed:
            return _result(response, False, "请先确认驱动已成功执行轨迹停止。")
        self.stop_confirmed = False
        self.state = State.IDLE
        self._standby()
        return _result(response, True, "已解除推理锁定，未自动启动。")

    def _on_move_stop_result(self, message):
        request = self.ack
        if request is None:
            return
        if time.monotonic() >= request.deadline:
            self._expire_move_stop()
            return
        self.ack = None
        self.stop_confirmed = message.data
        detail = "驱动已确认轨迹停止，推理保持锁定。" if message.data else "驱动执行轨迹停止失败，推理保持锁定。"
        request.finish(message.data, detail)

    def _expire_move_stop(self):
        request, self.ack = self.ack, None
        self.ack_ambiguous = True
        request.finish(False, "等待轨迹停止回执超时，推理保持锁定。")

    def _finish_pose(self, success, detail):
        request, self.pose_request = self.pose_request, None
        request.finish(success, detail)
        self._standby()

    async def _set_initial_pose(self, _request, response):
        if not self.control or self.state is not State.IDLE:
            return _result(response, False, "保存初始位姿需要启用真机控制，并处于待机状态。")
        error = self._pose_error(self.save_pose)
        if error:
            return _result(response, False, error)
        try:
            upstream = self.save_pose.call_async(Trigger.Request())
        except Exception as exc:
            return _result(response, False, f"调用保存位姿服务失败。{exc}")
        self.state = State.SAVING
        self.pose_request = DriverRequest(Future(), time.monotonic() + 5.0, upstream=upstream)
        success, detail = await self.pose_request.result
        return _result(response, success, "已保存当前关节角为初始位姿。" if success else detail)

    async def _return_home(self, _request, response):
        if not self.control or self.estopped or self.pose_request:
            return _result(response, False, "返回初始位姿需要启用真机控制、解除推理锁定并等待其他位姿操作结束。")
        if not self.ready:
            return _result(response, False, "模型输入维度未就绪，无法确定夹爪控制范围。")
        if self.state is not State.IDLE and not self.active:
            return _result(response, False, "控制节点尚未就绪，未回位。")

        # Reserve the operation across the stop RPC. Either e or b can cancel it.
        request = DriverRequest(Future(), 0.0)
        self.pose_request = request
        self.state = State.HOMING
        error = await self._stop_error(self._stop_run("return_home"))
        if self.pose_request is request:
            error = error or self._open_for_home(request)
            if error:
                self._finish_pose(False, error)
        success, detail = await request.result
        return _result(response, success, "夹爪已打开，机械臂已返回初始位姿。" if success else detail)

    def _open_for_home(self, request):
        if not self.ready:
            return "模型未就绪，未回位。"
        error = self._pose_error(self.go_home)
        if error:
            return error
        if not self.gripper.get_subscription_count():
            return "Dex1 夹爪指令订阅端未就绪，未回位。"
        feedback = self._fresh_gripper_feedback()
        if feedback is None:
            return "Dex1 夹爪反馈已过期，未回位。"
        try:
            self._send_gripper_target(1.0, feedback)
        except Exception as exc:
            return f"发送夹爪全开指令失败，未回位。错误详情：{exc}"
        request.opening_feedback = feedback
        request.deadline = time.monotonic() + 3.0
        return None

    def _pose_error(self, client):
        if self.recovery and not self._check_recovery(time.monotonic()):
            return "机械臂反馈尚未稳定。"
        if not client.service_is_ready():
            return "控制器的位姿服务未就绪。"
        if self._latest_joints(time.monotonic()) is None:
            return "正在等待最新的关节反馈。"
        return None

    def _poll_gripper_open(self, request, now):
        initial = request.opening_feedback
        feedback = self._fresh_gripper_feedback()
        if request.result.done() or self.estopped:
            error = "回位已被紧急停止请求中断。"
        elif now >= request.deadline:
            error = "等待夹爪全开超时，未回位。"
        elif not self.ready or feedback is None or (feedback.left_feedback_epoch, feedback.right_feedback_epoch) != (
            initial.left_feedback_epoch, initial.right_feedback_epoch
        ):
            error = "夹爪反馈中断或设备已重新连接，未回位。"
        elif feedback is initial or feedback.opening < 0.98:
            return
        else:
            error = self._pose_error(self.go_home)
            if not error:
                try:
                    request.upstream = self.go_home.call_async(Trigger.Request())
                except Exception as exc:
                    error = f"调用回位服务失败。错误详情：{exc}"
                else:
                    request.opening_feedback = None
                    request.deadline = now + 125.0
                    return
        self._finish_pose(False, error)

    def _set_gripper_open(self, request, response):
        if not self.control or self.state not in (State.IDLE, State.RUNNING):
            return _result(response, False, "Gripper control is disabled")
        if not self.ready:
            return _result(response, False, "模型输入维度未就绪，无法确定夹爪控制范围。")
        if self.recovery and not self._check_recovery(time.monotonic()):
            return _result(response, False, "机械臂反馈尚未稳定。")
        if self.running and self.uses_gripper:
            return _result(response, False, "Gripper is controlled by the running policy")
        if not self.gripper.get_subscription_count():
            return _result(response, False, "Dex1 command subscriber is unavailable")
        feedback = self._fresh_gripper_feedback()
        if feedback is None:
            return _result(response, False, "Dex1 feedback is unavailable or stale")
        self._send_gripper_target(1.0 if request.data else 0.0, feedback)
        return _result(response, True, "Gripper target sent")

    def _poll_driver(self, now):
        if self.ack and now >= self.ack.deadline:
            self._expire_move_stop()
        request = self.pose_request
        if request is None:
            return
        if request.opening_feedback is not None:
            self._poll_gripper_open(request, now)
            return
        if request.upstream is None:
            return
        if request.upstream.done():
            if now >= request.deadline:
                self._finish_pose(False, "等待控制器位姿服务超时。")
                return
            try:
                upstream = request.upstream.result()
            except Exception as exc:
                self._finish_pose(False, f"调用控制器位姿服务失败。错误详情：{exc}")
            else:
                self._finish_pose(upstream.success, f"控制器返回：{upstream.message}" if upstream.message else "")
        elif now >= request.deadline:
            # The caller gets a timeout, but the arm may still be moving.
            request.finish(False, "等待控制器位姿服务超时，仍在等待控制器结束操作。")


def main():
    rclpy.init()
    node = None
    executor = SingleThreadedExecutor()
    try:
        node = ControlNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
