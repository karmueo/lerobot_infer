"""ROS gateway for status, LeRobot inference, and RM75/Dex1 control."""

from collections import deque
from dataclasses import asdict, dataclass
from functools import partial
import math
from queue import Empty
from secrets import randbits
import time

from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.task import Future
from rm_ros_interfaces.msg import Dex1Opening
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, Empty as EmptyMessage, Float32, Header, String
from std_srvs.srv import SetBool, Trigger

from .arm_controller import JointActionSpace, limit_command, within_limits
from .config import (
    FEEDBACK_AGE, IMAGE_KEY, JOINT_COUNT, JOINT_NAMES, PARAMETERS, PERIOD,
    SYNC_SLOP_NS, expected_output_steps, validate_execution,
)
from .model import ModelSettings
from .protocol import valid_actions
from .recording import Recorder, aligned_frame
from .tcp import EpisodeStartTCPActionSpace
from .trajectory import ActionSchedule, StartupRetry
from .worker import Worker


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


@dataclass(frozen=True)
class PendingAction:
    request_id: int
    generation: int
    deadline: float
    overlap_steps: int
    observation_time: float
    submitted: float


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


class InferNode(Node):
    def __init__(self, *, worker_factory=Worker, **node_kwargs):
        super().__init__("lerobot_infer", **node_kwargs)
        descriptor = ParameterDescriptor(read_only=True)
        params = {
            name: self.declare_parameter(name, default, descriptor).value
            for name, default in PARAMETERS.items()
        }
        validate_execution(params)
        self.params = params
        self.config_path = self.declare_parameter("config_path", "", descriptor).value
        motor_id = params["gripper_motor_id"]
        self.gripper_side = "left" if motor_id == 1 else "right"
        self.schedule = ActionSchedule(params)
        self.action_space = (EpisodeStartTCPActionSpace(params["robot_tcp_calibration"])
                             if self.schedule.tcp else JointActionSpace())
        self.clock_offset = None
        self.last_tick = None
        self.feedback_offsets = []
        self.control = params["control_enabled"]
        self.arm_command_mode = params["arm_command_mode"]
        self.speed_scale = params["velocity_scale"]
        self.inference_timeout = params["inference_timeout_s"]
        self.ack_timeout = params["emergency_ack_timeout_s"]
        startup_timeout = params["model_startup_timeout_s"]
        # The single-thread executor serializes state transitions and publication.
        # Waiting service callbacks yield so replies, ticks and emergency stops keep running.
        self.service_group = ReentrantCallbackGroup()
        self.joints = deque(maxlen=16)
        self.aggregate_gripper_states = deque(maxlen=16)
        self.selected_gripper_states = deque(maxlen=16)
        self.image = None
        self.history = deque(maxlen=0)
        self.running = self.estopped = self.stop_confirmed = self.ack_ambiguous = False
        self.recovery = None
        self.state_dim = None
        self.worker_error = None
        self.generation = self.request_id = self.used_image_stamp = 0
        self.pending = self.ack = self.pose_request = self.previous_command = self.previous_tick = None
        self.actions = self.schedule.fifo

        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        command = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(JointState, "/joint_states", self._on_joints, sensor)
        self.create_subscription(CompressedImage, "/usb_camera/image_raw/compressed", self._on_image, image_qos)
        self.create_subscription(
            Dex1Opening, "/motion_control/gripper_feedback",
            partial(self._on_gripper_state, self.aggregate_gripper_states), sensor,
        )
        self.create_subscription(
            Dex1Opening, f"/motion_control/{self.gripper_side}_gripper_state",
            partial(self._on_gripper_state, self.selected_gripper_states, selected_only=True), sensor,
        )
        if self.schedule.tcp:
            self.tcp_prediction = self.create_publisher(PoseStamped, "~/predicted_tcp_pose", command)
        self.prediction = self.create_publisher(JointState, "~/predicted_joint_states", command)
        self.feedback_notice = self.create_publisher(String, "~/feedback_notice", 5)
        self.gripper_prediction = self.create_publisher(Float32, "~/predicted_gripper_opening", command)
        if self.control:
            try:
                if self.arm_command_mode == "canfd":
                    from rm_ros_interfaces.msg import Jointpos
                    self.arm = self.create_publisher(Jointpos, "/rm_driver/movej_canfd_cmd", command)
                else:
                    from rm_ros_interfaces.msg import Movej
                    self.movej_speed = max(1, round(self.speed_scale * 100))
                    self.arm = self.create_publisher(Movej, "/rm_driver/movej_cmd", command)
            except ImportError as exc:
                raise RuntimeError(
                    "Hardware control requires rm_ros_interfaces. Source the robot_control workspace "
                    "or select a YAML file with control_enabled: false for prediction only."
                ) from exc
            gripper_qos = QoSProfile(
                depth=1, reliability=ReliabilityPolicy.RELIABLE, lifespan=Duration(seconds=FEEDBACK_AGE)
            )
            self.aggregate_gripper = self.create_publisher(Dex1Opening, "/motion_control/gripper_target", gripper_qos)
            self.selected_gripper = self.create_publisher(Dex1Opening, f"/motion_control/{self.gripper_side}_gripper_command", gripper_qos)
            self.move_stop = self.create_publisher(EmptyMessage, "/rm_driver/move_stop_cmd", command)
            self.create_subscription(Bool, "/rm_driver/move_stop_result", self._on_move_stop_result, 10)
            self.save_pose = self.create_client(Trigger, "/robot_control/set_initial_pose")
            self.go_home = self.create_client(Trigger, "/robot_control/return_home")

        for service_type, name, callback in (
            (Trigger, "start_inference", self._start_inference),
            (Trigger, "stop_inference", self._stop_inference),
            (Trigger, "emergency_stop", self._emergency_stop),
            (Trigger, "clear_emergency_stop", self._clear_emergency_stop),
            (Trigger, "set_initial_pose", self._set_initial_pose),
            (Trigger, "return_home", self._return_home),
            (SetBool, "set_gripper_open", self._set_gripper_open),
        ):
            self.create_service(service_type, f"~/{name}", callback, callback_group=self.service_group)
        settings = ModelSettings.from_params(params)
        self.adapter = settings.adapter
        self.worker = worker_factory(params["worker_python"], settings)
        self.record_settings = asdict(settings)
        self.recorder = Recorder(params["record_dir"]) if params["record_enabled"] else None
        self.record_image = None
        self.record_opening_subscription = None
        self.record_commands = deque(maxlen=16)
        self.record_openings = deque(maxlen=16)
        self.record_error_reported = False
        if self.recorder and self.recorder.path is not None:
            self.get_logger().info(f"Recording directory: {self.recorder.path}")
        self.startup_deadline = time.monotonic() + startup_timeout
        self.create_timer(PERIOD, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"Waiting for {settings.backend} model. Hardware control: {self.control}")

    @property
    def ready(self):
        return self.state_dim is not None

    @property
    def n_obs_steps(self):
        """当前相机帧单独保存，历史队列只保留它之前的帧。"""
        return self.history.maxlen + 1

    @property
    def uses_gripper(self):
        return self.ready and self.model_gripper

    @property
    def gripper(self):
        return self.selected_gripper if self.uses_gripper else self.aggregate_gripper

    @property
    def _monitor_feedback(self):
        return self.schedule.timestamp or (self.control and self.schedule.tcp)

    def _on_joints(self, msg):
        stamp = _stamp(msg)
        if stamp <= 0 or len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        by_name = dict(zip(msg.name, msg.position))
        if all(name in by_name and math.isfinite(by_name[name]) for name in JOINT_NAMES):
            now = time.monotonic()
            if self.joints and self._monitor_feedback:
                previous_stamp, received, _ = self.joints[-1]
                if stamp <= previous_stamp:
                    return
                # Detect a gap even if a new message arrived before the next timer tick.
                if stamp - previous_stamp > SYNC_SLOP_NS or now - received > SYNC_SLOP_NS * 1e-9:
                    if self.running:
                        self._lost_feedback(now, "RM75 joint feedback interrupted")
                    elif self.recovery:
                        self._reset_recovery(now)
            self.joints.append((stamp, now, [by_name[name] for name in JOINT_NAMES]))

    def _on_gripper_state(self, samples, msg, *, selected_only=False):
        if selected_only:
            left, right = msg.left_feedback_epoch, msg.right_feedback_epoch
            if self.gripper_side == "left" and (not left or right):
                return
            if self.gripper_side == "right" and (not right or left):
                return
        # Align feedback to the camera using its ROS receipt time.
        stamp = self.get_clock().now().nanoseconds
        if stamp > 0 and 0.0 <= msg.opening <= 1.0 and (msg.left_feedback_epoch or msg.right_feedback_epoch):
            samples.append((stamp, time.monotonic(), msg))

    def _on_image(self, msg):
        stamp = _stamp(msg)
        if stamp <= 0 or not msg.data:
            return
        ros_now = self.get_clock().now().nanoseconds
        if not _fresh_stamp(stamp, ros_now):
            return
        if self.image is not None and stamp <= self.image[0]:
            # 待机时 ROS 时钟可能回拨，旧时钟的缓存不能阻止新帧进入。
            if self.running or _fresh_stamp(self.image[0], ros_now):
                return
        now = time.monotonic()
        if self.running and self.n_obs_steps > 1 and self.used_image_stamp:
            self._update_history(stamp, now)
        self.image = (stamp, now, msg)
        if self.ready and self.schedule.tcp and self.params["dp_optimize"] and (self.schedule.timestamp or self.control):
            self.worker.prefetch(bytes(msg.data))

        if self.recorder and self.running and self.control and not self.recorder.finished.is_set():
            self._flush_record_image()
            self.record_image = (stamp, bytes(msg.data))

    def _update_history(self, next_stamp, now):
        """后一帧到达时对齐前一帧，等待期间收到的反馈也可参与匹配。"""
        previous = self._observation(now)
        if previous is None or next_stamp - previous[0] > SYNC_SLOP_NS:
            self.history.clear()
            return
        stamp, image, positions = previous
        # 回合首帧已经补齐，避免用稍后收到的反馈改写同一时间戳的状态。
        if self.history and self.history[-1]["stamp_ns"] == stamp:
            return
        frame = self._model_frame(stamp, positions)
        if frame is not None:
            self.history.append(dict(frame, jpeg=bytes(image.data)))

    def _model_frame(self, stamp, measured):
        # 仅在实际提交首个请求时锁定起点。待机检查、预热及断帧恢复均不得重新定锚。
        try:
            return dict(stamp_ns=stamp, **self.action_space.observation(measured))
        except (ValueError, RuntimeError) as exc:
            self._fault_run(f"Invalid TCP observation: {exc}")
            return None

    def _record_opening(self, opening):
        if not self.uses_gripper and 0 <= opening <= 1:
            self.record_openings.append((self.get_clock().now().nanoseconds, opening))

    def _flush_record_image(self):
        """Align the previous camera frame after one frame of feedback has arrived."""
        if self.record_image is None:
            return
        stamp, jpeg = self.record_image
        self.record_image = None
        now, ros_now = time.monotonic(), self.get_clock().now().nanoseconds
        joints = _closest_feedback(self.joints, stamp, now, ros_now)
        opening = _closest_feedback(self.selected_gripper_states, stamp, now, ros_now)
        frame = aligned_frame(stamp, joints, opening, self.record_commands, self.record_openings,
                              self.action_space if self.schedule.tcp else None)
        if frame is None:
            self.recorder.put("gap", generation=self.generation)
        else:
            self.recorder.put("frame", jpeg, generation=self.generation, **frame)

    def _observation(self, now):
        ros_now = self.get_clock().now().nanoseconds
        if self.image is None:
            return None
        image_stamp, image_received, image = self.image
        if not _fresh_sample(image_stamp, image_received, now, ros_now):
            return None
        self.feedback_offsets = []
        positions = _closest_feedback(self.joints, image_stamp, now, ros_now, self.feedback_offsets)
        if positions is None:
            return None
        if self.uses_gripper:
            opening = _closest_feedback(self.selected_gripper_states, image_stamp, now, ros_now, self.feedback_offsets)
            if opening is None:
                return None
            positions = [*positions, opening.opening]
        return image_stamp, image, positions

    def _latest_joints(self, now):
        ros_now = self.get_clock().now().nanoseconds
        for stamp, received, positions in reversed(self.joints):
            if _fresh_sample(stamp, received, now, ros_now):
                return positions
        return None

    def _stop_run(self, reason="stopped"):
        if self.recorder and self.running:
            self._flush_record_image()
            self.recorder.put("end", generation=self.generation, reason=reason,
                              pending=self.pending.request_id if self.pending else None)
        self.record_commands.clear()
        self.generation += 1
        self.running = False
        self.used_image_stamp = 0
        self.history.clear()
        self.schedule.clear()
        self.action_space.reset()
        self.last_tick = self.clock_offset = None
        self.previous_command = self.previous_tick = None

    def _fault_run(self, message):
        self._stop_run(message)
        self.get_logger().error(message)

    def _joint_stream_fresh(self, now):
        if not self.joints:
            return False
        stamp, received, positions = self.joints[-1]
        age_ns = self.get_clock().now().nanoseconds - stamp
        return (now - received <= SYNC_SLOP_NS * 1e-9 and abs(age_ns) <= SYNC_SLOP_NS
                and within_limits(positions))

    def _lost_feedback(self, now, reason):
        self.recovery = FeedbackRecovery(now, self.generation)
        self._stop_run(reason)
        self.joints.clear()
        self.selected_gripper_states.clear()
        self.aggregate_gripper_states.clear()
        self.record_openings.clear()
        self.image = None
        detail = "机械臂反馈或指令连接异常。已停止发布目标并清空轨迹，等待反馈稳定。"
        self.get_logger().warning(f"{reason}。{detail}")
        self.feedback_notice.publish(String(data=detail))

    def _reset_recovery(self, now):
        if self.recovery.ready:
            self.feedback_notice.publish(String(data="反馈再次中断，仍处于待机状态。"))
        self.recovery.update(now, 0)

    def _check_recovery(self, now):
        recovery = self.recovery
        was_ready = recovery.ready
        connected = not self.control or (
            self.arm.get_subscription_count() and (not self.uses_gripper or self.gripper.get_subscription_count())
        )
        observation = self._observation(now) if connected and self._joint_stream_fresh(now) else None
        if observation is None:
            self._reset_recovery(now)
            return False
        recovery.update(now, min(observation[0], self.joints[-1][0]))
        if recovery.ready and not was_ready:
            elapsed = now - recovery.lost_at
            detail = f"反馈已连续稳定 0.5 秒，距中断 {elapsed:.2f} 秒。当前待机，确认后按 s 重新推理。"
            self.get_logger().info(detail)
            self.feedback_notice.publish(String(data=detail))
            if self.recorder:
                self.recorder.put("feedback_restored", elapsed_s=elapsed, generation=recovery.generation)
        return recovery.ready

    def _start_inference(self, _request, response):
        if self.estopped or self.pose_request:
            return _result(response, False, "推理已锁定或正在执行位姿操作。")
        if self.running:
            return _result(response, True, "推理正在运行。")
        if self.worker_error:
            return _result(response, False, f"模型运行失败。错误详情：{self.worker_error}")
        if not self.ready or self.pending:
            return _result(response, False, "正在加载模型或等待上一次推理请求结束。")
        now = time.monotonic()
        if self.recovery and not self._check_recovery(now):
            return _result(response, False, "等待反馈连续稳定 0.5 秒，恢复后请重新按 s。")
        if self._monitor_feedback and not self._joint_stream_fresh(now):
            return _result(response, False, "等待最新的 RM75 关节反馈。")
        if self.control and not self.arm.get_subscription_count():
            return _result(response, False, "RM75 驱动的运动指令订阅端未就绪。")
        if self.control and self.uses_gripper and not self.gripper.get_subscription_count():
            return _result(response, False, f"Dex1 夹爪 ID {self.params['gripper_motor_id']} 指令订阅端未就绪。")
        if self._observation(time.monotonic()) is None:
            if self.uses_gripper:
                return _result(response, False, "正在等待最新且时间同步的关节、夹爪开度和右腕相机 JPEG 图像。")
            return _result(response, False, "正在等待最新且时间同步的关节反馈和右腕相机 JPEG 图像。")
        self._stop_run()
        self.recovery = None
        self.completed_requests = 0
        self.running = True
        if self.recorder:
            self.recorder.put("start", generation=self.generation, settings=self.record_settings,
                              config_path=self.config_path,
                              state_dim=self.state_dim, action_dim=self.action_dim, n_obs_steps=self.n_obs_steps,
                              control=self.control, arm_mode=self.arm_command_mode,
                              params={**self.params, **self.record_settings})
        if not self.control:
            return _result(response, True, "已开始推理，仅发布预测。")
        devices = "RM75"
        if self.uses_gripper:
            devices += f" 和 Dex1 ID {self.params['gripper_motor_id']}"
        return _result(response, True, f"已开始推理，将向 {devices} 下发运动目标。")

    def _stop_inference(self, _request, response):
        self._stop_run()
        return _result(response, True, "已停止发布推理指令。")

    async def _emergency_stop(self, _request, response):
        self._stop_run("emergency_stop")
        self.estopped = True
        if not self.control:
            return _result(response, True, "已停止并锁定本地推理。")
        if self.pose_request:
            self.pose_request.finish(False, "位姿操作已被紧急停止请求中断。")
        if self.ack:
            return _result(response, *(await self.ack.result))
        self.stop_confirmed = False
        self.move_stop.publish(EmptyMessage())
        # Bool results carry no request ID, so late replies cannot confirm a retry.
        if self.ack_ambiguous:
            return _result(response, False, "已重发轨迹停止指令。请核对控制器状态后重启推理节点。")
        request = DriverRequest(Future(), time.monotonic() + self.ack_timeout)
        self.ack = request
        return _result(response, *(await request.result))

    def _clear_emergency_stop(self, _request, response):
        if not self.estopped:
            return _result(response, True, "推理未处于紧急停止锁定状态。")
        if self.ack or self.pose_request:
            return _result(response, False, "正在等待控制器操作结束，推理保持锁定。")
        if self.ack_ambiguous:
            return _result(response, False, "请核对控制器状态后重启推理节点。")
        if self.control and not self.stop_confirmed:
            return _result(response, False, "请先确认驱动已成功执行轨迹停止。")
        self.estopped = self.stop_confirmed = False
        return _result(response, True, "已解除推理锁定，当前处于待机状态。")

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

    async def _set_initial_pose(self, _request, response):
        if not self.control or self.running or self.estopped or self.pose_request:
            return _result(response, False, "保存初始位姿需要启用真机控制，并处于待机状态。")
        success, detail = await self._driver_pose(self.save_pose, 5.0)
        return _result(response, success, "已保存当前关节角为初始位姿。" if success else detail)

    async def _return_home(self, _request, response):
        if not self.control or self.estopped or self.pose_request:
            return _result(response, False, "返回初始位姿需要启用真机控制、解除推理锁定并等待其他位姿操作结束。")
        self._stop_run("return_home")
        error = self._pose_error(self.go_home)
        if error:
            return _result(response, False, error)
        if not self.ready:
            return _result(response, False, "模型输入维度未就绪，无法确定夹爪控制范围。")
        if not self.gripper.get_subscription_count():
            return _result(response, False, "Dex1 夹爪指令订阅端未就绪，未回位。")
        feedback = self._fresh_gripper_feedback()
        if feedback is None:
            return _result(response, False, "Dex1 夹爪反馈已过期，未回位。")
        try:
            self._send_gripper_target(1.0, feedback)
        except Exception as exc:
            return _result(response, False, f"发送夹爪全开指令失败，未回位。错误详情：{exc}")

        request = DriverRequest(Future(), time.monotonic() + 3.0, opening_feedback=feedback)
        self.pose_request = request
        success, detail = await request.result
        return _result(response, success, "夹爪已打开，机械臂已返回初始位姿。" if success else detail)

    def _pose_error(self, client):
        if self.recovery and not self._check_recovery(time.monotonic()):
            return "机械臂反馈尚未稳定。"
        if not client.service_is_ready():
            return "控制器的位姿服务未就绪。"
        if self._latest_joints(time.monotonic()) is None:
            return "正在等待最新的关节反馈。"
        return None

    async def _driver_pose(self, client, timeout):
        error = self._pose_error(client)
        if error:
            return False, error
        upstream = client.call_async(Trigger.Request())
        request = DriverRequest(Future(), time.monotonic() + timeout, upstream=upstream)
        self.pose_request = request
        return await request.result

    def _poll_gripper_open(self, request, now):
        initial = request.opening_feedback
        feedback = self._fresh_gripper_feedback()
        if request.result.done() or self.estopped:
            error = "回位已被紧急停止请求中断。"
        elif now >= request.deadline:
            error = "等待夹爪全开超时，未回位。"
        elif feedback is None or (feedback.left_feedback_epoch, feedback.right_feedback_epoch) != (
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
        self.pose_request = None
        request.finish(False, error)

    def _set_gripper_open(self, request, response):
        if not self.control or self.estopped or self.pose_request:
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

    def _fresh_gripper_feedback(self):
        samples = self.selected_gripper_states if self.uses_gripper else self.aggregate_gripper_states
        if samples:
            stamp, received, feedback = samples[-1]
            if _fresh_sample(stamp, received, time.monotonic(), self.get_clock().now().nanoseconds):
                return feedback
        return None

    def _send_gripper_target(self, opening, feedback):
        self.gripper.publish(Dex1Opening(
            opening=opening, left_feedback_epoch=feedback.left_feedback_epoch,
            right_feedback_epoch=feedback.right_feedback_epoch,
        ))
        if self.recorder:
            self._record_opening(opening)

    def _poll_driver(self, now):
        if self.ack and now >= self.ack.deadline:
            self._expire_move_stop()
        request = self.pose_request
        if request is None:
            return
        if request.opening_feedback is not None:
            self._poll_gripper_open(request, now)
            return
        if request.upstream.done():
            self.pose_request = None
            if now >= request.deadline:
                request.finish(False, "等待控制器位姿服务超时。")
                return
            try:
                upstream = request.upstream.result()
            except Exception as exc:
                request.finish(False, f"调用控制器位姿服务失败。错误详情：{exc}")
            else:
                request.finish(upstream.success, f"控制器返回：{upstream.message}" if upstream.message else "")
        elif now >= request.deadline:
            # The caller gets a timeout, but the arm may still be moving.
            request.finish(False, "等待控制器位姿服务超时，仍在等待控制器结束操作。")

    def _poll_worker(self, now):
        try:
            message = self.worker.outbox.get_nowait()
        except Empty:
            if not self.worker_error and self.worker.process.poll() is not None:
                self._worker_failed("Model process exited")
            elif not self.ready and not self.worker_error and now >= self.startup_deadline:
                self._worker_failed("Model startup timed out")
            return
        kind = message["kind"]
        if kind == "fatal":
            self._worker_failed(message["message"])
            return
        if kind == "ready":
            if not self.worker_error:
                self._on_worker_ready(message)
            return
        self._on_worker_result(message, now)

    def _on_worker_ready(self, message):
        n_obs_steps = message.get("n_obs_steps")
        if not self.adapter.accepts_obs_steps(n_obs_steps):
            self._worker_failed(f"Invalid n_obs_steps: {n_obs_steps}")
            return
        if (message.get("policy_type") != self.params["policy_type"]
                or message.get("action_space") != self.params["action_space"]
                or message.get("image_keys") != [IMAGE_KEY]
                or not self.action_space.matches(message)):
            self._worker_failed("Incompatible model observations or action space")
            return
        expected = expected_output_steps(self.params)
        if message.get("steps") != expected:
            self._worker_failed(f"Incompatible model horizon: expected {expected}, got {message.get('steps')}")
            return
        if (self.schedule.timestamp and message["uses_gripper"]
                and self.params["gripper_action_source"] == "unspecified"):
            self._worker_failed("Specify gripper_action_source for timestamp execution")
            return

        self.history = deque(maxlen=n_obs_steps - 1)
        self.output_steps = message["steps"]
        self.model_gripper = message["uses_gripper"]
        self.action_dim = message["action_dim"]
        self.state_dim = message["state_dim"]
        if message.get("model_path"):
            key = "checkpoint_path" if self.record_settings["backend"] == "torch" else "export_path"
            self.record_settings[key] = message["model_path"]
        if self.recorder and self.control and not self.uses_gripper:
            self.record_opening_subscription = self.create_subscription(
                Float32, "/motion_control/gripper_command", lambda msg: self._record_opening(msg.data), 10
            )
        self.get_logger().info(
            f"Model ready ({self.output_steps} × {self.state_dim}), n_obs_steps={n_obs_steps}, "
            f"parameters={dict(self.params, **self.record_settings)}"
        )
        if self.control:
            self.get_logger().warning("实机控制已启用，当前待机。收到开始推理请求后将下发运动目标。")

    def _on_worker_result(self, message, now):
        pending, self.pending = self.pending, None
        if pending is None or (
            message["request_id"], message["generation"]
        ) != (pending.request_id, pending.generation):
            self._worker_failed("Unexpected response from model worker")
            return
        status = message["kind"]
        steps = message.get("actions")
        error = message.get("message")
        if not self.running or self.generation != pending.generation:
            status = "late"
        elif now >= pending.deadline:
            status = "timeout"
        elif status == "actions":
            try:
                if not valid_actions(steps, self.output_steps, self.action_dim):
                    raise ValueError("Invalid policy output shape or values")
                self.schedule.accept(pending.request_id, pending.observation_time, steps, pending.overlap_steps, now)
                self.completed_requests += 1
            except StartupRetry as exc:
                status, error = "discarded", str(exc)
                self.get_logger().warning(f"Rejected request {pending.request_id}: {error}")
            except ValueError as exc:
                status, error = "rejected", str(exc)
        if self.recorder:
            received = message.get("received", now)
            timings = dict(message.get("timings", {}))
            if "worker_started" in message and "worker_finished" in message:
                timings.update(request_ipc_ms=(message["worker_started"] - pending.submitted) * 1000,
                               reply_ipc_ms=(received - message["worker_finished"]) * 1000,
                               poll_ms=(now - received) * 1000)
            self.recorder.put("result", generation=pending.generation, request_id=pending.request_id,
                              status=status, actions=steps if status != "rejected" else None, error=error,
                              received=received, polled=now, timings=timings, model_ms=message.get("model_ms"),
                              roundtrip_ms=(now - pending.submitted) * 1000)
        if status == "timeout":
            self._fault_run("LeRobot inference timed out")
        elif status not in ("actions", "late", "discarded"):
            self._fault_run(error or "Invalid worker response")

    def _worker_failed(self, message):
        self.worker_error = message
        self.state_dim = None
        self._fault_run(message)
        self.pending = None

    def _tick(self):
        now = time.monotonic()
        if self.recorder and self.recorder.error and not self.record_error_reported:
            self.get_logger().error(f"Recording failed in generation {self.generation}: {self.recorder.error}")
            self.record_error_reported = True
        self._poll_driver(now)
        if self.running and self._monitor_feedback:
            if not self._joint_stream_fresh(now):
                self._lost_feedback(now, "RM75 joint feedback stale or invalid")
            elif self.control and not self.arm.get_subscription_count():
                self._lost_feedback(now, "RM75 command subscriber lost")
        self._poll_worker(now)
        if not self.running:
            if self.recovery and self.ready and not self.estopped and not self.pending:
                self._check_recovery(now)
            return
        observation = self._observation(now)
        if observation is None:
            feedback = "joint, gripper or camera" if self.uses_gripper else "joint or camera"
            self._fault_run(f"Synchronized {feedback} feedback is stale")
            return
        if self.pending and now >= self.pending.deadline:
            self._fault_run("LeRobot inference timed out")
            return
        if self.control and not self._monitor_feedback and not self.arm.get_subscription_count():
            self._fault_run("RM75 command subscriber lost")
            return
        if self.control and self.uses_gripper and not self.gripper.get_subscription_count():
            self._fault_run("Dex1 command subscriber lost")
            return
        stamp, image, positions = observation
        ros_now = self.get_clock().now().nanoseconds
        offset = ros_now * 1e-9 - now
        if self.clock_offset is None:
            self.clock_offset = offset
        if self._monitor_feedback and abs(offset - self.clock_offset) > SYNC_SLOP_NS * 1e-9:
            self._fault_run("ROS clock changed relative to monotonic time")
            return
        self.tick_ms = None if self.last_tick is None else (now - self.last_tick) * 1000
        self.last_tick = now
        try:
            self.active_sample = self.schedule.sample(now)
        except ValueError as exc:
            self._fault_run(str(exc))
            return
        if self.active_sample:
            self._publish_action(now, self.active_sample.action)
        elif self.recorder:
            self.recorder.put("idle", generation=self.generation, tick=now, tick_ms=self.tick_ms,
                              reason="gap" if self.schedule.started else "startup")
        if not self.running or self.pending is not None or not self.schedule.due:
            return
        if stamp <= self.used_image_stamp:
            return
        # 只在回合首个请求左侧补齐。中途断帧后须等连续窗口恢复，不延长原轨迹。
        if self.used_image_stamp and len(self.history) < self.history.maxlen:
            return
        frame = self._model_frame(stamp, positions)
        if frame is None:
            return
        jpeg = bytes(image.data)
        if not self.used_image_stamp and self.history.maxlen:
            first = dict(frame, jpeg=jpeg)
            self.history.extend([first] * self.history.maxlen)
        self.request_id += 1
        age = (ros_now - stamp) * 1e-9
        observed = stamp * 1e-9 - self.clock_offset
        pending = PendingAction(self.request_id, self.generation, now + self.inference_timeout,
                                self.schedule.requested(), observed, now)
        self.pending = pending
        self.used_image_stamp = stamp
        metadata = dict(frame, request_id=pending.request_id, generation=pending.generation)
        if self.adapter.requires_seed:
            metadata["seed"] = randbits(32)
        if self.history:
            metadata["history"] = list(self.history)
        self.worker.submit(metadata, jpeg)
        if self.recorder:
            self.recorder.put("request", jpeg, **metadata, overlap_steps=pending.overlap_steps,
                              submitted=now, observed=observed, age_ms=age * 1000,
                              feedback_offsets_ns=self.feedback_offsets)

    def _publish_action(self, now, action):
        current = self._latest_joints(now)
        if current is None or not within_limits(current):
            self._fault_run("Current joint position exceeds RM75 limits")
            return
        previous = self.previous_command if self.previous_command is not None else current
        try:
            target, target_tcp = self.action_space.resolve(action, previous)
        except (ValueError, RuntimeError) as exc:
            self._fault_run(str(exc))
            return
        if target_tcp is not None:
            msg = PoseStamped(header=Header(stamp=self.get_clock().now().to_msg(), frame_id="base_link"))
            pos, quat = msg.pose.position, msg.pose.orientation
            pos.x, pos.y, pos.z, quat.x, quat.y, quat.z, quat.w = target_tcp
            self.tcp_prediction.publish(msg)
        self.prediction.publish(JointState(
            header=Header(stamp=self.get_clock().now().to_msg()), name=list(JOINT_NAMES), position=target
        ))
        gripper_target = None
        if self.uses_gripper:
            gripper_target = Float32(data=max(0.0, min(action[-1], 1.0)))
            self.gripper_prediction.publish(gripper_target)
        if self.control and gripper_target is not None:
            feedback = self._fresh_gripper_feedback()
            if feedback is None:
                self._fault_run(f"Dex1 ID {self.params['gripper_motor_id']} feedback is stale")
                return
        interval = PERIOD if self.previous_tick is None else now - self.previous_tick
        try:
            command, scale = limit_command(previous, target, interval, self.speed_scale,
                                           self.params["velocity_limit_mode"])
        except ValueError as exc:
            self._fault_run(str(exc))
            return
        if (self.control and self.schedule.tcp and self.schedule.timestamp
                and time.monotonic() > self.schedule.trajectory.end):
            self._fault_run("TCP trajectory expired during inverse kinematics")
            return
        if self.recorder:
            sample = self.active_sample
            self.recorder.put("tick", generation=self.generation, request_id=sample.request_id,
                              tick=now, tick_ms=self.tick_ms, remaining_ms=sample.remaining * 1000,
                              raw=action, target=target if target_tcp is not None else action, target_tcp=target_tcp,
                              command=command, current=current,
                              scale=scale, simulated=not self.control,
                              opening=gripper_target.data if gripper_target is not None else None)
        self.previous_command, self.previous_tick = command, now
        if not self.control:
            return
        if self.arm_command_mode == "canfd":
            message = self.arm.msg_type(joint=command, follow=False, expand=0.0, dof=JOINT_COUNT)
        else:
            message = self.arm.msg_type(
                joint=command, speed=self.movej_speed, block=False, trajectory_connect=0, dof=JOINT_COUNT
            )
        self.arm.publish(message)
        if gripper_target is not None:
            self._send_gripper_target(gripper_target.data, feedback)
        if self.recorder:
            stamp = self.get_clock().now().nanoseconds
            self.record_commands.append((stamp, list(message.joint)))
            if gripper_target is not None:
                self.record_openings.append((stamp, gripper_target.data))

    def destroy_node(self):
        if self.recorder:
            self._stop_run("shutdown")
            self.recorder.close()
            if self.recorder.error and not self.record_error_reported:
                self.get_logger().error(f"Recording failed: {self.recorder.error}")
        return super().destroy_node()


def main():
    rclpy.init()
    node = None
    executor = SingleThreadedExecutor()
    try:
        node = InferNode()
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        if node is not None:
            try:
                node.destroy_node()
            finally:
                node.worker.close()
        rclpy.try_shutdown()
