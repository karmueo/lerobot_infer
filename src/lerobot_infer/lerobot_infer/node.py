"""同步相机、关节和夹爪观测，调度模型推理并发布预测。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
import math
from queue import Empty
from secrets import randbits
import time

from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from lerobot_interfaces.msg import InferenceStatus, PredictedAction
from lerobot_interfaces.srv import SetSession
from rm_ros_interfaces.msg import Dex1Opening
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Float32, Header, String

from .feedback import FeedbackRecovery, _closest_feedback, _fresh_sample, _fresh_stamp, _result, _stamp
from .arm_controller import JointActionSpace, within_limits
from .config import (
    IMAGE_KEY, JOINT_NAMES, PARAMETERS, PERIOD,
    SYNC_SLOP_NS, expected_output_steps, validate_execution,
)
from .model import ModelSettings
from .protocol import valid_actions
from .recording import Recorder
from .action_recording import ActionRecording
from .tcp import EpisodeStartTCPActionSpace
from .trajectory import ActionSchedule, StartupRetry
from .worker import Worker


@dataclass(frozen=True)
class PendingAction:
    request_id: int
    generation: int
    deadline: float
    overlap_steps: int
    observation_time: float
    submitted: float


class InferNode(Node):
    """在 ROS 执行器中串行处理观测和模型通知，独立定时发布轨迹。"""

    def __init__(self, *, worker_factory=Worker, request_limit=None, **node_kwargs):
        """创建节点及模型进程，定长测试可限制每回合的有效结果数。"""
        super().__init__("lerobot_infer", **node_kwargs)
        self.request_limit = request_limit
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
        self.inference_timeout = params["inference_timeout_s"]
        startup_timeout = params["model_startup_timeout_s"]
        # 200 Hz 关节反馈需覆盖图像跨机传输期间的历史，匹配仍受新鲜度和同步阈值限制。
        self.joints = deque(maxlen=64)
        self.selected_gripper_states = deque(maxlen=16)
        self.image = None
        self.history = deque(maxlen=0)
        self.running = False
        self.prepare_deadline = None
        self.session_id = self.sequence = 0
        self.previous_prediction = None
        self.recovery = None
        self.state_dim = None
        self.worker_error = None
        self.generation = self.request_id = self.used_image_stamp = 0
        self.pending = None
        self.actions = self.schedule.fifo

        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        command = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(JointState, "/joint_states", self._on_joints, sensor)
        self.create_subscription(CompressedImage, params["image_topic"], self._on_image, image_qos)
        self.create_subscription(
            Dex1Opening, f"/motion_control/{self.gripper_side}_gripper_state", self._on_gripper_state, sensor,
        )
        if self.schedule.tcp:
            self.tcp_prediction = self.create_publisher(PoseStamped, "~/predicted_tcp_pose", command)
        self.prediction = self.create_publisher(JointState, "~/predicted_joint_states", command)
        self.feedback_notice = self.create_publisher(String, "~/feedback_notice", 5)
        self.gripper_prediction = self.create_publisher(Float32, "~/predicted_gripper_opening", command)
        self.predicted_action = self.create_publisher(PredictedAction, "~/predicted_action", command)
        self.status = self.create_publisher(InferenceStatus, "~/status", command)
        self.create_service(SetSession, "~/set_session", self._set_session)
        self.create_timer(0.1, self._publish_status, clock=Clock(clock_type=ClockType.STEADY_TIME))
        settings = ModelSettings.from_params(params)
        self.adapter = settings.adapter
        # 通信线程仅触发通知，所有会话、观测和轨迹状态都在执行器中访问。
        self._worker_guard = self.create_guard_condition(self._on_worker_message)
        self._new_worker = partial(worker_factory, params["worker_python"], settings,
                                   notify=self._worker_guard.trigger)
        self.worker = self._new_worker()
        self._reaper = ThreadPoolExecutor(max_workers=1, thread_name_prefix="worker-close")
        self._closing = None
        self.record_settings = asdict(settings)
        self.recorder = Recorder(params["record_dir"]) if params["record_enabled"] else None
        self.recording = ActionRecording(self) if self.recorder else None
        self.record_error_reported = False
        if self.recorder and self.recorder.path is not None:
            self.get_logger().info(f"Recording directory: {self.recorder.path}")
        self.startup_deadline = time.monotonic() + startup_timeout
        self.create_timer(PERIOD, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"Waiting for {settings.backend} model.")

    def _publish_status(self):
        if self.context.ok():
            self.status.publish(InferenceStatus(
                stamp=self.get_clock().now().to_msg(), session_id=self.session_id,
                running=self.running, ready=self.ready, tcp=self.schedule.tcp,
                prepared=self.prepare_deadline is not None, fifo=not self.schedule.timestamp,
                feedback_lost=self.recovery is not None and not self.recovery.ready,
                uses_gripper=self.uses_gripper, gripper_motor_id=self.params["gripper_motor_id"],
                cpu=self.params["device"] == "cpu", inference_timeout_s=self.inference_timeout,
            ))

    def _set_session(self, request, response):
        if not request.session_id:
            return _result(response, False, "会话 ID 必须非零。")
        if not request.start:
            if request.session_id != self.session_id:
                return _result(response, False, "会话 ID 不匹配。")
            if self.running or self.prepare_deadline is not None:
                self._stop_run(request.reason or "stopped")
            return _result(response, True, "已停止推理。")

        if request.phase == request.COMMIT:
            if (request.session_id != self.session_id or self.prepare_deadline is None
                    or time.monotonic() >= self.prepare_deadline):
                return _result(response, False, "会话未准备、已取消或已过期。")
        elif request.phase not in (request.DIRECT, request.PREPARE):
            return _result(response, False, "未知的启动阶段。")
        elif self.running or self.prepare_deadline is not None or request.session_id == self.session_id:
            return _result(response, False, "已有会话或会话 ID 已使用。")
        return self._start_inference(request, response)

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
    def _monitor_feedback(self):
        return self.schedule.timestamp or self.schedule.tcp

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
            self._try_submit()

    def _on_gripper_state(self, msg):
        left, right = msg.left_feedback_epoch, msg.right_feedback_epoch
        if self.gripper_side == "left" and (not left or right):
            return
        if self.gripper_side == "right" and (not right or left):
            return
        # Align feedback to the camera using its ROS receipt time.
        stamp = self.get_clock().now().nanoseconds
        if stamp > 0 and 0.0 <= msg.opening <= 1.0 and (msg.left_feedback_epoch or msg.right_feedback_epoch):
            self.selected_gripper_states.append((stamp, time.monotonic(), msg))
            self._try_submit()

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
        if self.ready and self.schedule.tcp and self.params["dp_optimize"]:
            self.worker.prefetch(bytes(msg.data))

        if self.recording and self.running:
            self.recording.image(stamp, msg)
        self._try_submit()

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
            if self.recording:
                self.recording.end()
            self.recorder.put("end", generation=self.generation, reason=reason,
                              pending=self.pending.request_id if self.pending else None)
        self.generation += 1
        self.running = False
        self.prepare_deadline = None
        self.used_image_stamp = 0
        self.history.clear()
        self.schedule.clear()
        self.action_space.reset()
        self.last_tick = self.clock_offset = None
        self.previous_prediction = None
        self._publish_status()

    def _fault_run(self, message):
        self._stop_run(message)
        self.get_logger().error(message)

    def _joint_stream_error(self, now):
        """按单调时间 now 检查最新关节反馈，合格时返回 None，否则返回拒绝原因。"""
        if not self.joints:
            return "尚未收到有效的 RM75 关节反馈，请检查 /joint_states。"
        stamp, received, positions = self.joints[-1]
        # 有符号的时间差可区分消息滞后和时间戳超前。
        age_ns = self.get_clock().now().nanoseconds - stamp
        if now - received > SYNC_SLOP_NS * 1e-9 or abs(age_ns) > SYNC_SLOP_NS:
            return (f"RM75 关节反馈超时。ROS 当前时间减去消息时间戳为 {age_ns / 1e6:+.1f} ms，"
                    f"距上次接收 {(now - received) * 1000:.1f} ms，允许偏差 {SYNC_SLOP_NS / 1e6:g} ms。"
                    "请检查两端时钟同步和 /joint_states 传输延迟。")
        if not within_limits(positions):
            return "RM75 关节反馈超出关节角限制。"
        return None

    def _joint_stream_fresh(self, now):
        """返回单调时间 now 对应的最新关节反馈是否及时且在限位内。"""
        return self._joint_stream_error(now) is None

    def _lost_feedback(self, now, reason):
        self.recovery = FeedbackRecovery(now, self.generation)
        self._stop_run(reason)
        self.joints.clear()
        self.selected_gripper_states.clear()
        self.image = None
        detail = "观测反馈异常。已停止发布目标并清空轨迹，等待反馈稳定。"
        self.get_logger().warning(f"{reason}。{detail}")
        self.feedback_notice.publish(String(data=detail))

    def _reset_recovery(self, now):
        if self.recovery.ready:
            self.feedback_notice.publish(String(data="反馈再次中断，仍处于待机状态。"))
        self.recovery.update(now, 0)

    def _check_recovery(self, now):
        recovery = self.recovery
        was_ready = recovery.ready
        observation = self._observation(now) if self._joint_stream_fresh(now) else None
        if observation is None:
            self._reset_recovery(now)
            return False
        recovery.update(now, min(observation[0], self.joints[-1][0]))
        if recovery.ready and not was_ready:
            elapsed = now - recovery.lost_at
            detail = f"观测反馈已连续稳定 0.5 秒，距中断 {elapsed:.2f} 秒。"
            self.get_logger().info(detail)
            self._publish_status()
            if self.recorder:
                self.recorder.put("feedback_restored", elapsed_s=elapsed, generation=recovery.generation)
        return recovery.ready

    def _start_inference(self, request, response):
        if self.worker_error:
            return _result(response, False, f"模型运行失败。错误详情：{self.worker_error}")
        if not self.ready or self.pending:
            return _result(response, False, "正在加载模型或等待上一次推理请求结束。")
        now = time.monotonic()
        if self.recovery and not self._check_recovery(now):
            return _result(response, False, "等待反馈连续稳定 0.5 秒，恢复后请重新按 s。")
        if self._monitor_feedback:
            error = self._joint_stream_error(now)
            if error:
                return _result(response, False, error)
        if self._observation(time.monotonic()) is None:
            if self.uses_gripper:
                return _result(response, False, "正在等待最新且时间同步的关节、夹爪开度和右腕相机 JPEG 图像。")
            return _result(response, False, "正在等待最新且时间同步的关节反馈和右腕相机 JPEG 图像。")
        self.session_id = request.session_id
        if request.phase == request.PREPARE:
            # Only COMMIT may capture the episode origin or consume FIFO samples.
            self.prepare_deadline = now + 2.0
            self._publish_status()
            return _result(response, True, "会话已准备。")
        self.prepare_deadline = None
        self.generation += 1
        self.recovery = None
        self.completed_requests = 0
        self.sequence = 0
        self.running = True
        self._publish_status()
        if self.recorder:
            self.recorder.put("start", generation=self.generation, settings=self.record_settings,
                              config_path=self.config_path,
                              state_dim=self.state_dim, action_dim=self.action_dim, n_obs_steps=self.n_obs_steps,
                              session_id=self.session_id, params={**self.params, **self.record_settings})
        self._try_submit()
        if not self.running:
            return _result(response, False, "首帧观测无效，已停止推理。")
        return _result(response, True, "已开始推理。")

    def _restart_stalled_worker(self):
        # Stop publishing before any potentially blocking subprocess teardown.
        self.state_dim = None
        self._fault_run("LeRobot inference timed out, restarting worker")
        self.pending = None
        self._closing = self._reaper.submit(self.worker.close)

    def _check_worker(self, now):
        """定期检查模型进程退出、请求超时和异步重启，不等待模型响应。"""
        if self._closing is not None:
            if not self._closing.done():
                return
            closing, self._closing = self._closing, None
            self.worker = None
            try:
                closing.result()
                self.worker = self._new_worker()
                self.startup_deadline = time.monotonic() + self.params["model_startup_timeout_s"]
            except Exception as exc:
                self._worker_failed(f"Worker restart failed: {exc}")
            return
        if self.worker is None or not self.worker.outbox.empty():
            return
        if not self.worker_error and self.worker.process.poll() is not None:
            self._worker_failed("Model process exited")
        elif self.pending and now >= self.pending.deadline:
            self._restart_stalled_worker()
        elif not self.ready and not self.worker_error and now >= self.startup_deadline:
            self._worker_failed("Model startup timed out")

    def _on_worker_message(self):
        """收到模型通知时处理结果，有更新的同步观测时立即续发请求。"""
        if self.worker is None or self._closing is not None:
            return
        try:
            message = self.worker.outbox.get_nowait()
        except Empty:
            # 被替换的旧进程可能还留有一次通知。
            return
        kind = message["kind"]
        if kind == "fatal":
            self._worker_failed(message["message"])
            return
        if kind == "ready":
            if not self.worker_error:
                self._on_worker_ready(message)
            return
        self._on_worker_result(message, time.monotonic())
        self._try_submit()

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
        self._publish_status()
        self.get_logger().info(
            f"Model ready ({self.output_steps} × {self.state_dim}), n_obs_steps={n_obs_steps}, "
            f"parameters={dict(self.params, **self.record_settings)}"
        )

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

    def _checked_ros_time(self, now):
        """校验 ROS 时钟与单调时钟的偏移，跳变时结束回合并返回空值。"""
        ros_now = self.get_clock().now().nanoseconds
        offset = ros_now * 1e-9 - now
        if self.clock_offset is None:
            self.clock_offset = offset
        if self._monitor_feedback and abs(offset - self.clock_offset) > SYNC_SLOP_NS * 1e-9:
            self._fault_run("ROS clock changed relative to monotonic time")
            return None
        return ros_now

    def _tick(self):
        """按 30 Hz 监测反馈与超时并发布轨迹，推理请求由观测和结果事件驱动。"""
        now = time.monotonic()
        if self.recorder and self.recorder.error and not self.record_error_reported:
            self.get_logger().error(f"Recording failed in generation {self.generation}: {self.recorder.error}")
            self.record_error_reported = True
        if self.running and self._monitor_feedback and not self._joint_stream_fresh(now):
            self._lost_feedback(now, "RM75 joint feedback stale or invalid")
        self._check_worker(now)
        if self.prepare_deadline is not None and now >= self.prepare_deadline:
            self._stop_run("prepare_timeout")
        if not self.running:
            if self.recovery and self.ready and not self.pending:
                self._check_recovery(now)
            return
        if self._observation(now) is None:
            feedback = "joint, gripper or camera" if self.uses_gripper else "joint or camera"
            self._lost_feedback(now, f"Synchronized {feedback} feedback is stale")
            return
        if self._checked_ros_time(now) is None:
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

    def _try_submit(self):
        """模型空闲时仅提交最新完整观测，反馈尚未到齐时等待下一次事件。"""
        if not self.running or self.pending is not None:
            return
        if self.request_limit is not None and self.completed_requests >= self.request_limit:
            return
        if self.image is None or self.image[0] <= self.used_image_stamp:
            return
        # 只在回合首个请求左侧补齐。中途断帧后须等连续窗口恢复，不延长原轨迹。
        if self.used_image_stamp and len(self.history) < self.history.maxlen:
            return
        now = time.monotonic()
        if self._monitor_feedback and not self._joint_stream_fresh(now):
            return
        observation = self._observation(now)
        if observation is None:
            return
        ros_now = self._checked_ros_time(now)
        if ros_now is not None:
            self._submit_observation(observation, now, ros_now)

    def _submit_observation(self, observation, now, ros_now):
        """将同步观测打包入队，用单调时间设置截止期限，用 ROS 时间记录图像延迟。"""
        stamp, image, positions = observation
        frame = self._model_frame(stamp, positions)
        if frame is None:
            return
        jpeg = bytes(image.data)
        if not self.used_image_stamp and self.history.maxlen:
            first = dict(frame, jpeg=jpeg)
            self.history.extend([first] * self.history.maxlen)
        self.request_id += 1
        # 提交时固定重叠步数，等待结果期间 FIFO 仍会消费动作。
        pending = PendingAction(
            request_id=self.request_id, generation=self.generation,
            deadline=now + self.inference_timeout, overlap_steps=len(self.schedule.fifo),
            observation_time=stamp * 1e-9 - self.clock_offset, submitted=now,
        )
        self.pending = pending
        self.used_image_stamp = stamp
        metadata = dict(frame, request_id=pending.request_id, generation=pending.generation)
        if self.adapter.requires_seed:
            metadata["seed"] = randbits(32)
        if self.history:
            metadata["history"] = list(self.history)
        self.worker.submit(metadata, jpeg)
        if self.recorder:
            age = (ros_now - stamp) * 1e-9
            self.recorder.put("request", jpeg, **metadata, overlap_steps=pending.overlap_steps,
                              submitted=now, observed=pending.observation_time, age_ms=age * 1000,
                              feedback_offsets_ns=self.feedback_offsets)

    def _publish_action(self, now, action):
        """以发布时的最新实测关节角求解动作，校验轨迹连续性后发布预测。"""
        current = self._latest_joints(now)
        if current is None or not within_limits(current):
            self._fault_run("Current joint position exceeds RM75 limits")
            return
        try:
            target, target_tcp = self.action_space.resolve(action, current, previous=self.previous_prediction)
        except (ValueError, RuntimeError) as exc:
            self._fault_run(str(exc))
            return
        if not within_limits(target):
            self._fault_run("Predicted joint position exceeds RM75 limits")
            return
        stamp = self.get_clock().now()
        expires = stamp.nanoseconds + SYNC_SLOP_NS
        if self.schedule.timestamp:
            end = self.schedule.trajectory.end
            if time.monotonic() > end:
                self._fault_run("Prediction expired during postprocessing")
                return
            expires = min(expires, round((end + self.clock_offset) * 1e9))
        self.sequence += 1
        self.previous_prediction = target
        opening = max(0.0, min(action[-1], 1.0)) if self.uses_gripper else None
        frame = PredictedAction(
            stamp=stamp.to_msg(), valid_until=Time(nanoseconds=expires).to_msg(),
            session_id=self.session_id, sequence=self.sequence, joints=target,
            uses_gripper=self.uses_gripper, gripper_motor_id=self.params["gripper_motor_id"],
            opening=opening if opening is not None else 0.0,
        )
        self.predicted_action.publish(frame)
        if target_tcp is not None:
            msg = PoseStamped(header=Header(stamp=frame.stamp, frame_id="base_link"))
            pos, quat = msg.pose.position, msg.pose.orientation
            pos.x, pos.y, pos.z, quat.x, quat.y, quat.z, quat.w = target_tcp
            self.tcp_prediction.publish(msg)
        self.prediction.publish(JointState(
            header=Header(stamp=frame.stamp), name=list(JOINT_NAMES), position=target
        ))
        if opening is not None:
            self.gripper_prediction.publish(Float32(data=opening))
        if self.recorder:
            sample = self.active_sample
            self.recorder.put("tick", generation=self.generation, request_id=sample.request_id,
                              session_id=self.session_id, sequence=self.sequence,
                              tick=now, tick_ms=self.tick_ms, remaining_ms=sample.remaining * 1000,
                              raw=action, target=target, target_tcp=target_tcp, current=current, opening=opening)

    def destroy_node(self):
        if self.recorder:
            self._stop_run("shutdown")
            self.recorder.close()
            if self.recorder.error and not self.record_error_reported:
                self.get_logger().error(f"Recording failed: {self.recorder.error}")
        self._reaper.shutdown()
        if self.worker is not None and self._closing is None:
            self.worker.close()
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
            node.destroy_node()
        rclpy.try_shutdown()
