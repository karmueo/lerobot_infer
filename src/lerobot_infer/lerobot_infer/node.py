"""ROS gateway for status, ACT inference, and RM75/Dex1 control."""

from collections import deque
from dataclasses import dataclass, fields
import math
from queue import Empty
import time

from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.task import Future
from rm_ros_interfaces.msg import Jointpos, Stop
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, Float32, Header
from std_srvs.srv import SetBool, Trigger

from .config import (
    ACTION_STEPS, FEEDBACK_AGE, JOINT_NAMES, JOINT_SPEEDS, PARAMETERS, PERIOD, POSITION_LIMITS, SYNC_SLOP_NS,
)
from .model import ModelSettings
from .worker import Worker


def _result(response, success, message):
    response.success = success
    response.message = message
    return response


def _stamp(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def _fresh_sample(stamp, received, now, ros_now):
    return (
        now - received <= FEEDBACK_AGE
        and -SYNC_SLOP_NS <= ros_now - stamp <= FEEDBACK_AGE * 1_000_000_000
    )


@dataclass(frozen=True)
class PendingAction:
    request_id: int
    generation: int
    deadline: float


@dataclass
class DriverRequest:
    result: Future
    deadline: float
    upstream: Future | None = None
    stopping: bool = False

    def finish(self, success, message):
        if not self.result.done():
            self.result.set_result((success, message))


class InferNode(Node):
    def __init__(self, *, worker_factory=Worker, **node_kwargs):
        super().__init__("lerobot_infer", **node_kwargs)
        descriptor = ParameterDescriptor(read_only=True)
        params = {
            name: self.declare_parameter(name, default, descriptor).value
            for name, default in PARAMETERS.items()
        }
        self.control = params["control_enabled"]
        self.speed_scale = params["velocity_scale"]
        self.inference_timeout = params["inference_timeout_s"]
        self.ack_timeout = params["emergency_ack_timeout_s"]
        startup_timeout = params["model_startup_timeout_s"]
        if not all(
            math.isfinite(value) and value > 0
            for value in (self.speed_scale, self.inference_timeout, self.ack_timeout, startup_timeout)
        ) or self.speed_scale > 1:
            raise ValueError("Timeouts must be positive and velocity_scale must be in (0, 1]")
        if params["backend"] not in ("torch", "tensorrt") or params["trt_precision"] not in ("fp32", "fp16"):
            raise ValueError("Select backend torch/tensorrt and trt_precision fp32/fp16")
        device = params["device"]
        is_cuda = device == "cuda" or (device.startswith("cuda:") and device[5:].isdecimal())
        if not is_cuda and (device != "cpu" or self.control or params["backend"] != "torch"):
            raise ValueError("Select a CUDA device or use torch with device:=cpu and control_enabled:=false")

        # The single-thread executor serializes state transitions and publication.
        # Waiting service callbacks yield so replies, ticks and emergency stops keep running.
        self.service_group = ReentrantCallbackGroup()
        self.joints = deque(maxlen=16)
        self.image = None
        self.running = self.estopped = self.stop_confirmed = self.ack_ambiguous = False
        self.ready = False
        self.worker_error = None
        self.generation = self.request_id = self.used_image_stamp = 0
        self.pending = self.ack = self.pose_request = self.previous_command = self.previous_tick = None
        self.actions = deque()

        sensor = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        command = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(JointState, "/joint_states", self._on_joints, sensor)
        self.create_subscription(CompressedImage, "/usb_camera/image_raw/compressed", self._on_image, image_qos)
        self.prediction = self.create_publisher(JointState, "~/predicted_joint_states", command)
        if self.control:
            self.arm = self.create_publisher(Jointpos, "/rm_driver/movej_canfd_cmd", command)
            self.gripper = self.create_publisher(Float32, "/motion_control/gripper_command", command)
            self.emergency = self.create_publisher(Stop, "/rm_driver/emergency_stop_cmd", command)
            self.create_subscription(Bool, "/rm_driver/emergency_stop_result", self._on_emergency_result, 10)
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
        settings = ModelSettings(**{field.name: params[field.name] for field in fields(ModelSettings)})
        self.worker = worker_factory(params["worker_python"], settings)
        self.startup_deadline = time.monotonic() + startup_timeout
        self.create_timer(PERIOD, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f"Waiting for {settings.backend} model. Hardware control: {self.control}")

    def _on_joints(self, msg):
        stamp = _stamp(msg)
        if stamp <= 0 or len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        by_name = dict(zip(msg.name, msg.position))
        if all(name in by_name and math.isfinite(by_name[name]) for name in JOINT_NAMES):
            self.joints.append((stamp, time.monotonic(), [by_name[name] for name in JOINT_NAMES]))

    def _on_image(self, msg):
        stamp = _stamp(msg)
        if stamp > 0 and msg.data:
            self.image = (stamp, time.monotonic(), msg)

    def _observation(self, now):
        ros_now = self.get_clock().now().nanoseconds
        if self.image is None:
            return None
        image_stamp, image_received, image = self.image
        if not _fresh_sample(image_stamp, image_received, now, ros_now):
            return None
        matches = (
            (abs(stamp - image_stamp), positions)
            for stamp, received, positions in reversed(self.joints)
            if _fresh_sample(stamp, received, now, ros_now)
            and abs(stamp - image_stamp) <= SYNC_SLOP_NS
        )
        closest = min(matches, key=lambda match: match[0], default=None)
        if closest is None:
            return None
        _, positions = closest
        return image_stamp, image, positions

    def _latest_joints(self, now):
        ros_now = self.get_clock().now().nanoseconds
        for stamp, received, positions in reversed(self.joints):
            if _fresh_sample(stamp, received, now, ros_now):
                return positions
        return None

    def _stop_run(self):
        self.generation += 1
        self.running = False
        self.used_image_stamp = 0
        self.actions.clear()
        self.previous_command = self.previous_tick = None

    def _fault_run(self, message):
        self._stop_run()
        self.get_logger().error(message)

    def _start_inference(self, _request, response):
        if self.estopped or self.pose_request:
            return _result(response, False, "Emergency stop or pose operation is active")
        if self.running:
            return _result(response, True, "Inference is already active")
        if not self.ready or self.pending:
            return _result(response, False, self.worker_error or "Model is loading or draining an earlier request")
        if self.control and not self.arm.get_subscription_count():
            return _result(response, False, "RM75 driver command subscriber is unavailable")
        if self._observation(time.monotonic()) is None:
            return _result(response, False, "Waiting for synchronized, fresh joint states and right-wrist JPEG")
        self._stop_run()
        self.running = True
        return _result(response, True, "Inference started")

    def _stop_inference(self, _request, response):
        self._stop_run()
        return _result(response, True, "Inference stopped")

    async def _emergency_stop(self, _request, response):
        self._stop_run()
        self.estopped = True
        if not self.control:
            return _result(response, True, "Local inference emergency-stopped")
        if self.pose_request:
            self.pose_request.finish(False, "Interrupted by emergency stop")
        if self.ack:
            if self.ack.stopping:
                return _result(response, *(await self.ack.result))
            # Stop immediately, even if a release is in progress. Its untagged
            # reply can no longer be attributed to a specific command.
            self.ack.finish(False, "Release interrupted by emergency stop")
            self.ack = None
            self.ack_ambiguous = True
        self.stop_confirmed = False
        if self.ack_ambiguous:
            self.emergency.publish(Stop(state=True))
            return _result(response, False, "Stop sent; verify controller state before restarting this node")
        return _result(response, *(await self._send_emergency(True)))

    async def _clear_emergency_stop(self, _request, response):
        if not self.estopped:
            return _result(response, True, "Emergency stop is already clear")
        if not self.control:
            self.estopped = False
            return _result(response, True, "Local emergency stop cleared; idle")
        if self.ack or self.pose_request:
            return _result(response, False, "Waiting for the pending controller operation")
        if self.ack_ambiguous:
            return _result(response, False, "Check controller state before restarting this node")
        if not self.stop_confirmed:
            return _result(response, False, "A confirmed driver emergency stop is required")
        return _result(response, *(await self._send_emergency(False)))

    async def _send_emergency(self, stopping):
        # Bool results carry no request ID, so keep just one acknowledged operation.
        request = DriverRequest(Future(), time.monotonic() + self.ack_timeout, stopping=stopping)
        self.ack = request
        self.emergency.publish(Stop(state=stopping))
        return await request.result

    def _on_emergency_result(self, message):
        request = self.ack
        if request is None:
            return
        self.ack = None
        if time.monotonic() >= request.deadline:
            self.ack_ambiguous = True
            request.finish(False, "Emergency-stop driver confirmation timed out; node remains locked")
            return
        if message.data:
            if request.stopping:
                self.stop_confirmed = True
            else:
                self.estopped = self.stop_confirmed = False
        label = "Emergency stop" if request.stopping else "Emergency stop release"
        request.finish(message.data, f"{label} {'confirmed' if message.data else 'rejected by driver'}")

    async def _set_initial_pose(self, _request, response):
        if not self.control or self.running or self.estopped or self.pose_request:
            return _result(response, False, "Setting initial pose requires hardware control and idle state")
        return _result(response, *(await self._driver_pose(self.save_pose, 5.0)))

    async def _return_home(self, _request, response):
        if not self.control or self.estopped or self.pose_request:
            return _result(response, False, "Return home requires hardware control and no pending arm operation")
        self._stop_run()
        return _result(response, *(await self._driver_pose(self.go_home, 125.0)))

    async def _driver_pose(self, client, timeout):
        if not client.service_is_ready():
            return False, "Controller pose service is unavailable"
        if self._latest_joints(time.monotonic()) is None:
            return False, "Waiting for fresh arm feedback"
        upstream = client.call_async(Trigger.Request())
        request = DriverRequest(Future(), time.monotonic() + timeout, upstream=upstream)
        self.pose_request = request
        return await request.result

    def _set_gripper_open(self, request, response):
        if not self.control or self.estopped or self.pose_request:
            return _result(response, False, "Gripper control is disabled")
        if not self.gripper.get_subscription_count():
            return _result(response, False, "Dex1 command subscriber is unavailable")
        self.gripper.publish(Float32(data=1.0 if request.data else 0.0))
        return _result(response, True, "Gripper target sent")

    def _poll_driver(self, now):
        if self.ack and now >= self.ack.deadline:
            self.ack.finish(False, "Emergency-stop driver confirmation timed out; node remains locked")
            self.ack = None
            self.ack_ambiguous = True
        request = self.pose_request
        if request is None:
            return
        if request.upstream.done():
            self.pose_request = None
            try:
                upstream = request.upstream.result()
            except Exception as exc:
                request.finish(False, f"Controller pose service failed: {exc}")
            else:
                request.finish(upstream.success, upstream.message)
        elif now >= request.deadline:
            # The caller gets a timeout, but the arm may still be moving.
            request.finish(False, "Controller pose service timed out; waiting for its final result")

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
                self.ready = True
                self.get_logger().info("Model ready")
            return
        pending, self.pending = self.pending, None
        if pending is None or (
            message["request_id"], message["generation"]
        ) != (pending.request_id, pending.generation):
            self._worker_failed("Unexpected response from model worker")
            return
        if not self.running or self.generation != pending.generation:
            return
        if now >= pending.deadline:
            self._fault_run("ACT inference timed out")
            return
        if kind == "error":
            self._fault_run(message["message"])
            return
        steps = message.get("actions", [])
        if len(steps) != ACTION_STEPS or any(
            len(step) != 7 or not all(math.isfinite(q) for q in step) for step in steps
        ):
            self._fault_run("Model returned invalid joint targets")
            return
        self.actions.extend(steps)

    def _worker_failed(self, message):
        self.worker_error = message
        self.ready = False
        self.pending = None
        self._fault_run(message)

    def _tick(self):
        now = time.monotonic()
        self._poll_driver(now)
        self._poll_worker(now)
        if not self.running:
            return
        observation = self._observation(now)
        if observation is None:
            self._fault_run("Synchronized joint or camera feedback is stale")
            return
        if self.pending and now >= self.pending.deadline:
            self._fault_run("ACT inference timed out")
            return
        if self.control and not self.arm.get_subscription_count():
            self._fault_run("RM75 command subscriber lost")
            return
        if self.actions:
            self._publish_action(now, self.actions.popleft())
        # Publishing may stop the run if the command fails its joint limits.
        if self.actions or not self.running or self.pending is not None:
            return
        stamp, image, positions = observation
        if stamp <= self.used_image_stamp:
            return
        self.request_id += 1
        pending = PendingAction(self.request_id, self.generation, now + self.inference_timeout)
        self.pending = pending
        self.used_image_stamp = stamp
        self.worker.submit(
            {"request_id": pending.request_id, "generation": pending.generation, "positions": positions},
            bytes(image.data),
        )

    def _publish_action(self, now, target):
        self.prediction.publish(JointState(
            header=Header(stamp=self.get_clock().now().to_msg()), name=list(JOINT_NAMES), position=target
        ))
        if not self.control:
            return
        current = self._latest_joints(now)
        if current is None or any(
            abs(q) > limit for vector in (target, current) for q, limit in zip(vector, POSITION_LIMITS)
        ):
            self._fault_run("Current or predicted joint position exceeds RM75 limits")
            return
        previous = self.previous_command if self.previous_command is not None else current
        interval = PERIOD if self.previous_tick is None else min(now - self.previous_tick, PERIOD)
        max_steps = (speed * self.speed_scale * interval for speed in JOINT_SPEEDS)
        command = [
            q + max(-step, min(step, goal - q))
            for q, goal, step in zip(previous, target, max_steps)
        ]
        self.arm.publish(Jointpos(joint=command, dof=7, follow=False, expand=0.0))
        self.previous_command, self.previous_tick = command, now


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
            node.worker.close()
            node.destroy_node()
        rclpy.try_shutdown()
