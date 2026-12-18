"""在隔离的本机 ROS 域内用模拟设备验证推理、控制和键盘交互。"""

import json
import os
import re
import runpy
from dataclasses import replace
from pathlib import Path
from queue import Queue
import time
from types import SimpleNamespace

import pytest
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.task import Future
from geometry_msgs.msg import PoseStamped
from rm_ros_interfaces.msg import Dex1Opening
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, Empty, Float32, Header, String
from std_srvs.srv import SetBool, Trigger

from lerobot_infer.config import PARAMETERS, ACTION_STEPS, CHUNK_SIZE, IMAGE_KEY, JOINT_COUNT, JOINT_NAMES
from lerobot_control.node import ControlNode
from lerobot_control.session import ControlState
from lerobot_control.config import PARAMETERS as CONTROL_PARAMETERS
from lerobot_interfaces.srv import SetSession
from lerobot_infer.action_recording import ActionRecording
from lerobot_infer.node import InferNode
from lerobot_infer.recording import Recorder


class FakeWorker:
    def __init__(self, state_dim, steps, tcp, notify):
        """模拟模型进程，入队后通知 ROS 执行器。"""
        self.notify = notify
        self.process = self
        self.outbox = Queue()
        self.steps = steps
        self.ready = dict(kind="ready", state_dim=state_dim, action_dim=state_dim, steps=steps,
                          n_obs_steps=2 if tcp else 1, policy_type="diffusion" if tcp else "act",
                          action_space="episode_start_tcp" if tcp else "joint",
                          uses_gripper=tcp or state_dim == 8, image_keys=[IMAGE_KEY])
        self.deliver(self.ready)
        self.requests = []

    def prefetch(self, jpeg):
        self.prefetched = jpeg

    def close(self):
        pass

    def poll(self):
        return None

    def submit(self, metadata, jpeg):
        self.requests.append(metadata)

    def deliver(self, message):
        """模拟通信线程完成一次响应。"""
        self.outbox.put(message)
        self.notify()

    def reply(self, target):
        """使用指定动作填充当前请求的预测结果。"""
        self.deliver(dict(self.requests[-1], kind="actions", actions=[target] * self.steps))


class RosGraph:
    def __init__(self, state_dim, params):
        self.params = params
        control = params["control_enabled"]
        driver_messages = pytest.importorskip("rm_ros_interfaces.msg") if control else None
        self.control = control
        self.state_dim = state_dim
        self.executor = SingleThreadedExecutor()
        self.robot = Node("simulated_robot")
        self.executor.add_node(self.robot)
        self.joints = self.robot.create_publisher(JointState, "/joint_states", 10)
        self.image = self.robot.create_publisher(
            CompressedImage, params.get("image_topic", PARAMETERS["image_topic"]), 10
        )
        self.aggregate_gripper_state = self.robot.create_publisher(Dex1Opening, "/motion_control/gripper_feedback", 10)
        self.side = "left" if params["gripper_motor_id"] == 1 else "right"
        self.epochs = (4, 0) if self.side == "left" else (0, 7)
        self.gripper_state = self.robot.create_publisher(Dex1Opening, f"/motion_control/{self.side}_gripper_state", 10)
        self.ack = self.robot.create_publisher(Bool, "/rm_driver/move_stop_result", 10)
        self.commands, self.predictions, self.move_stops = [], [], []
        self.aggregate_gripper, self.selected_gripper = [], []
        self.gripper_predictions = []
        self.tcp_predictions = []
        self.robot.create_subscription(PoseStamped, "/lerobot_infer/predicted_tcp_pose", self.tcp_predictions.append, 10)
        self.uses_gripper = state_dim > JOINT_COUNT or params.get("action_space") == "episode_start_tcp"
        self.gripper_feedback = 0.25
        self.saved = [0.0] * 7
        self.positions = [0.01 * i for i in range(7)]
        self.home_calls = 0
        self.home_completion = None
        self.feedback = True
        self.joint_feedback = True
        self.jpeg = b"simulated-jpeg"
        self.robot.create_subscription(JointState, "/lerobot_infer/predicted_joint_states", self.predictions.append, 10)
        self.robot.create_subscription(Float32, "/lerobot_infer/predicted_gripper_opening",
                                       self.gripper_predictions.append, 10)
        aggregate_subscription = self.robot.create_subscription(
            Dex1Opening, "/motion_control/gripper_target", self.aggregate_gripper.append, 10
        )
        selected_subscription = self.robot.create_subscription(
            Dex1Opening, f"/motion_control/{self.side}_gripper_command", self.selected_gripper.append, 10
        )
        self.gripper_subscription = selected_subscription if self.uses_gripper else aggregate_subscription
        if driver_messages is not None:
            self.robot.create_subscription(driver_messages.Movej, "/rm_driver/movej_cmd", self.commands.append, 10)
            self.robot.create_subscription(driver_messages.Jointpos, "/rm_driver/movej_canfd_cmd", self.commands.append, 10)
            self.robot.create_subscription(Empty, "/rm_driver/move_stop_cmd", self.move_stops.append, 10)
        self.robot.create_service(Trigger, "/robot_control/set_initial_pose", self.save)
        self.home_group = ReentrantCallbackGroup()
        self.robot.create_service(Trigger, "/robot_control/return_home", self.home, callback_group=self.home_group)
        self.robot.create_timer(1 / 60, self.send_observation)
        self.gateway = self.create_gateway()
        self.controller = ControlNode(parameter_overrides=[
            Parameter(k, value=v) for k, v in params.items() if k in CONTROL_PARAMETERS
        ])
        self.executor.add_node(self.controller)
        self.wait(lambda: self.controller.ready and self.controller.session.service_is_ready()
                  and self.gateway.predicted_action.get_subscription_count())
        self.clients = {}
        for name in ("start_inference", "stop_inference", "emergency_stop", "clear_emergency_stop",
                     "set_initial_pose", "return_home", "set_gripper_open"):
            srv = SetBool if name == "set_gripper_open" else Trigger
            self.clients[name] = self.robot.create_client(srv, f"/lerobot_infer/{name}")
        self.wait(lambda: all(client.service_is_ready() for client in self.clients.values()))
        self.wait(lambda: self.gateway.ready and self.gateway._observation(time.monotonic()) is not None)
        if control:
            self.wait(lambda: self.controller.arm.get_subscription_count()
                      and self.controller.move_stop.get_subscription_count()
                      and self.controller.gripper.get_subscription_count()
                      and self.controller._fresh_gripper_feedback() is not None
                      and self.ack.get_subscription_count())

    @property
    def gripper(self):
        return self.selected_gripper if self.uses_gripper else self.aggregate_gripper

    def create_gateway(self):
        tcp = self.params.get("action_space") == "episode_start_tcp"
        steps = 8 if tcp else CHUNK_SIZE
        node = InferNode(
            worker_factory=lambda _, settings, notify: FakeWorker(self.state_dim, steps, tcp, notify),
            parameter_overrides=[Parameter(key, value=value) for key, value in self.params.items() if key not in CONTROL_PARAMETERS],
        )
        self.executor.add_node(node)
        return node

    def send_observation(self):
        if self.feedback:
            header = Header(stamp=self.robot.get_clock().now().to_msg())
            if self.joint_feedback:
                self.joints.publish(JointState(header=header, name=list(reversed(JOINT_NAMES)),
                                               position=list(reversed(self.positions))))
            self.image.publish(CompressedImage(header=header, format="jpeg", data=self.jpeg))
            self.aggregate_gripper_state.publish(Dex1Opening(opening=1.0, left_feedback_epoch=4,
                                                             right_feedback_epoch=7))
            if self.gripper_feedback is not None:
                self.gripper_state.publish(Dex1Opening(opening=self.gripper_feedback,
                                                       left_feedback_epoch=self.epochs[0],
                                                       right_feedback_epoch=self.epochs[1]))

    def save(self, _req, res):
        self.saved = list(self.positions)
        res.success = True
        return res

    async def home(self, _req, res):
        self.home_calls += 1
        if self.home_completion is not None and not await self.home_completion:
            res.message = "Home interrupted by driver emergency stop"
            return res
        self.positions = list(self.saved)
        res.success = True
        res.message = "Initial pose reached"
        return res

    def wait(self, predicate, timeout=4):
        deadline = time.monotonic() + timeout
        while not predicate():
            assert rclpy.ok() and time.monotonic() < deadline, "ROS condition timed out"
            self.executor.spin_once(timeout_sec=0.01)

    def call(self, name, data=None):
        request = Trigger.Request() if data is None else SetBool.Request(data=data)
        return self.clients[name].call_async(request)

    def result(self, future):
        self.wait(future.done)
        return future.result()

    def close(self):
        self.executor.shutdown()
        if self.controller is not None:
            self.controller.destroy_node()
        self.gateway.destroy_node()
        self.robot.destroy_node()


@pytest.fixture
def state_dim():
    return JOINT_COUNT


@pytest.fixture
def arm_command_mode():
    return "movej"


@pytest.fixture
def recording(request, tmp_path, monkeypatch):
    mode = getattr(request, "param", None)
    if mode:
        parent = tmp_path / "recordings"
        monkeypatch.chdir(tmp_path)
        if mode != "disabled":
            monkeypatch.setitem(PARAMETERS, "record_enabled", True)
        if mode != "default":
            monkeypatch.setitem(PARAMETERS, "record_dir", str(parent))
        if mode == "slow":
            # The consumer cannot drain its queue while the disk is stalled.
            monkeypatch.setattr(Recorder, "_write", lambda self: self.finished.wait())
        elif mode == "disk_error":
            parent.write_text("Not a directory")
        elif mode != "disabled" and not os.environ.get("HANDUMI_PYTHON"):
            pytest.importorskip("av")
            pytest.importorskip("pyarrow")
    return mode


@pytest.fixture
def motor_id():
    return PARAMETERS["gripper_motor_id"]


def launch_params(filename=None, *extra):
    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    root = Path(__file__).resolve().parents[2] / "lerobot_infer"
    launch = runpy.run_path(str(root / "launch/lerobot_infer.launch.py"))
    argv = [] if filename is None else [f"config:={root / 'config' / filename}"]
    context = LaunchContext(argv=argv + list(extra))
    context.launch_configurations.update(arg.split(":=", 1) for arg in context.argv)
    for action in launch["generate_launch_description"]().entities:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    return launch["_parameters"](context)


def test_launch_requires_only_config(monkeypatch, tmp_path, control_yaml):
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="config"):
        launch_params()
    for arg in ("experiment:=T4", "control_enabled:=false", "checkpoint_path:=x", "config:=other.yaml", "typo:=1"):
        with pytest.raises(ValueError, match="config"):
            launch_params(control_yaml, arg)
    params = launch_params(control_yaml)
    assert params["config_path"].endswith("/act_joints.yaml")
    assert params["execution_mode"] == "timestamp"


@pytest.fixture
def graph(request, monkeypatch, tmp_path, state_dim, arm_command_mode, recording, motor_id, control_yaml):
    monkeypatch.setitem(PARAMETERS, "checkpoint_path", "fake-model")
    monkeypatch.setitem(PARAMETERS, "gripper_motor_id", motor_id)
    monkeypatch.setenv("ROS_DOMAIN_ID", "107")
    monkeypatch.delenv("ROS_STATIC_PEERS", raising=False)
    monkeypatch.delenv("FASTRTPS_DEFAULT_PROFILES_FILE", raising=False)
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.delenv("ROS_AUTOMATIC_DISCOVERY_RANGE", raising=False)
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    rclpy.init()
    setup = None
    try:
        if request.param in ("tcp_preview", "tcp_control", "tcp_fifo"):
            from lerobot_infer import tcp

            class Solver:
                def forward(self, joints):
                    return tcp._transform(joints[:3], tcp._rotation(joints[3:6]))

                def inverse(self, flange, seed):
                    return [*flange[:3, 3].tolist(), *tcp._rotvec(flange[:3, :3]).tolist(), seed[-1]]

            monkeypatch.setattr(tcp, "RM75Kinematics", Solver)
            calibration = tmp_path / "tool.yaml"
            calibration.write_text("T_end_tcp: [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]")
            control = request.param != "tcp_preview"
            params = dict(launch_params("dp_tcp.yaml"), robot_tcp_calibration=str(calibration),
                          execution_mode="timestamp" if request.param == "tcp_control" else "fifo", control_enabled=control,
                          record_enabled=False)
        elif request.param == "act_joints.yaml":
            monkeypatch.chdir(tmp_path)
            params = dict(launch_params(control_yaml), control_enabled=True, velocity_scale=0.25)
        else:
            params = dict(control_enabled=request.param, arm_command_mode=arm_command_mode, velocity_limit_mode="per_joint",
                          gripper_motor_id=motor_id, emergency_ack_timeout_s=0.18)
        setup = RosGraph(state_dim, params)
        yield setup
    finally:
        if setup is not None:
            setup.close()
        rclpy.try_shutdown()


@pytest.mark.parametrize("graph", ["act_joints.yaml"], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_t4_keyboard_start_and_stop(graph, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "infer_karboard"))
    from infer_karboard.node import KeyboardNode

    node = graph.gateway
    assert graph.controller.control and node.gripper_side == "left" and graph.controller.arm_command_mode == "canfd"
    assert node.schedule.timestamp
    assert graph.controller.params["velocity_limit_mode"] == "uniform" and node.output_steps == 50
    reader, writer = os.pipe()
    keyboard = KeyboardNode(reader)
    graph.executor.add_node(keyboard)
    try:
        graph.wait(lambda: all(keyboard.clients_by_key[k].service_is_ready() for k in (b"s", b"e", b"h")))
        assert not (node.running or node.worker.requests or graph.commands or graph.gripper)
        os.write(writer, b"s")
        graph.wait(lambda: node.pending is not None)
        assert node.worker.requests[0]["positions"] == [*graph.positions, 0.25]
        node.worker.reply([0.2] * JOINT_COUNT + [0.625])
        graph.wait(lambda: graph.commands and graph.selected_gripper)
        first = graph.commands[0]
        assert not first.follow and first.dof == 7
        scale = (3.14 * 0.25 / 30) / 0.2
        assert list(first.joint) == pytest.approx([q + (0.2 - q) * scale for q in graph.positions])
        grip = graph.selected_gripper[0]
        assert (grip.opening, grip.left_feedback_epoch, grip.right_feedback_epoch) == (0.625, 4, 0)
        assert not graph.aggregate_gripper
        graph.wait(lambda: node.pending is not None)
        os.write(writer, b"e")
        graph.wait(lambda: not node.running)
        assert node.schedule.trajectory is None
        node.worker.reply([0.1] * JOINT_COUNT + [0.125])
        graph.wait(lambda: node.pending is None)
        assert node.schedule.trajectory is None and all(g.opening == 0.625 for g in graph.selected_gripper)
        responses = []
        monkeypatch.setattr(keyboard, "_report_response", lambda label, future: responses.append(future.result()))
        os.write(writer, b"H")
        graph.wait(lambda: graph.selected_gripper[-1].opening == 1.0)
        assert graph.home_calls == 0
        graph.gripper_feedback = 1.0
        graph.wait(lambda: responses)
        assert responses[0].success and graph.home_calls == 1
    finally:
        graph.executor.remove_node(keyboard)
        keyboard.destroy_node()
        os.close(reader)
        os.close(writer)


@pytest.mark.parametrize("graph", ["act_joints.yaml"], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
@pytest.mark.parametrize("outage", [1.0, 3.0])
def test_t4_joint_outage_requires_fresh_start(graph, outage):
    node = graph.gateway
    notices = []
    graph.robot.create_subscription(String, "/lerobot_infer/feedback_notice", notices.append, 5)
    graph.wait(lambda: node.feedback_notice.get_subscription_count() > 0)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.worker.reply([0.1] * JOINT_COUNT + [0.625])
    graph.wait(lambda: graph.commands and graph.gripper and node.pending is not None)
    graph.joint_feedback = False
    lost = time.monotonic()
    graph.wait(lambda: not node.running, timeout=0.5)
    assert node.schedule.trajectory is None and graph.controller.previous_command is None
    node.worker.reply([0.2] * JOINT_COUNT + [0.95])
    graph.wait(lambda: node.pending is None)
    assert not graph.result(graph.call("start_inference")).success
    assert not graph.result(graph.call("set_gripper_open", True)).success
    counts = len(graph.commands), len(graph.gripper)
    graph.wait(lambda: time.monotonic() - lost >= outage)
    assert not graph.controller.recovery.ready and not node.running
    graph.positions = [-0.4] * 7
    graph.gripper_feedback = 0.4
    graph.joint_feedback = True
    graph.wait(lambda: graph.controller.recovery.since is not None)
    assert not graph.result(graph.call("start_inference")).success
    if outage == 3.0:
        graph.joint_feedback = False
        graph.wait(lambda: graph.controller.recovery.since is None)
        graph.joint_feedback = True
    graph.wait(lambda: graph.controller.recovery.ready and len(notices) >= 2)
    graph.wait(lambda: any("按 s" in msg.data for msg in notices) and graph.controller.recovery.ready)
    assert "清空轨迹" in notices[0].data
    assert not node.running and (len(graph.commands), len(graph.gripper)) == counts
    assert len(node.worker.requests) == 2
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    assert node.recovery is None
    assert node.worker.requests[-1]["positions"] == pytest.approx([*graph.positions, 0.4])
    node.worker.reply([0.0] * JOINT_COUNT + [0.45])
    graph.wait(lambda: len(graph.commands) > counts[0] and len(graph.gripper) > counts[1])
    assert graph.commands[counts[0]].joint[0] == pytest.approx(-0.4 + 3.14 * 0.25 / 30)
    assert graph.gripper[counts[1]].opening == pytest.approx(0.45)
    assert graph.result(graph.call("stop_inference")).success


@pytest.mark.parametrize("graph", ["act_joints.yaml"], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_t4_cold_start_withholds_both_targets_until_fresh_reply(graph):
    node = graph.gateway
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    stamp = node.used_image_stamp
    node.pending = replace(node.pending, observation_time=time.monotonic() - 0.75 * node.schedule.horizon / 30)
    node.worker.reply([0.2] * JOINT_COUNT + [0.8])
    graph.wait(lambda: len(node.worker.requests) == 2)
    assert node.used_image_stamp > stamp and node.completed_requests == 0
    assert not (graph.commands or graph.gripper or graph.predictions or graph.gripper_predictions)
    node.worker.reply([0.1] * JOINT_COUNT + [0.25])
    graph.wait(lambda: graph.commands and graph.gripper)
    assert node.completed_requests == 1 and graph.gripper[0].opening == 0.25
    assert graph.result(graph.call("stop_inference")).success


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_actuation_and_home(graph):
    assert graph.result(graph.call("set_initial_pose")).success
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: len(graph.gateway.worker.requests) == 1)
    assert graph.gateway.worker.requests[0]["positions"] == graph.positions
    graph.gateway.worker.reply([0.5] * 7)
    graph.wait(lambda: graph.commands and graph.predictions)
    assert graph.robot.count_publishers("/rm_driver/movej_canfd_cmd") == 0
    assert graph.predictions[0].name == list(JOINT_NAMES)
    assert list(graph.predictions[0].position) == [0.5] * 7
    first = graph.commands[0]
    assert first.dof == 7 and len(first.joint) == 7
    assert first.speed == 25 and not first.block and first.trajectory_connect == 0
    assert first.joint[0] == pytest.approx(3.14 * 0.25 / 30)
    assert graph.result(graph.call("set_gripper_open", True)).success
    graph.wait(lambda: graph.gripper and graph.gripper[-1].opening == 1.0)
    assert graph.result(graph.call("set_gripper_open", False)).success
    graph.wait(lambda: graph.gripper[-1].opening == 0.0)
    graph.wait(lambda: len(graph.gateway.worker.requests) == 2)
    assert graph.result(graph.call("return_home")).success
    graph.wait(lambda: graph.gripper[-1].opening == 1.0)
    count = len(graph.commands)
    graph.gateway.worker.reply([0.2] * 7)
    graph.wait(lambda: graph.gateway.pending is None)
    assert len(graph.commands) == count and not graph.gateway.running
    assert graph.home_calls == 1

    graph.executor.remove_node(graph.gateway)
    graph.gateway.destroy_node()
    graph.positions = [0.5] * 7
    graph.gateway = graph.create_gateway()
    graph.wait(lambda: graph.gateway.ready and graph.controller.go_home.service_is_ready() and graph.gateway.joints
               and graph.controller._fresh_gripper_feedback() is not None)
    assert graph.result(graph.call("return_home")).success
    assert graph.positions == graph.saved and graph.home_calls == 2


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
@pytest.mark.parametrize("arm_arrived, dex1_available", [(True, True), (False, True), (True, False)])
def test_return_home_opens_dex1_before_arm_moves(graph, arm_arrived, dex1_available):
    if not dex1_available:
        graph.robot.destroy_subscription(graph.gripper_subscription)
        graph.wait(lambda: not graph.controller.gripper.get_subscription_count())
        result = graph.result(graph.call("return_home"))
        assert not result.success and "Dex1" in result.message
        assert graph.home_calls == 0
        return

    graph.home_completion = Future()
    home = graph.call("return_home")
    graph.wait(lambda: graph.gripper)
    assert not graph.result(graph.call("set_gripper_open", True)).success
    assert not graph.result(graph.call("return_home")).success
    assert graph.home_calls == 0
    graph.gripper_feedback = 0.99
    graph.wait(lambda: graph.home_calls == 1)
    graph.home_completion.set_result(arm_arrived)
    assert graph.result(home).success == arm_arrived
    assert [(message.opening, message.left_feedback_epoch, message.right_feedback_epoch)
            for message in graph.gripper] == [(1.0, *graph.epochs)]
    assert not graph.aggregate_gripper


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
@pytest.mark.parametrize("reason", ["lost", "timeout", "estop", "reconnect"])
def test_return_home_aborts_while_opening(graph, reason):
    home = graph.call("return_home")
    graph.wait(lambda: graph.gripper)
    if reason == "lost":
        graph.gripper_feedback = None
    elif reason == "timeout":
        graph.controller.pose_request.deadline = time.monotonic()
    elif reason == "reconnect":
        graph.epochs = (5, 0)
        graph.gripper_feedback = 1.0
    else:
        stop = graph.call("emergency_stop")
        graph.wait(lambda: graph.move_stops)
        graph.ack.publish(Bool(data=True))
        assert graph.result(stop).success
    assert not graph.result(home).success
    graph.gripper_feedback = 1.0
    graph.wait(lambda: graph.controller.pose_request is None and graph.controller._fresh_gripper_feedback()
               and graph.controller._fresh_gripper_feedback().opening == 1.0)
    assert graph.home_calls == 0


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_return_home_without_model_does_not_select_a_gripper(graph):
    graph.gateway.state_dim = None
    graph.wait(lambda: not graph.controller.ready)
    result = graph.result(graph.call("return_home"))
    assert not result.success and "模型输入维度未就绪" in result.message
    assert graph.home_calls == 0
    assert not (graph.selected_gripper or graph.aggregate_gripper)


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
@pytest.mark.parametrize("arm_command_mode", ["movej", "canfd"])
@pytest.mark.parametrize("motor_id", [1, 0])
def test_policy_controls_gripper_with_arm(graph, arm_command_mode):
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    assert graph.gateway.worker.requests[0]["positions"] == [*graph.positions, 0.25]
    assert not graph.result(graph.call("set_gripper_open", True)).success

    graph.gateway.worker.reply([0.2] * JOINT_COUNT + [0.625])
    graph.wait(lambda: graph.commands and graph.predictions and graph.gripper and graph.gripper_predictions)
    assert graph.commands[0].dof == len(graph.commands[0].joint) == JOINT_COUNT
    if arm_command_mode == "canfd":
        assert not graph.commands[0].follow and graph.commands[0].expand == 0
        assert graph.commands[0].joint[0] == pytest.approx(3.14 * 0.25 / 30)
        assert graph.robot.count_publishers("/rm_driver/movej_cmd") == 0
    assert list(graph.predictions[0].position) == [0.2] * JOINT_COUNT
    assert graph.gripper[0].opening == graph.gripper_predictions[0].data == 0.625
    assert (graph.gripper[0].left_feedback_epoch, graph.gripper[0].right_feedback_epoch) == graph.epochs
    assert not graph.aggregate_gripper

    graph.robot.destroy_subscription(graph.gripper_subscription)
    graph.wait(lambda: not graph.gateway.running and not graph.controller.gripper.get_subscription_count())
    assert not graph.result(graph.call("start_inference")).success


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_policy_requires_synchronized_gripper_feedback(graph):
    graph.gripper_feedback = None
    graph.wait(lambda: graph.gateway._observation(time.monotonic()) is None)
    graph.gripper_state.publish(Dex1Opening(opening=0.75, right_feedback_epoch=7))
    result = graph.result(graph.call("start_inference"))
    assert not result.success and "夹爪开度" in result.message

    graph.gripper_feedback = 0.0
    graph.wait(lambda: graph.gateway._observation(time.monotonic()) is not None)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    assert graph.gateway.worker.requests[0]["positions"] == [*graph.positions, 0.0]
    graph.gripper_feedback = None
    graph.wait(lambda: not graph.gateway.running)
    graph.gateway.worker.reply([0.2] * JOINT_COUNT + [0.5])
    graph.wait(lambda: graph.gateway.pending is None)
    assert not (graph.commands or graph.gripper)


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_stop_and_emergency_acknowledgement(graph):
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    assert graph.result(graph.call("stop_inference")).success
    graph.gateway.worker.reply([0.2] * 7)
    graph.wait(lambda: graph.gateway.pending is None)
    assert not (graph.commands or graph.move_stops or graph.predictions)

    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    stop = graph.call("emergency_stop")
    graph.wait(lambda: len(graph.move_stops) == 1)
    assert not stop.done()
    assert not graph.result(graph.call("clear_emergency_stop")).success
    graph.gateway.worker.reply([0.2] * 7)
    graph.ack.publish(Bool(data=True))
    assert graph.result(stop).success
    assert not graph.result(graph.call("start_inference")).success
    assert not graph.result(graph.call("set_gripper_open", True)).success
    assert not graph.result(graph.call("return_home")).success
    assert graph.result(graph.call("clear_emergency_stop")).success
    assert not (graph.commands or graph.predictions or graph.gateway.running)
    assert len(graph.move_stops) == 1
    assert graph.robot.count_publishers("/rm_driver/emergency_stop_cmd") == 0
    graph.wait(lambda: graph.gateway.pending is None)
    assert graph.result(graph.call("start_inference")).success


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_stop_rejection_and_timeout(graph):
    stop = graph.call("emergency_stop")
    graph.wait(lambda: len(graph.move_stops) == 1)
    graph.ack.publish(Bool(data=False))
    assert not graph.result(stop).success
    assert not graph.result(graph.call("clear_emergency_stop")).success
    assert not graph.result(graph.call("emergency_stop")).success
    graph.wait(lambda: len(graph.move_stops) == 2)
    graph.ack.publish(Bool(data=True))  # Late, untagged reply.
    assert not graph.result(graph.call("clear_emergency_stop")).success
    assert not graph.result(graph.call("start_inference")).success
    assert graph.controller.estopped
    assert not graph.result(graph.call("emergency_stop")).success
    graph.wait(lambda: len(graph.move_stops) == 3)


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_emergency_stop_preempts_running_home(graph):
    graph.home_completion = Future()
    home = graph.call("return_home")
    graph.wait(lambda: graph.home_calls == 1)
    assert not home.done()
    assert not graph.result(graph.call("start_inference")).success
    assert not graph.result(graph.call("set_gripper_open", True)).success
    stop = graph.call("emergency_stop")
    graph.wait(lambda: graph.move_stops)
    assert not graph.result(home).success
    graph.ack.publish(Bool(data=True))
    assert graph.result(stop).success
    assert not graph.result(graph.call("clear_emergency_stop")).success
    graph.home_completion.set_result(True)  # The driver's success can arrive after cancellation.
    graph.wait(lambda: graph.controller.pose_request is None)
    assert graph.result(graph.call("clear_emergency_stop")).success
    assert not (graph.commands or graph.gateway.running)
    assert [msg.opening for msg in graph.gripper] == [1.0]


@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("reply_after_ticks", [2, 5, 7])
def test_prefetch_skips_overlapping_actions(graph, monkeypatch, reply_after_ticks):
    """FIFO 在提交时记录重叠长度，响应早晚不影响动作顺序。"""
    gateway = graph.gateway
    assert graph.result(graph.call("start_inference")).success
    worker = gateway.worker
    published = []
    overlap = ACTION_STEPS // 2

    def reply(first):
        """返回从 first 开始的可辨识动作序列。"""
        actions = [[float(i)] * JOINT_COUNT for i in range(first, first + worker.steps)]
        worker.deliver(dict(worker.requests[-1], kind="actions", actions=actions))
        gateway._on_worker_message()

    # 固定最后使用的图像，直到指定数量的动作已发布才送入新帧。
    gateway.image = (gateway.used_image_stamp, time.monotonic(), CompressedImage(data=b"jpeg"))
    monkeypatch.setattr(gateway, "_publish_action", lambda now, action: published.append(action[0]))
    reply(0)
    for _ in range(ACTION_STEPS - overlap):
        gateway._tick()
    gateway._on_image(CompressedImage(header=Header(stamp=gateway.get_clock().now().to_msg()), data=b"jpeg"))
    assert gateway.pending.overlap_steps == overlap
    for _ in range(reply_after_ticks):
        gateway._tick()
    assert len(worker.requests) == 2
    assert len(published) == ACTION_STEPS - overlap + min(reply_after_ticks, overlap)
    reply(ACTION_STEPS - overlap)
    for _ in range(len(gateway.actions)):
        gateway._tick()
    assert published == list(range(2 * ACTION_STEPS - overlap))


@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("state_dim", [7, 8])
def test_prediction_only(graph, state_dim):
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    targets = [0.2] * JOINT_COUNT
    if state_dim > JOINT_COUNT:
        targets.append(1.2)
    graph.gateway.worker.reply(targets)
    graph.wait(lambda: graph.predictions)
    if state_dim > JOINT_COUNT:
        graph.wait(lambda: graph.gripper_predictions)
        assert graph.gripper_predictions[0].data == 1.0
    assert graph.result(graph.call("emergency_stop")).success
    assert not graph.result(graph.call("set_gripper_open", True)).success
    assert not graph.result(graph.call("return_home")).success
    assert not graph.result(graph.call("set_initial_pose")).success
    assert graph.result(graph.call("clear_emergency_stop")).success
    assert not (graph.commands or graph.gripper or graph.move_stops)
    assert graph.robot.count_publishers("/rm_driver/move_stop_cmd") == 0
    assert graph.robot.count_publishers("/rm_driver/movej_cmd") == 0
    assert graph.robot.count_publishers("/rm_driver/movej_canfd_cmd") == 0
    assert graph.robot.count_publishers("/motion_control/gripper_target") == 0
    assert graph.robot.count_publishers("/motion_control/left_gripper_command") == 0
    assert graph.robot.count_publishers("/motion_control/right_gripper_command") == 0


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [7, 8])
def test_stale_feedback_and_outside_limits(graph, state_dim):
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    gripper_action = [0.5] if state_dim > JOINT_COUNT else []
    graph.gateway.worker.reply([5.0] * JOINT_COUNT + gripper_action)
    graph.wait(lambda: not graph.gateway.running and not graph.controller.running)
    if graph.gateway.pending:
        # 发布时才检测到越限，独立的推理循环可能已经发起下一次请求。
        graph.gateway.worker.reply([0.2] * JOINT_COUNT + gripper_action)
        graph.wait(lambda: graph.gateway.pending is None)
    assert not (graph.commands or graph.gripper)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    graph.feedback = False
    graph.wait(lambda: not graph.gateway.running)
    graph.gateway.worker.reply([0.2] * JOINT_COUNT + gripper_action)
    graph.wait(lambda: graph.gateway.pending is None)
    assert not (graph.commands or graph.gripper)


@pytest.mark.parametrize("graph,state_dim", [(False, 8), (True, 7), (True, 8)], indirect=["graph"])
@pytest.mark.parametrize("recording", ["enabled"], indirect=True)
def test_recording_sessions_and_late_results(graph, state_dim):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    graph.jpeg = cv2.imencode(".jpg", np.zeros((32, 48, 3), dtype=np.uint8))[1].tobytes()
    graph.gripper_feedback = 0.25
    node = graph.gateway
    graph.wait(lambda: bytes(node.image[2].data) == graph.jpeg)
    if graph.control and state_dim == 7:
        assert graph.result(graph.call("set_gripper_open", True)).success
        graph.wait(lambda: bool(node.recording.openings))
    for _ in range(2):
        assert graph.result(graph.call("start_inference")).success
        graph.wait(lambda: node.pending is not None)
        node.worker.reply([0.4] * state_dim)
        graph.wait(lambda: node.pending is not None and node.pending.overlap_steps > 0)
        if graph.control:
            # 在途请求不代表已有控制回执，独立等待足够的图像与已发布动作对齐。
            graph.wait(lambda: node.recording.last_sequence >= 4)
        stop = graph.call("emergency_stop")
        if graph.control:
            graph.wait(lambda: graph.controller.ack is not None)
            graph.ack.publish(Bool(data=True))
        assert graph.result(stop).success
        node.worker.reply([0.1] * state_dim)
        graph.wait(lambda: node.pending is None)
        assert graph.result(graph.call("clear_emergency_stop")).success
    node.recorder.close()
    assert not node.recorder.error
    folder = node.recorder.path
    log = [json.loads(line) for line in (folder / "diagnostics/events.jsonl").read_text().splitlines()]
    requests = [e for e in log if e["kind"] == "request"]
    assert [e["positions"] for e in requests] == [r["positions"] for r in node.worker.requests]
    assert all((folder / "diagnostics" / e["jpeg"]).read_bytes() == graph.jpeg for e in requests)
    assert [e["status"] for e in log if e["kind"] == "result"] == ["actions", "late"] * 2
    assert [e["reason"] for e in log if e["kind"] == "end"] == ["emergency_stop"] * 2
    assert (folder / "raw/meta/info.json").exists() == graph.control
    if graph.control:
        assert len({e["generation"] for e in log if e["kind"] == "episode"}) == 2
        graph.robot.destroy_subscription(graph.gripper_subscription)
        graph.wait(lambda: graph.controller.gripper.get_subscription_count() == 0)
        assert not graph.result(graph.call("set_gripper_open", True)).success


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("recording", ["slow", "disk_error"], indirect=True)
def test_recording_failure_keeps_actuating(graph, recording):
    node = graph.gateway
    node.inference_timeout = 8.0
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    if recording == "slow":
        for i in range(65):
            node.recorder.put("request", request_id=i, generation=node.generation)
    graph.wait(lambda: node.record_error_reported, timeout=7)
    node.worker.reply([0.1] * JOINT_COUNT)
    graph.wait(lambda: graph.commands)
    assert node.running

@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("recording", ["default", "disabled"], indirect=True)
def test_recording_switch_and_default_path(graph, recording, tmp_path):
    recorder = graph.gateway.recorder
    if recording == "disabled":
        assert recorder is None
        assert not (tmp_path / "recordings").exists()
    else:
        assert recorder.path.parent == tmp_path / "outputs"
        assert re.fullmatch(r"infer_record_\d{8}_\d{6}_[a-z0-9_]+", recorder.path.name)
        recorder.close()
        assert (recorder.path / "diagnostics/events.jsonl").is_file()


@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("state_dim", [7])
def test_timestamp_start_with_delayed_joint_stamp(graph, state_dim):
    """用模拟 ROS 图和七轴状态验证刚收到的旧时间戳会阻止启动并给出诊断。"""
    from lerobot_infer.trajectory import ActionSchedule

    node = graph.gateway
    node.schedule = ActionSchedule(dict(PARAMETERS, execution_mode="timestamp"))
    # 模拟相机与关节同步，但发布端时间落后本机 65 ms。
    stamp = node.get_clock().now().nanoseconds - 65_000_000
    now = time.monotonic()
    node.image = (stamp, now, CompressedImage())
    node.joints.clear()
    node.joints.append((stamp, now, [0.0] * state_dim))
    assert node._observation(now) is not None
    result = node._set_session(SetSession.Request(session_id=1, start=True), SetSession.Response())
    assert not result.success and not node.running
    assert "消息时间戳" in result.message and "距上次接收" in result.message
    assert "50 ms" in result.message


@pytest.mark.parametrize("graph,state_dim", [(False, 7), (False, 8)], indirect=["graph"])
@pytest.mark.parametrize("recording", ["enabled"], indirect=True)
def test_timestamp_prediction_diagnostics(graph, state_dim):
    from lerobot_infer.trajectory import ActionSchedule

    node = graph.gateway
    node.schedule = ActionSchedule(dict(PARAMETERS, execution_mode="timestamp", velocity_limit_mode="uniform"))
    node.output_steps = 50
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    request = node.worker.requests[-1]
    node.worker.deliver(dict(request, kind="actions", actions=[[0.01 * i] * state_dim for i in range(50)]))
    graph.wait(lambda: len(graph.predictions) >= 2)
    assert graph.result(graph.call("stop_inference")).success
    assert node.schedule.trajectory is None
    node.recorder.close()
    events = [json.loads(line) for line in (node.recorder.path / "diagnostics/events.jsonl").read_text().splitlines()]
    ticks = [e for e in events if e["kind"] == "tick"]
    assert ticks and all("command" not in e and len(e["target"]) == 7 for e in ticks)
    assert ticks[0]["remaining_ms"] > ticks[1]["remaining_ms"]
    assert not (graph.commands or graph.gripper or graph.move_stops)
    assert graph.robot.count_publishers("/rm_driver/movej_canfd_cmd") == 0


@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_camera_rejects_bad_timestamps_and_recovers(graph, monkeypatch):
    node = graph.gateway
    node.image = None
    now = 100_000_000_000
    clock = SimpleNamespace(now=lambda: rclpy.time.Time(nanoseconds=now))
    monkeypatch.setattr(node, "get_clock", lambda: clock)

    def send_image(stamp):
        header = Header(stamp=rclpy.time.Time(nanoseconds=stamp).to_msg())
        node._on_image(CompressedImage(header=header, data=b"jpeg"))

    send_image(now - 300_000_000)
    assert node.image is None
    send_image(now)
    send_image(now + 3600_000_000_000)
    assert node.image[0] == now
    now += 33_000_000
    send_image(now)
    assert node.image[0] == now
    now -= 10_000_000_000
    send_image(now)
    assert node.image[0] == now


@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_delayed_wrist_image_matches_capture_time(graph, monkeypatch):
    """用 200 Hz 关节和 50 Hz 夹爪反馈验证跨机延迟下的匹配及过期保护。"""
    node = graph.gateway
    node.joints.clear()
    node.selected_gripper_states.clear()
    node.image = None
    stamp = 1_000_000_000  # 模拟两端已同步的 ROS 时间，单位为纳秒。
    clock = SimpleNamespace(now=lambda: rclpy.time.Time(nanoseconds=stamp))
    monkeypatch.setattr(node, "get_clock", lambda: clock)
    image_header = Header(stamp=clock.now().to_msg())
    for i in range(31):
        stamp = 1_000_000_000 + i * 5_000_000
        node._on_joints(JointState(header=Header(stamp=clock.now().to_msg()),
                                   name=list(JOINT_NAMES), position=[i / 100] * 7))
        if i % 4 == 0:
            node._on_gripper_state(Dex1Opening(opening=i / 100, left_feedback_epoch=1))

    node._on_image(CompressedImage(header=image_header, data=b"jpeg"))
    assert node._observation(time.monotonic())[2] == [0.0] * 8
    stamp += 101_000_000
    assert node._observation(time.monotonic()) is None


@pytest.mark.parametrize("graph", [False], indirect=True)
def test_inference_guard_and_limit_without_publish_timer(graph):
    """关闭发布定时器仍能收发推理，定长停止时不得多发请求。"""
    node = graph.gateway
    for timer in node.timers:
        timer.cancel()
    node.request_limit = 2
    assert node._set_session(SetSession.Request(session_id=1, start=True), SetSession.Response()).success
    graph.wait(lambda: node.image[0] > node.used_image_stamp)
    assert len(node.worker.requests) == 1
    node.worker.reply([0.] * 7)
    graph.wait(lambda: len(node.worker.requests) == 2)
    graph.wait(lambda: node.image[0] > node.used_image_stamp)
    node.worker.reply([0.] * 7)
    graph.wait(lambda: node.completed_requests == 2)
    assert not node.pending and len(node.worker.requests) == 2
    assert not node.sequence and not graph.predictions


@pytest.mark.parametrize("graph", [False], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
@pytest.mark.parametrize("steps", [2, 3])
def test_camera_history_while_busy_and_after_gap(graph, steps, monkeypatch):
    """模型忙时持续采集历史，结果到达后直接使用最新完整窗口。"""
    from lerobot_infer import node as gateway
    from lerobot_infer.trajectory import ActionSchedule

    node = graph.gateway
    node.schedule = ActionSchedule(dict(PARAMETERS, execution_mode="timestamp", max_execution_steps=50))
    node.params["gripper_action_source"] = "future_state"
    node.worker.steps = 50
    node.worker.outbox.put(dict(node.worker.ready, steps=50, n_obs_steps=steps))
    node._on_worker_message()
    node.joints.clear()
    node.selected_gripper_states.clear()
    node.image = None
    stamp = 1_000_000_000
    clock = SimpleNamespace(now=lambda: rclpy.time.Time(nanoseconds=stamp))
    monkeypatch.setattr(node, "get_clock", lambda: clock)
    monkeypatch.setattr(gateway, "time", SimpleNamespace(monotonic=lambda: stamp / 1e9))

    def frame(i, image=True):
        nonlocal stamp
        stamp = 1_000_000_000 + round(i * 1e9 / 30)
        header = Header(stamp=clock.now().to_msg())
        node._on_joints(JointState(header=header, name=list(JOINT_NAMES), position=[i / 100] * 7))
        node._on_gripper_state(Dex1Opening(opening=i / 100, left_feedback_epoch=1))
        if image:
            node._on_image(CompressedImage(header=header, data=bytes([i])))
            node._on_image(CompressedImage(header=header, data=b"duplicate"))

    frame(0)
    assert node._set_session(SetSession.Request(session_id=stamp, start=True), SetSession.Response()).success
    first = node.worker.requests[0]
    assert [f["stamp_ns"] for f in first["history"]] == [first["stamp_ns"]] * (steps - 1)
    for i in range(1, 25):
        frame(i)
    assert len(node.worker.requests) == 1
    node.worker.reply([0.] * 8)
    node._on_worker_message()
    assert not node.sequence
    assert len(node.worker.requests) == 2
    current = node.worker.requests[-1]
    assert current["stamp_ns"] == stamp
    assert current["positions"] == pytest.approx([0.24] * 8)
    for i, f in enumerate(current["history"], 25 - steps):
        assert f["jpeg"] == bytes([i])
        assert f["positions"] == pytest.approx([i / 100] * 8)
    node.worker.reply([0.] * 8)
    node._on_worker_message()
    frame(25, image=False)
    node._tick()
    assert node.sequence == 1
    for i in range(26, 26 + steps):
        frame(i)
        assert len(node.worker.requests) == (3 if i == 25 + steps else 2)
    assert node.worker.requests[-1]["history"][0]["jpeg"] == bytes([26])
    node._stop_run()
    assert not node.history
    node.worker.reply([0.] * 8)
    node._on_worker_message()
    frame(26 + steps)
    assert node._set_session(SetSession.Request(session_id=stamp, start=True), SetSession.Response()).success
    node._tick()
    assert all(f["stamp_ns"] == stamp for f in node.worker.requests[-1]["history"])


@pytest.mark.parametrize("graph", [False], indirect=True)
def test_timestamp_clock_jump_stops_and_invalidates_pending(graph):
    from lerobot_infer.trajectory import ActionSchedule

    node = graph.gateway
    node.schedule = ActionSchedule(dict(PARAMETERS, execution_mode="timestamp"))
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.clock_offset -= 1
    graph.wait(lambda: not node.running)
    node.worker.reply([0.1] * 7)
    graph.wait(lambda: node.pending is None)
    assert node.schedule.trajectory is None and not graph.predictions


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_manual_gripper_requires_known_model_dimension(graph):
    graph.gateway.state_dim = None
    graph.wait(lambda: not graph.controller.ready)
    graph.wait(lambda: graph.controller._fresh_gripper_feedback() is not None
               and graph.controller.grippers["aggregate"].get_subscription_count())
    for opening in (True, False):
        assert not graph.result(graph.call("set_gripper_open", opening)).success
    assert not (graph.selected_gripper or graph.aggregate_gripper)


@pytest.mark.parametrize("graph", ["tcp_preview", "tcp_control", "tcp_fifo"], indirect=True)
def test_tcp_observation_prediction_and_restart(graph):
    node = graph.gateway
    assert node.uses_gripper and node.n_obs_steps == 2 and node.output_steps == 8
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    request = node.worker.requests[-1]
    assert request["positions"] == [0.] * 6 + [0.25]
    assert request["measured_positions"] == [*graph.positions, 0.25]
    assert request["history"][0]["positions"] == request["positions"]
    assert request["history"][0]["stamp_ns"] == request["stamp_ns"]
    assert 0 <= request["seed"] < 2**32
    node.worker.reply([0.] * 6 + [0.625])
    graph.wait(lambda: graph.tcp_predictions and graph.predictions and graph.gripper_predictions)
    assert graph.tcp_predictions[0].header.frame_id == "base_link"
    assert graph.tcp_predictions[0].pose.position.y == pytest.approx(graph.positions[1])
    assert list(graph.predictions[0].position) == pytest.approx(graph.positions)
    assert graph.gripper_predictions[0].data == 0.625
    if graph.control:
        graph.wait(lambda: graph.commands and graph.selected_gripper)
        assert list(graph.commands[0].joint) == pytest.approx(graph.positions)
        assert graph.selected_gripper[0].opening == 0.625
    else:
        assert not (graph.commands or graph.selected_gripper or hasattr(node, "arm"))
    assert graph.result(graph.call("stop_inference")).success
    assert node.action_space.start is None and not node.history
    if node.pending:
        node.worker.reply([0.] * 7)
        graph.wait(lambda: node.pending is None)
    graph.positions[0] = 0.1
    graph.wait(lambda: node._observation(time.monotonic())[2][0] == 0.1)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    second = node.worker.requests[-1]
    assert second["positions"] == request["positions"]
    assert second["start_tcp"][0] == pytest.approx(0.1)


@pytest.mark.parametrize("graph", ["tcp_preview"], indirect=True)
def test_tcp_uses_live_seed_and_checks_previous_target(graph, monkeypatch):
    """验证每步从实测关节角求解，并拒绝相对上一目标跳变过大的解。"""
    node = graph.gateway
    assert graph.result(graph.call("start_inference")).success
    measured = graph.positions.copy()
    monkeypatch.setattr(node, "_latest_joints", lambda now: measured.copy())
    # 模拟求解器的第七轴直接沿用初值，改变实测值即可区分两种初值策略。
    node._publish_action(time.monotonic(), [0.1] + [0.] * 5 + [0.5])
    measured[6] += 0.02
    node._publish_action(time.monotonic(), [0.1] + [0.] * 5 + [0.5])
    assert node.sequence == 2 and node.previous_prediction[6] == pytest.approx(measured[6])
    # 两个目标均距实测值 0.1 rad，目标之间却相差 0.2 rad。
    node._publish_action(time.monotonic(), [-0.1] + [0.] * 5 + [0.5])
    assert not node.running and node.sequence == 2


@pytest.mark.parametrize("graph", ["tcp_fifo"], indirect=True)
def test_tcp_recording_uses_published_limited_joints(graph, monkeypatch):
    from threading import Event

    node = graph.gateway
    events = []
    recorder = SimpleNamespace(finished=Event(), error=None, close=lambda: None,
                               put=lambda kind, jpeg=b"", **meta: events.append(dict(kind=kind, **meta)))
    monkeypatch.setattr(node, "recorder", recorder)
    monkeypatch.setattr(node, "recording", ActionRecording(node))
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.worker.reply([0.12] + [0.] * 5 + [0.625])
    graph.wait(lambda: graph.commands and any(e["kind"] == "frame" for e in events))
    tick = next(e for e in events if e["kind"] == "tick")
    frame = next(e for e in events if e["kind"] == "frame")
    assert next(e for e in events if e["kind"] == "published")["scale"] > 1 and tick["target_tcp"][0] > 0.1
    assert frame["command"][:7] in [list(msg.joint) for msg in graph.commands]
    assert frame["target_tcp"][:3] == pytest.approx(frame["command"][:3])
    assert frame["actual_tcp"][:3] == pytest.approx(graph.positions[:3])
    assert frame["target_tcp"] != pytest.approx(tick["target_tcp"])
    assert frame["command"][-1] == 0.625


@pytest.mark.parametrize("graph", ["tcp_fifo"], indirect=True)
def test_tcp_fifo_waits_for_refill_without_repeating_commands(graph):
    node = graph.gateway
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.pending = replace(node.pending, observation_time=time.monotonic() - 0.215)
    node.worker.reply([0.] * 6 + [0.625])
    graph.wait(lambda: len(graph.commands) == 8 and len(graph.selected_gripper) == 8)
    overlap = node.pending.overlap_steps
    assert 0 <= overlap <= 8 and not node.schedule.fifo
    until = time.monotonic() + 0.1
    graph.wait(lambda: time.monotonic() >= until)
    assert node.running and len(graph.commands) == len(graph.selected_gripper) == 8
    node.worker.reply([0.] * 6 + [0.5])
    graph.wait(lambda: len(graph.commands) == 16 - overlap and len(graph.selected_gripper) == 16 - overlap)
    if overlap == 8:
        # 提交时队列已满，整个结果都是重叠部分，接下来的请求从空队列补齐。
        graph.wait(lambda: node.pending is not None and node.pending.overlap_steps == 0)
        node.worker.reply([0.] * 6 + [0.5])
        graph.wait(lambda: len(graph.commands) == 16 and len(graph.selected_gripper) == 16)
    assert graph.selected_gripper[-1].opening == 0.5
    graph.joint_feedback = False
    graph.wait(lambda: not node.running)
    assert not node.schedule.fifo and not graph.controller.running


@pytest.mark.parametrize("graph", ["tcp_control"], indirect=True)
@pytest.mark.parametrize("failure", ["ik", "expired", "expired_during_ik", "shape", "feedback"])
def test_tcp_rejects_invalid_targets_before_publication(graph, failure, monkeypatch):
    node = graph.gateway
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    for publisher in (graph.controller.arm, graph.controller.gripper):
        monkeypatch.setattr(publisher, "publish", lambda _: pytest.fail("Unexpected control command"))
    if failure == "expired":
        node.pending = replace(node.pending, observation_time=time.monotonic() - 1.54)
    if failure == "expired_during_ik":
        solver = node.action_space.solver
        inverse = solver.inverse

        def expire_during_ik(flange, seed):
            # 采样时轨迹有效，求解返回时已过期。只调整轨迹时间，不影响反馈时钟。
            trajectory = node.schedule.trajectory
            node.schedule.trajectory = replace(trajectory, observation_time=trajectory.observation_time - 1)
            return inverse(flange, seed)

        monkeypatch.setattr(solver, "inverse", expire_during_ik)
    if failure == "feedback":
        graph.gripper_feedback = None
        # 停止发送后，DDS 仍可能投递在途反馈。等相机与夹爪失去同步，再交付迟到的预测。
        graph.wait(lambda: not node.running)
        assert node.pending is not None and not node.worker_error
    step = [0.2 if failure == "ik" else 0.] + [0.] * 5 + [0.6]
    node.worker.reply(step[:-1] if failure == "shape" else step)
    graph.wait(lambda: not node.running)
    if node.pending and failure in ("ik", "expired_during_ik"):
        node.worker.reply([0.] * 7)
    graph.wait(lambda: not node.running and node.pending is None)
    if failure == "expired_during_ik":
        assert node.completed_requests == 1
    assert not (graph.commands or graph.selected_gripper or graph.aggregate_gripper)
    assert node.action_space.start is None and not node.history and not node.schedule.trajectory


@pytest.mark.parametrize("graph", ["tcp_preview"], indirect=True)
@pytest.mark.parametrize("invalid", [
    {"uses_gripper": False}, {"steps": 16}, {"action_space": "joint"},
    {"policy_type": "act"}, {"action_dim": 8}, {"image_keys": []},
    {"n_obs_steps": 1}, {"n_obs_steps": 3},
])
def test_tcp_worker_mismatch_keeps_node_disarmed(graph, invalid):
    node = graph.gateway
    node.worker.outbox.put(dict(node.worker.ready, **invalid))
    node._on_worker_message()
    assert node.worker_error
    assert not node.ready and not graph.result(graph.call("start_inference")).success
    assert not node.worker.requests


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_action_contract_and_replay_protection(graph):
    from copy import deepcopy
    from lerobot_interfaces.msg import PredictedAction

    node, control = graph.gateway, graph.controller
    actions = []
    graph.robot.create_subscription(PredictedAction, "/lerobot_infer/predicted_action", actions.append, 10)
    graph.wait(lambda: node.predicted_action.get_subscription_count() >= 2)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.worker.reply([0.1] * 7 + [0.625])
    graph.wait(lambda: actions and graph.commands and graph.gripper and graph.predictions)
    frame = actions[0]
    assert frame.stamp == graph.predictions[0].header.stamp
    assert frame.session_id == control.session_id == node.session_id
    assert frame.sequence == 1 and list(frame.joints) == [0.1] * 7
    assert frame.uses_gripper and frame.opening == 0.625 and frame.gripper_motor_id == 1
    node.schedule.clear()
    deadline = control.deadline
    for kind in ("duplicate", "old_stamp", "expired", "wrong_session", "future"):
        bad = deepcopy(frame)
        now = node.get_clock().now().nanoseconds
        bad.sequence = frame.sequence if kind == "duplicate" else frame.sequence + 1
        if kind == "wrong_session":
            bad.session_id ^= 1
        if kind != "old_stamp":
            bad.stamp = rclpy.time.Time(nanoseconds=now + (10**9 if kind == "future" else 0)).to_msg()
        bad.valid_until = rclpy.time.Time(nanoseconds=now + (-1 if kind == "expired" else 50_000_000)).to_msg()
        control._on_action(bad)
        assert control.deadline == deadline and control.last_sequence == 1
    assert graph.result(graph.call("stop_inference")).success
    if node.pending:
        node.worker.reply([0.2] * 8)
        graph.wait(lambda: node.pending is None)
    assert graph.result(graph.call("start_inference")).success
    assert node.session_id != frame.session_id
    frame.stamp = node.get_clock().now().to_msg()
    frame.valid_until = rclpy.time.Time(nanoseconds=node.get_clock().now().nanoseconds + 50_000_000).to_msg()
    node.predicted_action.publish(frame)
    assert graph.result(graph.call("stop_inference")).success
    assert len(graph.commands) == len(graph.gripper) == 1


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
@pytest.mark.parametrize("error", ["opening", "joints", "motor", "missing_grip", "timeout", "epoch", "worker"])
def test_disarm_complete_action(graph, error):
    from lerobot_interfaces.msg import PredictedAction

    node, control = graph.gateway, graph.controller
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    if error == "timeout":
        # A delayed cold start does not trigger the inter-frame watchdog.
        start = time.monotonic()
        graph.wait(lambda: time.monotonic() - start > 0.26)
        assert control.running and not graph.commands
        node.worker.reply([0.1] * 8)
        graph.wait(lambda: graph.commands and graph.gripper)
        node.schedule.clear()
    elif error == "epoch":
        graph.epochs = (8, 0)
    elif error == "worker":
        node.worker.deliver(dict(kind="fatal", message="worker failed"))
    else:
        now = node.get_clock().now().nanoseconds
        frame = PredictedAction(
            stamp=rclpy.time.Time(nanoseconds=now).to_msg(),
            valid_until=rclpy.time.Time(nanoseconds=now + 50_000_000).to_msg(),
            sequence=1, session_id=node.session_id, joints=[3.5 if error == "joints" else 0.0] * 7,
            uses_gripper=error != "missing_grip", gripper_motor_id=0 if error == "motor" else 1,
            opening=1.5 if error == "opening" else 0.5,
        )
        node.predicted_action.publish(frame)
    graph.wait(lambda: not control.running and not node.running, timeout=0.8)
    assert len(graph.commands) == len(graph.gripper) == int(error == "timeout")
    assert control.previous_command is None and not graph.aggregate_gripper


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_cancel_in_flight_start(graph):
    control = graph.controller
    start = graph.call("start_inference")
    graph.wait(lambda: control.pending_start is not None)
    # Simulate an emergency arriving before the inference service replies.
    control._stop_run("emergency_stop")
    assert not graph.result(start).success
    graph.wait(lambda: not graph.gateway.running and not control.session_calls)
    assert not control.running and not graph.commands


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_inference_alone_has_no_driver_endpoints(graph):
    control, node = graph.controller, graph.gateway
    graph.executor.remove_node(control)
    control.destroy_node()
    graph.controller = None
    for name in ("movej_cmd", "movej_canfd_cmd", "move_stop_cmd"):
        graph.wait(lambda: graph.robot.count_publishers(f"/rm_driver/{name}") == 0)
    assert not any(p.topic_name.startswith(("/rm_driver/", "/motion_control/")) for p in node.publishers)
    assert not list(node.clients)
    assert node._set_session(SetSession.Request(session_id=1, start=True), SetSession.Response()).success
    graph.wait(lambda: node.pending is not None)
    node.worker.reply([0.1] * 7)
    graph.wait(lambda: graph.predictions)
    assert not graph.commands and not graph.gripper


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_gripper_feedback_gap_requires_stable_restart(graph):
    node, control = graph.gateway, graph.controller
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.worker.reply([0.1] * 8)
    graph.wait(lambda: graph.gripper)
    graph.gripper_feedback = None
    graph.wait(lambda: not control.running and not node.running)
    if node.pending:
        node.worker.reply([0.1] * 8)
        graph.wait(lambda: node.pending is None)
    graph.epochs = (8, 0)
    graph.gripper_feedback = 0.5
    graph.wait(lambda: control.gripper_states["left"][1].left_feedback_epoch == 8)
    assert not graph.result(graph.call("start_inference")).success
    graph.wait(lambda: control.state is ControlState.IDLE)
    assert control.recovery.ready and node.recovery.ready
    assert graph.result(graph.call("start_inference")).success


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_feedback_epoch_during_start_and_recovery(graph, monkeypatch):
    control = graph.controller
    with monkeypatch.context() as patch:
        patch.setattr(control, "_poll_sessions", lambda now: None)
        start = graph.call("start_inference")
        graph.wait(lambda: control.pending_start and control.status.session_id == control.pending_start)
        graph.epochs = (8, 0)
        graph.wait(lambda: control.gripper_states["left"][1].left_feedback_epoch == 8)
    assert not graph.result(start).success
    graph.wait(lambda: control.recovery and control.recovery.since is not None)
    graph.wait(lambda: time.monotonic() - control.recovery.since >= 0.3)
    changed = time.monotonic()
    graph.epochs = (9, 0)
    graph.wait(lambda: control.gripper_states["left"][1].left_feedback_epoch == 9)
    graph.wait(lambda: control.recovery.ready)
    assert time.monotonic() - changed >= 0.5
    assert not graph.gateway.running and not graph.commands and not graph.gripper
    assert graph.result(graph.call("start_inference")).success


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_stop_cancels_pending_home(graph):
    home = graph.call("return_home")
    graph.wait(lambda: graph.gripper)
    assert graph.result(graph.call("stop_inference")).success
    graph.gripper_feedback = 1.0
    assert not graph.result(home).success
    graph.wait(lambda: graph.controller._fresh_gripper_feedback().opening == 1.)
    assert graph.home_calls == 0 and graph.controller.pose_request is None


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_stop_reports_submitted_home(graph):
    graph.home_completion = Future()
    home = graph.call("return_home")
    graph.wait(lambda: graph.home_calls == 1)
    stop = graph.result(graph.call("stop_inference"))
    assert not stop.success and "回位" in stop.message
    assert not graph.result(graph.call("start_inference")).success
    graph.home_completion.set_result(True)
    assert graph.result(home).success


@pytest.mark.parametrize("graph", [False, True], indirect=True)
def test_emergency_with_lost_session_service(graph):
    node, control = graph.gateway, graph.controller
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    service = next(s for s in node.services if s.srv_name.endswith("/set_session"))
    node.destroy_service(service)
    graph.wait(lambda: not control.session.service_is_ready())
    emergency = graph.call("emergency_stop")
    if graph.control:
        graph.wait(lambda: graph.move_stops)
        graph.ack.publish(Bool(data=True))
    result = graph.result(emergency)
    assert not result.success and "推理" in result.message
    node.worker.reply([0.1] * 7)
    graph.wait(lambda: graph.predictions)
    assert not graph.result(graph.call("clear_emergency_stop")).success
    assert control.estopped and not control.running and not graph.commands
    node._stop_run()
    graph.wait(lambda: not control.status.running)
    assert graph.result(graph.call("clear_emergency_stop")).success


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_delayed_handshake_does_not_consume_fifo(graph, monkeypatch):
    node, control = graph.gateway, graph.controller
    with monkeypatch.context() as patch:
        patch.setattr(control, "_poll_sessions", lambda now: None)
        start = graph.call("start_inference")
        graph.wait(lambda: control.pending_start and control.status.session_id == control.pending_start)
        until = time.monotonic() + 0.15
        graph.wait(lambda: time.monotonic() > until)
        assert not node.worker.requests and not node.running
    assert graph.result(start).success
    graph.wait(lambda: node.pending is not None)
    node.worker.reply([0.1] * 7)
    graph.wait(lambda: graph.commands)
    assert control.last_sequence == 1


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("stop_first", [False, True])
def test_stalled_worker_replaced_without_auto_restart(graph, stop_first, monkeypatch):
    node, control = graph.gateway, graph.controller
    old = node.worker
    closed = []
    monkeypatch.setattr(old, "close", lambda: closed.append(old), raising=False)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    if stop_first:
        assert graph.result(graph.call("stop_inference")).success
    node.pending = replace(node.pending, deadline=time.monotonic() - 1)
    graph.wait(lambda: not node.running and not control.running)
    graph.wait(lambda: node.worker is not old and node.ready and control.ready, timeout=1.5)
    assert closed == [old] and node.pending is None and not node.worker.requests
    old.reply([0.5] * 7)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    assert not graph.commands and not graph.predictions
    node.worker.reply([0.1] * 7)
    graph.wait(lambda: graph.commands)


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_first_fifo_action_can_precede_commit_reply(graph, monkeypatch):
    node, control = graph.gateway, graph.controller
    start = graph.call("start_inference")
    graph.wait(lambda: control.state is ControlState.COMMITTING)
    with monkeypatch.context() as patch:
        patch.setattr(control, "_poll_sessions", lambda now: None)
        graph.wait(lambda: node.pending is not None)
        node.worker.reply([0.1] * 7)
        graph.wait(lambda: graph.commands)
        assert control.last_sequence == 1 and not start.done()
        assert not graph.result(graph.call("start_inference")).success
    assert graph.result(start).success


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("state_dim", [8])
def test_fifo_missing_first_action_rejects_both_targets(graph):
    node, control = graph.gateway, graph.controller
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.sequence = 1  # The first action delivered by DDS will be number two.
    node.worker.reply([0.1] * 8)
    graph.wait(lambda: graph.predictions and not node.running and not control.running)
    assert not graph.commands and not graph.gripper


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("operation", ["stop_inference", "emergency_stop"])
def test_cancel_home_during_session_stop(graph, operation, monkeypatch):
    node, control = graph.gateway, graph.controller
    assert graph.result(graph.call("start_inference")).success
    with monkeypatch.context() as patch:
        patch.setattr(control, "_poll_sessions", lambda now: None)
        home = graph.call("return_home")
        graph.wait(lambda: control.state is ControlState.HOMING and not node.running)
        stop = graph.call(operation)
        graph.wait(lambda: control.pose_request is None)
        if operation == "emergency_stop":
            graph.wait(lambda: graph.move_stops)
            graph.ack.publish(Bool(data=True))
            graph.wait(lambda: control.stop_confirmed)
            assert not graph.result(graph.call("clear_emergency_stop")).success
        assert not stop.done()
    assert graph.result(stop).success
    assert not graph.result(home).success
    assert not graph.home_calls and not graph.gripper
    assert control.estopped == (operation == "emergency_stop")


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_stalled_worker_restart_failure_keeps_control_disarmed(graph, monkeypatch):
    node, control = graph.gateway, graph.controller

    def fail_start():
        raise OSError("worker unavailable")

    monkeypatch.setattr(node, "_new_worker", fail_start)
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: node.pending is not None)
    node.pending = replace(node.pending, deadline=time.monotonic() - 1)
    graph.wait(lambda: node.worker_error and control.state is ControlState.FAULT)
    assert "worker unavailable" in node.worker_error
    assert not graph.result(graph.call("start_inference")).success
    assert node.worker is None and not node.ready and not graph.commands


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_expired_or_cancelled_preparation_never_starts(graph):
    node = graph.gateway
    for token in (15, 16):
        req = SetSession.Request(session_id=token, start=True, phase=SetSession.Request.PREPARE)
        assert node._set_session(req, SetSession.Response()).success
        if token == 15:
            node.prepare_deadline = time.monotonic() - 1
            graph.wait(lambda: node.prepare_deadline is None)
        else:
            stop = SetSession.Request(session_id=token)
            assert node._set_session(stop, SetSession.Response()).success
        req.phase = req.COMMIT
        assert not node._set_session(req, SetSession.Response()).success
    assert not node.worker.requests and not graph.commands


@pytest.mark.parametrize("graph", [True], indirect=True)
@pytest.mark.parametrize("reply", ["rejected", "timeout", "still_running"])
def test_driver_ack_cannot_mask_failed_inference_stop(graph, reply, monkeypatch):
    node, control = graph.gateway, graph.controller
    assert graph.result(graph.call("start_inference")).success
    with monkeypatch.context() as patch:
        # A service reply alone cannot override a running heartbeat.
        upstream = Future()
        if reply != "timeout":
            upstream.set_result(SetSession.Response(success=reply == "still_running"))
        patch.setattr(control.session, "call_async", lambda request: upstream)
        emergency = graph.call("emergency_stop")
        graph.wait(lambda: graph.move_stops)
        graph.ack.publish(Bool(data=True))
        graph.wait(lambda: control.stop_confirmed)
        if reply != "rejected":
            assert not emergency.done()
            control.session_calls[upstream].deadline = time.monotonic() - 1
        assert not graph.result(emergency).success
    assert node.running and control.estopped and not graph.commands
    assert not graph.result(graph.call("clear_emergency_stop")).success
    assert graph.result(graph.call("stop_inference")).success
    assert not node.running and control.estopped
    assert graph.result(graph.call("clear_emergency_stop")).success
    assert control.state is ControlState.IDLE


@pytest.mark.parametrize("graph", [False], indirect=True)
def test_stale_idle_status_does_not_confirm_emergency_stop(graph):
    control = graph.controller
    graph.executor.remove_node(graph.gateway)
    graph.wait(lambda: not control.status_fresh)
    assert not graph.result(graph.call("emergency_stop")).success
    assert not graph.result(graph.call("clear_emergency_stop")).success
    graph.executor.add_node(graph.gateway)
    graph.wait(lambda: control.inference_stopped)
    assert graph.result(graph.call("clear_emergency_stop")).success
