"""ROS graph integration tests with an isolated domain and simulated devices."""

from queue import Queue
import time

import pytest
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.task import Future
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Bool, Empty, Float32, Header
from std_srvs.srv import SetBool, Trigger

from lerobot_infer.config import JOINT_NAMES
from lerobot_infer.node import InferNode


class FakeWorker:
    def __init__(self, *_):
        self.process = self
        self.outbox = Queue()
        self.outbox.put({"kind": "ready"})
        self.requests = []

    def poll(self):
        return None

    def submit(self, metadata, jpeg):
        self.requests.append(metadata)

    def reply(self, target):
        self.outbox.put(dict(self.requests[-1], kind="actions", actions=[target] * 10))


class RosGraph:
    def __init__(self, control):
        driver_messages = pytest.importorskip("rm_ros_interfaces.msg") if control else None
        self.control = control
        self.executor = SingleThreadedExecutor()
        self.robot = Node("simulated_robot")
        self.executor.add_node(self.robot)
        self.joints = self.robot.create_publisher(JointState, "/joint_states", 10)
        self.image = self.robot.create_publisher(CompressedImage, "/usb_camera/image_raw/compressed", 10)
        self.ack = self.robot.create_publisher(Bool, "/rm_driver/move_stop_result", 10)
        self.commands, self.predictions, self.gripper, self.move_stops = [], [], [], []
        self.saved = [0.0] * 7
        self.positions = [0.01 * i for i in range(7)]
        self.home_calls = 0
        self.home_completion = None
        self.feedback = True
        self.robot.create_subscription(JointState, "/lerobot_infer/predicted_joint_states", self.predictions.append, 10)
        self.robot.create_subscription(Float32, "/motion_control/gripper_command", self.gripper.append, 10)
        if driver_messages is not None:
            self.robot.create_subscription(driver_messages.Movej, "/rm_driver/movej_cmd", self.commands.append, 10)
            self.robot.create_subscription(Empty, "/rm_driver/move_stop_cmd", self.move_stops.append, 10)
        self.robot.create_service(Trigger, "/robot_control/set_initial_pose", self.save)
        self.home_group = ReentrantCallbackGroup()
        self.robot.create_service(Trigger, "/robot_control/return_home", self.home, callback_group=self.home_group)
        self.robot.create_timer(1 / 60, self.send_observation)
        self.gateway = self.create_gateway()
        self.clients = {}
        for name in ("start_inference", "stop_inference", "emergency_stop", "clear_emergency_stop",
                     "set_initial_pose", "return_home", "set_gripper_open"):
            srv = SetBool if name == "set_gripper_open" else Trigger
            self.clients[name] = self.robot.create_client(srv, f"/lerobot_infer/{name}")
        self.wait(lambda: all(client.service_is_ready() for client in self.clients.values()))
        self.wait(lambda: self.gateway.ready and self.gateway._observation(time.monotonic()) is not None)
        if control:
            self.wait(lambda: self.gateway.arm.get_subscription_count()
                      and self.gateway.move_stop.get_subscription_count()
                      and self.ack.get_subscription_count())

    def create_gateway(self):
        node = InferNode(
            worker_factory=FakeWorker,
            parameter_overrides=[Parameter("control_enabled", value=self.control),
                                 Parameter("emergency_ack_timeout_s", value=0.18)],
        )
        self.executor.add_node(node)
        return node

    def send_observation(self):
        if self.feedback:
            header = Header(stamp=self.robot.get_clock().now().to_msg())
            self.joints.publish(JointState(header=header, name=list(reversed(JOINT_NAMES)),
                                           position=list(reversed(self.positions))))
            self.image.publish(CompressedImage(header=header, format="jpeg", data=b"simulated-jpeg"))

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
        self.gateway.destroy_node()
        self.robot.destroy_node()


@pytest.fixture
def graph(request, monkeypatch, tmp_path):
    monkeypatch.setenv("ROS_DOMAIN_ID", "107")
    monkeypatch.setenv("ROS_LOCALHOST_ONLY", "1")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    rclpy.init()
    setup = None
    try:
        setup = RosGraph(request.param)
        yield setup
    finally:
        if setup is not None:
            setup.close()
        rclpy.try_shutdown()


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
    graph.wait(lambda: graph.gripper and graph.gripper[-1].data == 1.0)
    assert graph.result(graph.call("set_gripper_open", False)).success
    graph.wait(lambda: graph.gripper[-1].data == 0.0)
    graph.wait(lambda: len(graph.gateway.worker.requests) == 2)
    assert graph.result(graph.call("return_home")).success
    count = len(graph.commands)
    graph.gateway.worker.reply([0.2] * 7)
    graph.wait(lambda: graph.gateway.pending is None)
    assert len(graph.commands) == count and not graph.gateway.running
    assert graph.home_calls == 1

    graph.executor.remove_node(graph.gateway)
    graph.gateway.destroy_node()
    graph.positions = [0.5] * 7
    graph.gateway = graph.create_gateway()
    graph.wait(lambda: graph.gateway.go_home.service_is_ready() and graph.gateway.joints)
    assert graph.result(graph.call("return_home")).success
    assert graph.positions == graph.saved and graph.home_calls == 2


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
    assert graph.gateway.estopped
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
    graph.home_completion.set_result(False)
    graph.wait(lambda: graph.gateway.pose_request is None)
    assert graph.result(graph.call("clear_emergency_stop")).success
    assert not graph.commands and not graph.gateway.running


@pytest.mark.parametrize("graph", [False], indirect=True)
def test_prediction_only(graph):
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    graph.gateway.worker.reply([0.2] * 7)
    graph.wait(lambda: graph.predictions)
    assert graph.result(graph.call("emergency_stop")).success
    assert not graph.result(graph.call("set_gripper_open", True)).success
    assert not graph.result(graph.call("return_home")).success
    assert not graph.result(graph.call("set_initial_pose")).success
    assert graph.result(graph.call("clear_emergency_stop")).success
    assert not (graph.commands or graph.gripper or graph.move_stops)
    assert graph.robot.count_publishers("/rm_driver/move_stop_cmd") == 0
    assert graph.robot.count_publishers("/rm_driver/movej_cmd") == 0
    assert graph.robot.count_publishers("/motion_control/gripper_command") == 0


@pytest.mark.parametrize("graph", [True], indirect=True)
def test_stale_feedback_and_outside_limits(graph):
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    graph.gateway.worker.reply([5.0] * 7)
    graph.wait(lambda: not graph.gateway.running)
    assert not graph.commands
    assert graph.result(graph.call("start_inference")).success
    graph.wait(lambda: graph.gateway.pending is not None)
    graph.feedback = False
    graph.wait(lambda: not graph.gateway.running)
    graph.gateway.worker.reply([0.2] * 7)
    graph.wait(lambda: graph.gateway.pending is None)
    assert not graph.commands
