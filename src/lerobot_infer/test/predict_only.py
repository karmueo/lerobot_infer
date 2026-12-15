"""Run a bounded, prediction-only ROS check on live observations or isolated recorded inputs."""

import argparse
import json
import os
from pathlib import Path
from bisect import bisect_right
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rm_ros_interfaces.msg import Dex1Opening
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Header
from std_srvs.srv import Trigger

from lerobot_infer.config import JOINT_NAMES, load_config
from lerobot_infer.node import InferNode


def replay(node, session):
    """Replay forward in source time, holding the last known input between sparse requests."""
    folder = session / "diagnostics"
    frames = [(e["stamp_ns"], e["positions"], (folder / e["jpeg"]).read_bytes())
              for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines())
              if e["kind"] == "request"]
    offsets = [(stamp - frames[0][0]) * 1e-9 for stamp, _, _ in frames]
    if offsets != sorted(offsets):
        raise ValueError("Expected a single recording with increasing timestamps")
    started = None
    camera = node.create_publisher(CompressedImage, "/replay/image", 1)
    arm = node.create_publisher(JointState, "/replay/arm", 1)
    grip = node.create_publisher(Dex1Opening, "/replay/grip", 1)

    def publish():
        nonlocal started
        if not node.ready:
            return
        if started is None:
            started = time.monotonic()
        elapsed = time.monotonic() - started
        if elapsed > offsets[-1]:
            return
        _, q, jpeg = frames[bisect_right(offsets, elapsed) - 1]
        header = Header(stamp=node.get_clock().now().to_msg())
        arm.publish(JointState(header=header, name=list(JOINT_NAMES), position=q[:7]))
        grip.publish(Dex1Opening(opening=q[7], left_feedback_epoch=1))
        camera.publish(CompressedImage(header=header, format="jpeg", data=jpeg))

    node.create_timer(1 / 30, publish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--requests", type=int, help="Defaults to 100 live or 30 replay requests")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--replay", type=Path)
    sources.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.requests is None:
        args.requests = 30 if args.replay else 100
    if args.requests < 1:
        parser.error("Expected a positive request count")
    path = args.config.expanduser().resolve()
    params = load_config(path, prediction_only=True)
    if not params["record_enabled"]:
        parser.error("predict_only requires record_enabled: true")
    params["config_path"] = str(path)
    remaps = []
    if args.replay:
        os.environ.update(ROS_DOMAIN_ID="108", ROS_LOCALHOST_ONLY="1")
        if params["gripper_motor_id"] != 1:
            parser.error("Recorded replay requires gripper_motor_id: 1")
        remaps = ["--ros-args", "-r", "/usb_camera/image_raw/compressed:=/replay/image",
                  "-r", "/joint_states:=/replay/arm", "-r", "/motion_control/left_gripper_state:=/replay/grip"]
    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    node = InferNode(parameter_overrides=[Parameter(k, value=v) for k, v in params.items()], cli_args=remaps)
    executor.add_node(node)
    try:
        if node.control or any(hasattr(node, key) for key in ("arm", "selected_gripper", "move_stop")):
            raise RuntimeError("Unexpected hardware publisher")
        if args.replay:
            replay(node, args.replay)
        deadline = time.monotonic() + 130
        while not node.ready or node._observation(time.monotonic()) is None:
            if node.worker_error or time.monotonic() > deadline:
                raise RuntimeError(node.worker_error or "No synchronized observations")
            executor.spin_once(timeout_sec=0.1)
        result = node._start_inference(Trigger.Request(), Trigger.Response())
        if not result.success:
            raise RuntimeError(result.message)
        deadline = time.monotonic() + args.requests + 10
        while node.completed_requests < args.requests:
            if not node.running or time.monotonic() > deadline or node.recorder.error:
                raise RuntimeError(node.recorder.error or "Inference ended before target count")
            executor.spin_once(timeout_sec=0.1)
        if not node.running:
            raise RuntimeError("Inference stopped unexpectedly")
        node._stop_run()
        while node.pending and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        print(node.recorder.path)
    finally:
        executor.shutdown()
        node.destroy_node()
        node.worker.close()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
