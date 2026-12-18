"""使用实时观测或隔离回放执行定长 ROS 预测测试，不启动控制节点。"""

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
from lerobot_interfaces.srv import SetSession

from lerobot_infer.config import JOINT_NAMES, SYNC_SLOP_NS, load_config
from lerobot_infer.node import InferNode


def replay(node, session):
    """按顺序回放连续观测，多帧策略禁止重复提交同一帧。"""
    folder = session / "diagnostics"
    requests = [e for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines())
                if e["kind"] == "request"]
    if not requests or len({r["generation"] for r in requests}) != 1:
        raise ValueError("Expected one recorded inference run")
    multi = node.n_obs_steps > 1
    frames = []
    for request in requests:
        window = [*request.get("history", ()), request] if multi else [request]
        for frame in window:
            stamp = frame["stamp_ns"]
            if multi and frames:
                delta = stamp - frames[-1][0]
                if delta <= 0:
                    continue  # 重叠窗口或首帧补齐
                if delta > SYNC_SLOP_NS:
                    raise ValueError("Sparse ROS replay lacks continuous history. Use compare_recording "
                                     "or benchmark_act.py --session for individual recorded windows.")
            measured = frame.get("measured_positions", frame["positions"])
            if node.uses_gripper and len(measured) != 8:
                raise ValueError("Replay requires measured joints and gripper opening")
            frames.append((stamp, measured, (folder / frame["jpeg"]).read_bytes()))
    offsets = [(stamp - frames[0][0]) * 1e-9 for stamp, _, _ in frames]
    if offsets != sorted(offsets):
        raise ValueError("Expected a single recording with increasing timestamps")
    started = None
    index = 0
    camera = node.create_publisher(CompressedImage, "/replay/image", 1)
    arm = node.create_publisher(JointState, "/replay/arm", 1)
    grip = node.create_publisher(Dex1Opening, "/replay/grip", 1)

    def publish():
        nonlocal started, index
        if not node.ready:
            return
        if started is None:
            started = time.monotonic()
        elapsed = time.monotonic() - started
        if multi:
            if index == len(frames):
                return
            _, q, jpeg = frames[index]
            index += 1
        elif elapsed > offsets[-1]:
            return
        else:
            _, q, jpeg = frames[bisect_right(offsets, elapsed) - 1]
        header = Header(stamp=node.get_clock().now().to_msg())
        arm.publish(JointState(header=header, name=list(JOINT_NAMES), position=q[:7]))
        if node.uses_gripper:
            grip.publish(Dex1Opening(opening=q[7], left_feedback_epoch=1))
        camera.publish(CompressedImage(header=header, format="jpeg", data=jpeg))

    node.create_timer(1 / 30, publish)


def main():
    """运行定长推理，允许本次测试独立开启诊断录制。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--record", action="store_true", help="仅为本次预测开启诊断录制")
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
    params = load_config(path)
    if args.record:
        params["record_enabled"] = True
    if not params["record_enabled"]:
        parser.error("predict_only requires diagnostics.recording.enabled to be true")
    params["config_path"] = str(path)
    remaps = []
    if args.replay:
        os.environ.pop("ROS_STATIC_PEERS", None)
        os.environ.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
        os.environ.pop("ROS_AUTOMATIC_DISCOVERY_RANGE", None)
        os.environ.update(ROS_DOMAIN_ID="108", ROS_LOCALHOST_ONLY="1")
        if params["gripper_motor_id"] != 1:
            parser.error("Recorded replay requires gripper_motor_id: 1")
        remaps = ["--ros-args", "-r", params["image_topic"] + ":=/replay/image",
                  "-r", "/joint_states:=/replay/arm", "-r", "/motion_control/left_gripper_state:=/replay/grip"]
    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    node = InferNode(request_limit=args.requests,
                     parameter_overrides=[Parameter(k, value=v) for k, v in params.items()], cli_args=remaps)
    executor.add_node(node)
    try:
        if any(hasattr(node, key) for key in ("arm", "selected_gripper", "move_stop")):
            raise RuntimeError("Unexpected hardware publisher")
        deadline = time.monotonic() + 130
        while not node.ready:
            if node.worker_error or time.monotonic() > deadline:
                raise RuntimeError(node.worker_error or "Model not ready")
            executor.spin_once(timeout_sec=0.1)
        if args.replay:
            replay(node, args.replay)
        while node._observation(time.monotonic()) is None:
            if node.worker_error or time.monotonic() > deadline:
                raise RuntimeError(node.worker_error or "No synchronized observations")
            executor.spin_once(timeout_sec=0.1)
        result = node._set_session(SetSession.Request(session_id=1, start=True), SetSession.Response())
        if not result.success:
            raise RuntimeError(result.message)
        deadline = time.monotonic() + args.requests * max(1.0, node.inference_timeout) + 10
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
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
