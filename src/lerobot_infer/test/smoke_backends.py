#!/usr/bin/env python3
"""Run on the LeRobot interpreter. This smoke test never starts ROS."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from lerobot_infer.config import PARAMETERS
from lerobot_infer.model import ModelSettings
from lerobot_infer.worker import Worker


def observations(dataset_path, count):
    if dataset_path is None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[:, :, 1] = np.arange(1920, dtype=np.uint8)
        ok, jpeg = cv2.imencode(".jpg", image)
        assert ok
        return [([0.0] * 7, jpeg.tobytes())] * count

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(dataset_path)
    data = LeRobotDataset(f"local/{root.name}", root=root, video_backend="pyav", return_uint8=True)
    frames = []
    for index in np.linspace(0, len(data) - 1, count, dtype=int):
        frame = data[int(index)]
        rgb = frame["observation.images.right_wrist"].permute(1, 2, 0).numpy()
        if rgb.dtype != np.uint8:
            rgb = np.rint(rgb * 255).astype(np.uint8)
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        frames.append((frame["observation.state"].tolist(), jpeg.tobytes()))
    return frames


def run(settings, frames):
    worker = Worker(sys.executable, settings)
    try:
        ready = worker.outbox.get(timeout=180)
        if ready["kind"] != "ready":
            raise RuntimeError(ready["message"])
        outputs, timings_ms = [], []
        for index, (positions, jpeg) in enumerate(frames):
            start = perf_counter()
            if len(positions) == 7 and ready["state_dim"] == 8 and not any(positions):
                positions = [*positions, 1.0]
            worker.submit({"positions": positions, "generation": 1, "request_id": index}, jpeg)
            response = worker.outbox.get(timeout=180)
            if response["kind"] != "actions":
                raise RuntimeError(response["message"])
            timings_ms.append((perf_counter() - start) * 1000)
            assert (response["generation"], response["request_id"]) == (1, index)
            targets = np.asarray(response["actions"])
            assert targets.shape == (ready["steps"], ready["state_dim"]) and np.isfinite(targets).all()
            outputs.append(targets)
        label = "torch" if settings.backend == "torch" else f"tensorrt_{settings.trt_precision}"
        print(f"{label}: {len(outputs)} × {targets.shape}, end-to-end ms {np.round(timings_ms, 1).tolist()}", flush=True)
        return np.asarray(outputs)
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--checkpoint-path", default=PARAMETERS["checkpoint_path"])
    parser.add_argument("--export-path", default=PARAMETERS["export_path"])
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    frames = observations(args.dataset, args.frames)
    expected = run(ModelSettings("torch", args.checkpoint_path, args.export_path, "fp32", args.device), frames)
    if args.device == "cpu" or expected.shape[-1] != 7:
        return
    for precision in ("fp32", "fp16"):
        result = run(ModelSettings("tensorrt", args.checkpoint_path, args.export_path, precision, args.device), frames)
        difference = float(np.rad2deg(np.abs(expected[:, :10] - result)).max())
        print(f"tensorrt_{precision}: maximum error over first 10 steps = {difference:.6f}°")
        if precision == "fp32" and difference > 0.1:
            raise AssertionError("FP32 maximum joint error exceeds 0.1°")


if __name__ == "__main__":
    main()
