#!/usr/bin/env python3
"""Run on the LeRobot interpreter. This smoke test never starts ROS."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from lerobot_infer.config import ACTION_STEPS, expected_output_steps, load_config
from lerobot_infer.model import ModelSettings
from lerobot_infer.worker import Worker


def observations(dataset_path, count, steps, state_dim):
    if dataset_path is None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[:, :, 1] = np.arange(1920, dtype=np.uint8)
        ok, jpeg = cv2.imencode(".jpg", image)
        assert ok
        frame = dict(positions=[0.0] * 7 + [1.0] * (state_dim - 7), jpeg=jpeg.tobytes())
        for _ in range(count):
            yield [frame] * steps
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path(dataset_path)
    data = LeRobotDataset(f"local/{root.name}", root=root, video_backend="pyav", return_uint8=True)

    def encode(frame):
        rgb = frame["observation.images.right_wrist"].permute(1, 2, 0).numpy()
        if rgb.dtype != np.uint8:
            rgb = np.rint(rgb * 255).astype(np.uint8)
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        assert ok
        return dict(positions=frame["observation.state"].tolist(), jpeg=jpeg.tobytes())

    for index in np.linspace(0, len(data) - 1, count, dtype=int):
        current = data[int(index)]
        first = int(index) - int(current["frame_index"])
        window = [encode(data[max(first, i)]) for i in range(int(index) - steps + 1, int(index))]
        yield [*window, encode(current)]


def run(settings, args, *, python=sys.executable, expected_steps=None):
    worker = Worker(python, settings)
    try:
        ready = worker.outbox.get(timeout=180)
        if ready["kind"] != "ready":
            raise RuntimeError(ready["message"])
        if expected_steps is not None and ready["steps"] != expected_steps:
            raise ValueError(f"Unexpected output length: {ready}")
        outputs, timings_ms = [], []
        frames = observations(args.dataset, args.frames, ready["n_obs_steps"], ready["state_dim"])
        for index, window in enumerate(frames):
            start = perf_counter()
            worker.submit(dict(positions=window[-1]["positions"], history=window[:-1],
                               generation=1, request_id=index, seed=index), window[-1]["jpeg"])
            response = worker.outbox.get(timeout=180)
            if response["kind"] != "actions":
                raise RuntimeError(response["message"])
            timings_ms.append((perf_counter() - start) * 1000)
            assert (response["generation"], response["request_id"]) == (1, index)
            targets = np.asarray(response["actions"])
            assert targets.shape == (ready["steps"], ready["action_dim"]) and np.isfinite(targets).all()
            outputs.append(targets)
        label = "torch" if settings.backend == "torch" else f"tensorrt_{settings.trt_precision}"
        print(f"{label}: {len(outputs)} × {targets.shape}, end-to-end ms {np.round(timings_ms, 1).tolist()}", flush=True)
        print(f"p50/p95/max ms: {np.percentile(timings_ms, [50, 95, 100]).round(1).tolist()}")
        return np.asarray(outputs), ready["n_obs_steps"]
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device")
    parser.add_argument("--dataset")
    parser.add_argument("--frames", type=int, default=1)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint-path")
    model.add_argument("--config", type=Path)
    parser.add_argument("--export-path", default="")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.config:
        if args.device or args.export_path:
            parser.error("Set device and export_path in the YAML when using --config")
        params = load_config(args.config, prediction_only=True)
        run(ModelSettings.from_params(params), args, python=params["worker_python"],
            expected_steps=expected_output_steps(params))
        return
    args.device = args.device or "cuda:0"
    expected, steps = run(ModelSettings("torch", args.checkpoint_path, args.export_path, "fp32", args.device), args)
    if not args.export_path or args.device == "cpu" or expected.shape[-1] != 7 or steps != 1:
        return
    for precision in ("fp32", "fp16"):
        result, _ = run(ModelSettings("tensorrt", args.checkpoint_path, args.export_path, precision, args.device), args)
        difference = float(np.rad2deg(np.abs(expected[:, :ACTION_STEPS] - result)).max())
        print(f"tensorrt_{precision}: maximum error over first {ACTION_STEPS} steps = {difference:.6f}°")
        if precision == "fp32" and difference > 0.1:
            raise AssertionError("FP32 maximum joint error exceeds 0.1°")


if __name__ == "__main__":
    main()
