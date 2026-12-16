"""Compare DDPM settings on raw RM75 recordings with measured future TCP labels."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import cv2
import numpy as np
import pyarrow.parquet as pq

from lerobot_infer.config import checkpoint_dir, load_config
from lerobot_infer.model import ModelSettings
from lerobot_infer.tcp import EpisodeStartTCPActionSpace, _rotation, _rotvec
from lerobot_infer.worker import Worker


def windows(root, calibration, episodes, count):
    space = EpisodeStartTCPActionSpace(calibration)
    for episode in episodes:
        folder = root / "raw/episodes" / f"{episode:06d}"
        table = pq.read_table(folder / "samples.parquet", columns=["state", "image_stamp_ns"])
        stamps = table["image_stamp_ns"].to_numpy()
        gaps = np.diff(stamps)
        continuous = (gaps > 0) & (gaps <= 50_000_000)
        valid = [i for i in range(1, len(stamps) - 8) if continuous[i - 1:i + 8].all()]
        if len(valid) < count:
            raise ValueError(f"Episode {episode} has only {len(valid)} continuous windows")
        indices = [valid[i] for i in np.linspace(0, len(valid) - 1, count, dtype=int)]
        space.reset()
        states = [space.observation(q)["positions"] for q in table["state"].to_pylist()]
        video = cv2.VideoCapture(str(folder / "right_wrist.avi"))
        try:
            if not video.set(cv2.CAP_PROP_FORMAT, -1):
                raise ValueError("Raw MJPEG input required")
            previous = None
            for i in range(indices[-1] + 1):
                ok, packet = video.read()
                if not ok or not (jpeg := packet.tobytes()).startswith(b"\xff\xd8"):
                    raise ValueError(f"Invalid MJPEG at {episode}/{i}")
                if i in indices:
                    history = [dict(positions=states[i - 1], jpeg=previous)]
                    yield dict(positions=states[i], history=history), jpeg, states[i + 1:i + 9]
                previous = jpeg
        finally:
            video.release()


def predict(python, settings, samples, *, timing=False):
    worker = Worker(python, settings)
    outputs, times = [], []
    stages = []
    try:
        ready = worker.outbox.get(timeout=180)
        if ready["kind"] != "ready":
            raise RuntimeError(ready)
        for i, (request, jpeg, _) in enumerate(samples):
            if timing:
                # 模拟相邻相机帧到达，固定当前帧在提交前已到达 20 ms。
                worker.prefetch(request["history"][0]["jpeg"])
                sleep(1 / 30)
                worker.prefetch(jpeg)
                sleep(0.020)
            start = perf_counter()
            worker.submit(dict(request, request_id=i, generation=1, seed=i % 3), jpeg)
            reply = worker.outbox.get(timeout=60)
            times.append((perf_counter() - start) * 1000)
            if reply["kind"] != "actions" or reply["request_id"] != i:
                raise RuntimeError(reply)
            if timing:
                t = reply["timings"]
                stages.append([times[-1], t["jpeg_ms"] + t["rgb_ms"], t["upload_ms"], t["forward_ms"]])
            outputs.append(reply["actions"])
    finally:
        worker.close()
    if timing:
        names = ["roundtrip_ms", "jpeg_wait_and_pack_ms", "upload_ms", "forward_ms"]
        values = np.percentile(stages, [50, 95, 100], axis=0).round(2).T.tolist()
        print(json.dumps(dict(percentiles=[50, 95, 100], windows=len(samples), **dict(zip(names, values)))))
    return np.array(outputs), np.percentile(times, [50, 95, 100]).round(2).tolist()


def errors(a, b):
    delta = a - b
    rotation = [np.linalg.norm(_rotvec(_rotation(x).T @ _rotation(y)))
                for x, y in zip(a[..., 3:6].reshape(-1, 3), b[..., 3:6].reshape(-1, 3))]
    metrics = dict(mm=np.linalg.norm(delta[..., :3], axis=-1) * 1000,
                   degrees=np.degrees(rotation), opening=np.abs(delta[..., 6]))
    return {k: np.round([np.mean(v), np.percentile(v, 95), np.max(v)], 6).tolist()
            for k, v in metrics.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--timing", action="store_true", help="Time configured model only with camera prefetch")
    parser.add_argument("--sdk-path", type=Path, help="Optional directory containing Robotic_Arm")
    args = parser.parse_args()
    if args.sdk_path:
        sys.path.append(str(args.sdk_path.expanduser()))
    params = load_config(args.config, prediction_only=True)
    settings = ModelSettings.from_params(params)
    if settings.policy_type != "diffusion" or args.windows < 1:
        parser.error("Use a DP profile and a positive window count")
    samples = list(windows(args.session, params["robot_tcp_calibration"], args.episodes, args.windows))
    if args.timing:
        predict(params["worker_python"], replace(settings, profiling_enabled=True), samples, timing=True)
        return
    labels = np.array([label for _, _, label in samples])
    baseline = {}
    root = checkpoint_dir(Path(settings.checkpoint_path).expanduser())
    full_steps = json.loads((root / "config.json").read_text())["num_train_timesteps"]
    for steps in dict.fromkeys([full_steps, settings.dp_num_inference_steps]):
        for optimize in (False, True):
            variant = replace(settings, dp_optimize=optimize, dp_num_inference_steps=steps)
            actions, ms = predict(params["worker_python"], variant, samples)
            if not optimize:
                baseline[steps] = actions
            print(json.dumps(dict(steps=steps, optimize=optimize, windows=len(samples), ms_p50_p95_max=ms,
                                  measured=errors(actions, labels), original=errors(actions, baseline[full_steps]),
                                  same_steps=errors(actions, baseline[steps]))), flush=True)


if __name__ == "__main__":
    main()
