"""Compare online policy chunks with offline predictions on the corresponding inputs."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np

from .config import IMAGE_KEY, JOINT_COUNT
from .model import ModelSettings, create_model
from .protocol import window_inputs
from .recording import read_history, recorded_window


def raw_frames(root, episodes, requests):
    import pyarrow.parquet as pq

    wanted = {(r["generation"], frame["stamp_ns"]) for r in requests
              for frame in [*r.get("history", ()), r]}
    mapping = {}
    for event in episodes:
        episode = event["episode"]
        table = root / "raw/episodes" / f"{episode:06d}" / "samples.parquet"
        stamps = pq.read_table(table, columns=["image_stamp_ns"]).column(0)
        for frame, stamp in enumerate(stamps.to_pylist()):
            key = (event["generation"], stamp)
            if key in wanted:
                mapping[key] = (episode, frame)
    return mapping


def converted_dataset(path, episodes):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    data = LeRobotDataset("local/inference", root=path, video_backend="pyav", return_uint8=True)
    names = [f"joint{i}.pos" for i in range(1, 8)] + ["right_gripper.normalized"]
    if data.meta.features["observation.state"]["names"] != names:
        raise ValueError("Converted dataset has a different joint/gripper layout")
    if len(episodes) != data.meta.total_episodes:
        raise ValueError("Episode count differs from the recording")
    for event in episodes:
        info = data.meta.episodes[event["episode"]]
        if int(info["dataset_to_index"]) - int(info["dataset_from_index"]) != event["frames"] - 1:
            raise ValueError(f"Converted episode {event['episode']} has a different length")
    return data


def read_events(diagnostics):
    events = []
    with (diagnostics / "events.jsonl").open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                print("Incomplete final recording event; replaying complete events", file=sys.stderr)
                break
            events.append(json.loads(line))
    return events


def replay_settings(settings, args):
    options = dict(settings)
    if options.get("policy_type") == "diffusion":
        # 旧版录制固定使用完整的 100 步 DDPM。
        options.setdefault("dp_num_inference_steps", 100)
    if args.checkpoint_path:
        options.update(checkpoint_path=args.checkpoint_path, backend="torch")
    if args.device:
        options["device"] = args.device
        if args.device == "cpu":
            options["torch_precision"] = "fp32"
            options["dp_optimize"] = False
    return ModelSettings.from_params(options)


def _window_frames(request, steps, mapping, raw_frame):
    """按时间戳匹配整个窗口，缺帧、跨回合或超出当前帧时跳过该请求。"""
    episode, current_frame = raw_frame
    frames = []
    for observation in recorded_window(request, steps):
        match = mapping.get((request["generation"], observation["stamp_ns"]))
        if match is None:
            return None
        matched_episode, frame = match
        if matched_episode != episode or frame > current_frame:
            return None
        frames.append(frame)
    return frames


def dataset_inputs(data, index, state_dim):
    item = data[index]
    state = item["observation.state"].numpy()[:state_dim]
    image = item[IMAGE_KEY]
    if data.meta.features[IMAGE_KEY]["dtype"] == "image":
        # LeRobot 的 return_uint8 仅作用于视频，图像列返回 0～1 的张量。
        image = image.mul(255).round().byte()
    rgb = image.permute(1, 2, 0).contiguous().numpy()
    return state, rgb


def compare_actions(actions, actual, state_dim, request_id, parser, action_space="joint"):
    if actions is None:
        return {"offline_actions": actual}

    online = np.asarray(actions)
    if online.ndim != 2 or online.shape[1] != state_dim or not 0 < len(online) <= len(actual):
        parser.error(f"Incompatible recorded action shape {online.shape} for request {request_id}")

    if action_space == "episode_start_tcp":
        import torch
        from lerobot.utils.umi_evaluation import action_errors

        errors = action_errors(torch.from_numpy(online[None]), torch.tensor([actual[:len(online)]], dtype=torch.float64))
        return {
            "compared_steps": len(online), "position_max_m": errors["position_m"].max().item(),
            "rotation_max_rad": errors["rotation_rad"].max().item(),
            "gripper_max_abs": errors["gripper"].max().item(),
        }

    delta = np.abs(np.asarray(actual[:len(online)]) - online)
    joints = delta[:, :JOINT_COUNT]
    step, axis = np.unravel_index(joints.argmax(), joints.shape)
    metrics = {
        "compared_steps": len(online),
        "joint_max_rad": joints.max(axis=0).tolist(),
        "worst_step": int(step),
        "worst_joint": int(axis) + 1,
        "max_rad": float(joints[step, axis]),
    }
    if state_dim > JOINT_COUNT:
        metrics["gripper_max_abs"] = float(delta[:, -1].max())
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--dataset", type=Path, help="Use converted LeRobot frames instead of original JPEGs")
    parser.add_argument("--checkpoint-path", help="Use a compatible PyTorch checkpoint")
    parser.add_argument("--device")
    args = parser.parse_args()
    diagnostics = args.session / "diagnostics"
    events = read_events(diagnostics)
    starts = {e["generation"]: e for e in events if e["kind"] == "start"}
    results = {e["request_id"]: e for e in events if e["kind"] == "result"}
    ends = {e["generation"]: e for e in events if e["kind"] == "end"}
    requests = [e for e in events if e["kind"] == "request"]
    episodes = [e for e in events if e["kind"] == "episode"]
    mapping = {}
    if args.dataset:
        if any(start["settings"].get("action_space") == "episode_start_tcp" for start in starts.values()):
            parser.error("TCP replay needs the original episode-start frame. Use diagnostics without --dataset.")
        mapping = raw_frames(args.session, episodes, requests)
        data = converted_dataset(args.dataset, episodes)
    model = loaded_settings = None
    for request in requests:
        generation, request_id = request["generation"], request["request_id"]
        source = "lerobot_dataset" if args.dataset else "original_jpeg"
        report = {
            "request_id": request_id,
            "generation": generation,
            "stamp_ns": request["stamp_ns"],
            "image": request["jpeg"],
            "source": source,
            "overlap_steps": request["overlap_steps"],
        }
        raw_frame = mapping.get((generation, request["stamp_ns"]))
        if raw_frame is not None:
            report["episode"], report["frame"] = raw_frame
        result = results.get(request_id, {})
        end = ends.get(generation, {})
        if end.get("pending") == request_id:
            report["interrupted_by"] = end["reason"]
        report.update(online_status=result.get("status", end.get("reason", "incomplete")),
                      online_model_ms=result.get("model_ms"), online_roundtrip_ms=result.get("roundtrip_ms"))
        if args.dataset:
            if raw_frame is None:
                print(json.dumps(dict(report, skipped="outside_raw_episode")))
                continue
            episode, frame = raw_frame
            info = data.meta.episodes[episode]
            episode_start = int(info["dataset_from_index"])
            index = episode_start + frame
            if index >= int(info["dataset_to_index"]):
                print(json.dumps(dict(report, skipped="terminal_frame")))
                continue

        settings = replay_settings(starts[generation]["settings"], args)
        if settings != loaded_settings:
            # Release the previous model before allocating the next one on the GPU.
            model = None
            with redirect_stdout(sys.stderr):
                model = create_model(settings)
                if settings.model_warmup_steps:
                    model.warmup(settings.model_warmup_steps)
            loaded_settings = settings
        if model.state_dim != len(request["positions"]):
            parser.error(f"Model dimension {model.state_dim} differs from request {request_id}")
        if settings.adapter.requires_seed:
            if type(request.get("seed")) is not int:
                parser.error(f"Missing {settings.policy_type} seed for request {request_id}")
            model.prepare_request(request)
            report["seed"] = request["seed"]
        steps = model.n_obs_steps
        report["n_obs_steps"] = steps
        try:
            if args.dataset:
                frames = _window_frames(request, steps, mapping, raw_frame)
                if frames is None:
                    print(json.dumps(dict(report, skipped="missing_history")))
                    continue
                inputs = [dataset_inputs(data, episode_start + offset, model.state_dim) for offset in frames]
                if steps == 1:
                    state, rgb = inputs[0]
                else:
                    states, images = zip(*inputs)
                    state, rgb = np.stack(states), np.stack(images)
                started = perf_counter()
                actual = model.predict_rgb(state, rgb)
                report["dataset_index"] = index
            else:
                jpeg = (diagnostics / request["jpeg"]).read_bytes()
                history = read_history(diagnostics, request, steps)
                inputs = window_inputs(dict(request, history=history), jpeg, steps)
                started = perf_counter()
                actual = model.predict(*inputs)
        except (ValueError, FileNotFoundError) as exc:
            print(json.dumps(dict(report, offline_error=str(exc))))
            continue
        report["offline_ms"] = (perf_counter() - started) * 1000
        report.update(compare_actions(result.get("actions"), actual, model.state_dim,
                                      request_id, parser, settings.action_space))
        print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
