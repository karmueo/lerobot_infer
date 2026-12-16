"""验证推理对照入口可读取 LeRobot 的原始 JPEG 图像列和既有视频列。"""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot_infer import compare_recording
from lerobot_infer.config import IMAGE_KEY


@pytest.mark.parametrize("storage", ["image", "video"])
def test_compare_recording_dataset_frame_preserves_rgb(tmp_path, monkeypatch, capsys, storage):
    """同一观测以归一化图像或 uint8 视频输入时，模型接收相同 RGB。"""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    torch = pytest.importorskip("torch")
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    raw = tmp_path / "raw/episodes/000000"
    raw.mkdir(parents=True)
    pq.write_table(pa.table({"image_stamp_ns": [10, 20]}), raw / "samples.parquet")
    events = [
        {"kind": "start", "generation": 1, "settings": {
            "backend": "torch", "checkpoint_path": "test", "export_path": "",
            "trt_precision": "", "device": "cpu",
        }},
        {"kind": "episode", "generation": 1, "episode": 0, "frames": 2},
        {"kind": "request", "generation": 1, "request_id": 2, "stamp_ns": 10,
         "jpeg": "frame.jpg", "positions": [0.0] * 8, "overlap_steps": 0},
    ]
    (diagnostics / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))

    expected = np.arange(60, dtype=np.uint8).reshape(4, 5, 3) * 3
    chw = torch.from_numpy(expected).permute(2, 0, 1)
    if storage == "image":
        chw = chw.float().div(255)

    class Dataset:
        """模拟 LeRobot 返回的两个媒体类型，其他值使用相同的采样。"""

        meta = SimpleNamespace(
            features={IMAGE_KEY: {"dtype": storage}},
            episodes=[{"dataset_from_index": 0, "dataset_to_index": 1}],
        )

        def __getitem__(self, index):
            """返回唯一可供推理的观测。"""
            assert index == 0
            return {"observation.state": torch.zeros(8), IMAGE_KEY: chw}

    class Model:
        """验证送入预测器的帧，并提供固定输出。"""

        state_dim = 8
        n_obs_steps = 1

        def __init__(self, settings):
            """保留模拟入口的构造方式。"""
            assert settings.device == "cpu"

        def predict_rgb(self, state, rgb):
            """验证预测入口的 dtype、布局和像素值。"""
            np.testing.assert_array_equal(state, np.zeros(8))
            assert rgb.dtype == np.uint8
            np.testing.assert_array_equal(rgb, expected)
            return [[0.0] * 8]

    monkeypatch.setattr(compare_recording, "create_model", Model)
    monkeypatch.setattr(compare_recording, "converted_dataset", lambda *_: Dataset())
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path), "--dataset", str(tmp_path / "derived")])
    compare_recording.main()
    assert json.loads(capsys.readouterr().out)["dataset_index"] == 0


@pytest.mark.parametrize("raw_exists", [False, True])
def test_compare_original_jpeg_does_not_read_raw(tmp_path, monkeypatch, capsys, raw_exists):
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    jpeg = b"original jpeg payload"
    (diagnostics / "frame.jpg").write_bytes(jpeg)
    if raw_exists:
        raw = tmp_path / "raw/episodes/000000"
        raw.mkdir(parents=True)
        (raw / "samples.parquet").write_bytes(b"broken parquet")
    events = [
        {"kind": "start", "generation": 1, "settings": {
            "backend": "torch", "checkpoint_path": "test", "export_path": "",
            "trt_precision": "", "device": "cpu",
        }},
        {"kind": "episode", "generation": 1, "episode": 0, "frames": 2},
        {"kind": "request", "generation": 1, "request_id": 2, "stamp_ns": 10,
         "jpeg": "frame.jpg", "positions": [0.0] * 8, "overlap_steps": 0},
    ]
    (diagnostics / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))

    class Model:
        state_dim = 8
        n_obs_steps = 1

        def predict(self, positions, image):
            assert positions == [0.0] * 8
            assert image == jpeg
            return [[0.0] * 8]

    monkeypatch.setattr(compare_recording, "create_model", lambda _settings: Model())
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path)])
    compare_recording.main()
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "original_jpeg" and report["offline_actions"] == [[0.0] * 8]


def test_compare_legacy_ten_step_recording(tmp_path, monkeypatch, capsys):
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    (diagnostics / "frame.jpg").write_bytes(b"jpeg")
    events = [
        {"kind": "start", "generation": 1, "settings": {
            "backend": "torch", "checkpoint_path": "test", "export_path": "", "trt_precision": "", "device": "cpu",
        }},
        {"kind": "request", "generation": 1, "request_id": 1, "stamp_ns": 123,
         "jpeg": "frame.jpg", "positions": [0.0] * 8, "overlap_steps": 0},
        {"kind": "result", "generation": 1, "request_id": 1, "status": "actions", "actions": [[0.] * 8] * 10},
    ]
    (diagnostics / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    model = SimpleNamespace(state_dim=8, n_obs_steps=1, predict=lambda *_: [[0.] * 8] * 10 + [[1.] * 8] * 40)
    monkeypatch.setattr(compare_recording, "create_model", lambda _: model)
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path)])
    compare_recording.main()
    report = json.loads(capsys.readouterr().out)
    assert report["compared_steps"] == 10 and report["max_rad"] == report["gripper_max_abs"] == 0


@pytest.mark.parametrize("history, expected", [
    ([20], [6, 7]),
    ([10, 20], [5, 6, 7]),
    ([30, 30], [7, 7, 7]),
    ([15], None),  # 缺帧
    ([5], None),   # 跨回合
    ([40], None),  # 晚于当前帧
])
def test_dataset_window_replay(tmp_path, monkeypatch, capsys, history, expected):
    settings = dict(backend="torch", checkpoint_path="test", export_path="", trt_precision="", device="cpu")
    request = dict(kind="request", generation=1, request_id=1, stamp_ns=30, positions=[0.] * 7,
                   jpeg="current.jpg", overlap_steps=0, history=[{"stamp_ns": t} for t in history])
    events = [dict(kind="start", generation=1, settings=settings), request]
    mapping = {(1, 5): (0, 0), (1, 10): (1, 0), (1, 20): (1, 1), (1, 30): (1, 2), (1, 40): (1, 3)}
    data = SimpleNamespace(meta=SimpleNamespace(episodes={1: {"dataset_from_index": 5, "dataset_to_index": 9}}))
    reads = []

    def dataset_inputs(data, index, state_dim):
        reads.append(index)
        return np.full(state_dim, index), np.full((2, 4, 3), index, dtype=np.uint8)

    def predict_rgb(state, rgb):
        np.testing.assert_array_equal(state[:, 0], expected)
        np.testing.assert_array_equal(rgb[:, 0, 0, 0], expected)
        return [[0.] * 7]

    model = SimpleNamespace(state_dim=7, n_obs_steps=len(history) + 1, predict_rgb=predict_rgb)
    monkeypatch.setattr(compare_recording, "read_events", lambda _: events)
    monkeypatch.setattr(compare_recording, "raw_frames", lambda *_: mapping)
    monkeypatch.setattr(compare_recording, "converted_dataset", lambda *_: data)
    monkeypatch.setattr(compare_recording, "dataset_inputs", dataset_inputs)
    monkeypatch.setattr(compare_recording, "create_model", lambda _: model)
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path), "--dataset", str(tmp_path)])
    compare_recording.main()
    report = json.loads(capsys.readouterr().out)
    if expected is None:
        assert report["skipped"] == "missing_history"
        assert not reads
    else:
        assert reads == expected
        assert report["dataset_index"] == 7
        assert report["offline_actions"] == [[0.] * 7]


def test_multiframe_replay_rejects_sparse_legacy_request(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "diagnostics"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(b"a")
    (folder / "b.jpg").write_bytes(b"b")
    settings = dict(backend="torch", checkpoint_path="test", export_path="", trt_precision="", device="cpu")
    current = dict(kind="request", generation=1, request_id=1, stamp_ns=2, positions=[2.] * 7,
                   jpeg="b.jpg", overlap_steps=0)
    older = dict(stamp_ns=1, positions=[1.] * 7, jpeg="a.jpg")
    log = [dict(kind="start", generation=1, settings=settings), current,
           dict(current, request_id=2, history=[older])]
    monkeypatch.setattr(compare_recording, "read_events", lambda _: log)
    calls = []

    def predict(states, images):
        calls.append((states, images))
        return [[0.] * 7]

    model = SimpleNamespace(state_dim=7, n_obs_steps=2, predict=predict)
    monkeypatch.setattr(compare_recording, "create_model", lambda _: model)
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path)])
    compare_recording.main()
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert "need n_obs_steps=2" in first["offline_error"]
    assert calls == [([[1.] * 7, [2.] * 7], [b"a", b"b"])]
    assert second["offline_actions"] == [[0.] * 7]


def test_replay_loads_and_warms_only_when_settings_change(tmp_path, monkeypatch, capsys):
    diagnostics = tmp_path / "diagnostics"
    diagnostics.mkdir()
    (diagnostics / "frame.jpg").write_bytes(b"jpeg")
    events = []
    for generation, checkpoint in enumerate(("a", "a", "b"), 1):
        settings = dict(backend="torch", checkpoint_path=checkpoint, export_path="",
                        trt_precision="fp32", device="cpu", model_warmup_steps=2)
        events.append(dict(kind="start", generation=generation, settings=settings))
        events.append(dict(kind="request", generation=generation, request_id=generation,
                           stamp_ns=generation, jpeg="frame.jpg", positions=[0.] * 7, overlap_steps=0))
    monkeypatch.setattr(compare_recording, "read_events", lambda _: events)
    calls = []

    class Model:
        state_dim = 7
        n_obs_steps = 1

        def __init__(self, settings):
            calls.append(settings.checkpoint_path)

        def warmup(self, count):
            calls.append(count)

        def predict(self, positions, jpeg):
            return [positions]

    monkeypatch.setattr(compare_recording, "create_model", Model)
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path)])
    compare_recording.main()
    assert len(capsys.readouterr().out.splitlines()) == 3
    assert calls == ["a", 2, "b", 2]

    monkeypatch.setattr(compare_recording, "converted_dataset", lambda *_: SimpleNamespace(
        meta=SimpleNamespace(episodes=[{"dataset_from_index": 0, "dataset_to_index": 1}])))
    monkeypatch.setattr(compare_recording, "raw_frames", lambda *_: {(1, 1): (0, 1)})
    monkeypatch.setattr(sys, "argv", ["compare_recording", str(tmp_path), "--dataset", str(tmp_path)])
    calls.clear()
    compare_recording.main()
    assert not calls
    assert [json.loads(line)["skipped"] for line in capsys.readouterr().out.splitlines()] == [
        "terminal_frame", "outside_raw_episode", "outside_raw_episode"]


def test_recorded_ddpm_schedule_and_cpu_override():
    options = dict(backend="torch", checkpoint_path="dp", export_path="", trt_precision="fp32",
                   device="cuda:0", policy_type="diffusion", action_space="episode_start_tcp")
    args = SimpleNamespace(checkpoint_path=None, device=None)
    old = compare_recording.replay_settings(options, args)
    assert not old.dp_optimize and old.dp_num_inference_steps == 100
    options.update(dp_optimize=True, dp_num_inference_steps=25)
    assert compare_recording.replay_settings(options, args).dp_optimize
    args.device = "cpu"
    cpu = compare_recording.replay_settings(options, args)
    assert not cpu.dp_optimize and cpu.dp_num_inference_steps == 25
