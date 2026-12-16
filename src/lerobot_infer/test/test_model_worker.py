from io import BytesIO
from unittest.mock import Mock

import pytest

from lerobot_infer.config import IMAGE_KEY
from lerobot_infer.model import ActModel, _act_window_features
from lerobot_infer.model_worker import wait_for_request
from lerobot_infer.protocol import receive, send, valid_actions, window_inputs


def test_only_complete_numeric_chunks_reach_scheduler():
    step = [0] * 6 + [0.25]
    assert valid_actions([step] * 8, 8, 7)
    assert not valid_actions([step] * 7, 8, 7)
    for invalid in (None, step[:-1], [False] * 7, ["0"] * 7, [float("nan")] * 7, [float("inf")] * 7):
        assert not valid_actions([step] * 7 + [invalid], 8, 7)


def test_act_window_excludes_only_auxiliary_tcp_states():
    required = {"observation.state": Mock(type="STATE"), IMAGE_KEY: Mock(type="VISUAL")}
    features = dict(required)
    for name in ("actual_tcp", "target_tcp", "tcp_valid"):
        features[f"observation.{name}"] = Mock(type="STATE")
    assert _act_window_features(features) == required
    assert len(features) == 5
    for key in ("observation.actual_tcp", "observation.environment_state"):
        with pytest.raises(ValueError, match=key):
            _act_window_features({**features, key: Mock(type="ENV")})


def test_history_transport_preserves_frame_boundaries():
    history = [dict(stamp_ns=i, positions=[i] * 7, jpeg=bytes([i]) * (i + 1)) for i in (1, 2)]
    meta = dict(request_id=1, history=history, stamp_ns=3, positions=[3] * 7)
    stream = BytesIO()
    send(stream, meta, b"current")
    send(stream, {"kind": "close"})
    stream.seek(0)
    request, jpeg = receive(stream)
    assert request == meta
    assert window_inputs(request, jpeg, 3) == ([[i] * 7 for i in (1, 2, 3)],
                                              [b"\x01\x01", b"\x02\x02\x02", b"current"])
    assert receive(stream) == ({"kind": "close"}, b"")
    with pytest.raises(ValueError, match="Expected 2"):
        window_inputs(request, jpeg, 2)
    with pytest.raises(EOFError):
        receive(BytesIO(stream.getvalue()[:40]))


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_jpeg_window_preserves_rgb_and_frame_order(monkeypatch, steps):
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    from lerobot_infer import model as adapter

    monkeypatch.setattr(adapter, "IMAGE_SHAPE", (3, 8, 12))
    model = ActModel.__new__(ActModel)
    model.cv2, model.np = cv2, np
    model.n_obs_steps, model.profile, model.timings = steps, True, {}
    model.predict_rgb = lambda state, rgb: rgb
    frames, expected = [], []
    for i in range(steps):
        bgr = np.full((8, 12, 3), (10, 30, 80 + 40 * i), dtype=np.uint8)
        ok, jpeg = cv2.imencode(".jpg", bgr)
        assert ok
        frames.append(jpeg.tobytes())
        expected.append(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[:, :, ::-1])

    rgb = model.predict([], frames[0] if steps == 1 else frames)
    np.testing.assert_array_equal(rgb, expected[0] if steps == 1 else np.stack(expected))
    assert rgb.flags.c_contiguous
    assert model.timings["jpeg_ms"] >= 0 and model.timings["rgb_ms"] >= 0
    if steps > 1:
        decode = Mock(wraps=cv2.imdecode)
        monkeypatch.setattr(cv2, "imdecode", decode)
        padded = model.predict([], [memoryview(frames[0]).tobytes() for _ in range(steps)])
        np.testing.assert_array_equal(padded, np.stack([expected[0]] * steps))
        assert decode.call_count == 1
    frames[-1] = b"invalid"
    with pytest.raises(ValueError, match="decodable"):
        model.predict([], frames[0] if steps == 1 else frames)


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_explicit_tensor_layout(monkeypatch, steps):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from lerobot_infer import model as adapter

    monkeypatch.setattr(adapter, "IMAGE_SHAPE", (3, 2, 4))
    model = ActModel.__new__(ActModel)
    model.torch, model.np, model.device = torch, np, torch.device("cpu")
    model.n_obs_steps, model.state_dim, model.action_dim, model.steps = steps, 8, 8, 50
    model.pre = model.post = lambda x: x
    model.exported = None
    model.fp16 = model.profile = False
    model.policy = Mock()
    model.policy.predict_action_chunk.return_value = torch.zeros((1, 50, 8))
    states = np.arange(steps, dtype=np.float32)[:, None] * np.ones((steps, 8)) / steps
    images = np.stack([np.full((2, 4, 3), i, dtype=np.uint8) for i in range(steps)])
    if steps == 1:
        states, images = states[0], images[0]
    assert len(model.predict_rgb(states, images)) == 50
    batch = model.policy.predict_action_chunk.call_args.args[0]
    np.testing.assert_allclose(batch["observation.state"].numpy(), states[None])
    np.testing.assert_allclose(batch[adapter.IMAGE_KEY].numpy(), np.moveaxis(images, -1, -3)[None] / 255)
    if steps > 1:
        with pytest.raises(ValueError, match="shape"):
            model.predict_rgb(states[0], images)
        states[0, -1] = 1.5
        with pytest.raises(ValueError, match="gripper"):
            model.predict_rgb(states, images)


def test_keepalive_only_runs_while_pipe_is_idle(monkeypatch):
    stream = BytesIO()
    send(stream, {"request_id": 1}, b"frame")
    stream.seek(0)
    pulse = Mock()
    poll = Mock(side_effect=[([], [], []), ([stream], [], []), ([stream], [], [])])
    monkeypatch.setattr("lerobot_infer.model_worker.select.select", poll)
    assert wait_for_request(stream, pulse) == ({"request_id": 1}, b"frame")
    with pytest.raises(EOFError):
        wait_for_request(stream, pulse)
    pulse.zero_.assert_called_once_with()
    poll.assert_called_with([stream], [], [], 0.25)


def test_disabled_keepalive_does_not_poll():
    stream = BytesIO()
    send(stream, {"request_id": 2})
    stream.seek(0)
    assert wait_for_request(stream, None) == ({"request_id": 2}, b"")


@pytest.mark.parametrize("index", [None, 0, 1, 2])
def test_cuda_selection_preserves_default_device(index):
    model = ActModel.__new__(ActModel)
    model.torch = Mock()
    cuda = model.torch.cuda
    cuda.is_available.return_value = True
    cuda.device_count.return_value = 2
    device = Mock(index=index)
    if index == 2:
        with pytest.raises(RuntimeError, match="unavailable"):
            model._select_cuda(device)
        cuda.set_device.assert_not_called()
        return
    model._select_cuda(device)
    if index is None:
        cuda.set_device.assert_not_called()
    else:
        cuda.set_device.assert_called_once_with(device)
