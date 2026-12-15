from io import BytesIO
from unittest.mock import Mock

import pytest

from lerobot_infer.model import ActModel
from lerobot_infer.model_worker import wait_for_request
from lerobot_infer.protocol import send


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
