"""Length-prefixed JSON metadata and JPEG over private subprocess pipes."""

import json
import math
import struct

_LENGTHS = struct.Struct("!II")
_MAX_METADATA = 32_768
_MAX_JPEG = 16 * 1024 * 1024


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Model worker connection closed")
    return data


def _receive_frame(stream):
    json_size, jpeg_size = _LENGTHS.unpack(_read_exact(stream, _LENGTHS.size))
    if not 0 < json_size <= _MAX_METADATA or jpeg_size > _MAX_JPEG:
        raise ValueError("Invalid model message length")
    metadata = json.loads(_read_exact(stream, json_size))
    return metadata, _read_exact(stream, jpeg_size)


def _send_frame(stream, metadata, jpeg):
    body = json.dumps(metadata, allow_nan=False).encode()
    if not 0 < len(body) <= _MAX_METADATA or len(jpeg) > _MAX_JPEG:
        raise ValueError("Model message exceeds size limit")
    stream.write(_LENGTHS.pack(len(body), len(jpeg)))
    stream.write(body)
    stream.write(jpeg)


def receive(stream):
    metadata, jpeg = _receive_frame(stream)
    count = metadata.pop("_history_count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("Invalid history frame count")
    if count:
        history = []
        for _ in range(count):
            frame, data = _receive_frame(stream)
            history.append(dict(frame, jpeg=data))
        metadata["history"] = history
    return metadata, jpeg


def send(stream, metadata, jpeg=b""):
    # 各历史帧沿用独立的长度限制，避免拼接大图或在 JSON 中编码 JPEG。
    header = metadata.copy()
    history = header.pop("history", ())
    if history:
        header["_history_count"] = len(history)
    _send_frame(stream, header, jpeg)
    for frame in history:
        fields = frame.copy()
        data = fields.pop("jpeg")
        _send_frame(stream, fields, data)
    stream.flush()


def valid_actions(actions, steps, dim):
    """Check the complete JSON action chunk before handing it to the scheduler."""
    if not isinstance(actions, list) or len(actions) != steps:
        return False
    for action in actions:
        if not isinstance(action, list) or len(action) != dim:
            return False
        if not all(type(value) in (int, float) and math.isfinite(value) for value in action):
            return False
    return True


def window_inputs(request, jpeg, steps):
    """录制回放与在线推理使用相同的帧顺序，禁止用稀疏的上次请求补帧。"""
    history = request.get("history", ())
    if len(history) != steps - 1:
        raise ValueError(f"Expected {steps} observation frames, received {len(history) + 1}")
    if steps == 1:
        return request["positions"], jpeg
    states = [frame["positions"] for frame in history] + [request["positions"]]
    images = [frame["jpeg"] for frame in history] + [jpeg]
    return states, images
