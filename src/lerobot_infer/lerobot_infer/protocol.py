"""Length-prefixed JSON metadata and JPEG over private subprocess pipes."""

import json
import struct

_LENGTHS = struct.Struct("!II")
_MAX_METADATA = 16_384
_MAX_JPEG = 16 * 1024 * 1024


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Model worker connection closed")
    return data


def receive(stream):
    json_size, jpeg_size = _LENGTHS.unpack(_read_exact(stream, _LENGTHS.size))
    if not 0 < json_size <= _MAX_METADATA or jpeg_size > _MAX_JPEG:
        raise ValueError("Invalid model message length")
    metadata = json.loads(_read_exact(stream, json_size))
    return metadata, _read_exact(stream, jpeg_size)


def send(stream, metadata, jpeg=b""):
    body = json.dumps(metadata, allow_nan=False).encode()
    if not 0 < len(body) <= _MAX_METADATA or len(jpeg) > _MAX_JPEG:
        raise ValueError("Model message exceeds size limit")
    stream.write(_LENGTHS.pack(len(body), len(jpeg)))
    stream.write(body)
    stream.write(jpeg)
    stream.flush()
