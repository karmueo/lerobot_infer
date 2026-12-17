"""从 HandUMI 提取原始录制所需的 JPEG 校验、AVI 封装和文件写入。"""

from __future__ import annotations

import io
import json
import os
import tempfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO, Self

import av
import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

# 原始 AVI 使用固定帧率，实际采集时间保存在样本表中。
FPS = 30


def _has_jpeg_markers(payload: bytes) -> bool:
    """检查帧首和结束标记，允许相机在结束标记后填充字节。"""
    return payload.startswith(b"\xff\xd8") and b"\xff\xd9" in payload


def read_jpeg_size(jpeg: bytes, camera: str) -> tuple[int, int]:
    """校验 JPEG 边界及图像头，返回像素宽高，避免在线解码和重新压缩。"""
    if not _has_jpeg_markers(jpeg):
        raise ValueError(f"{camera} JPEG 不完整")
    with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as image:
        return image.size


def decode_jpeg_bgr(jpeg: bytes, shape: Sequence[int], description: str) -> np.ndarray:
    """以实机使用的 OpenCV 模式解码，并检查像素尺寸与通道数。"""
    if not isinstance(jpeg, bytes) or not _has_jpeg_markers(jpeg):
        raise ValueError(f"JPEG 帧不完整：{description}")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != tuple(shape):
        raise ValueError(f"JPEG 解码失败或尺寸不符：{description}")
    return image


class MjpegAvi:
    """把原始 JPEG 字节作为关键帧写入固定 30 FPS 的 AVI。"""

    def __init__(self, output: str | Path | BinaryIO, *, width: int, height: int) -> None:
        """保存目标和预期图像尺寸，第一帧到达后才打开容器。"""
        self._output = str(output) if isinstance(output, Path) else output
        self._size = (width, height)
        self._container = None
        self.count = 0

    def __enter__(self) -> Self:
        """返回封装器，调用方在退出上下文时封口。"""
        return self

    def __exit__(self, *exc: object) -> None:
        """关闭 AVI 并写入索引。"""
        if self._container is not None:
            self._container.close()

    def append(self, jpeg: bytes) -> None:
        """用首包建立解码流模板，随后逐包原样封装。"""
        if self._container is None:
            with av.open(io.BytesIO(jpeg), format="mjpeg", options={"framerate": str(FPS)}) as source:
                stream = source.streams.video[0]
                if (stream.width, stream.height) != self._size:
                    raise ValueError(f"实际 JPEG 尺寸与录制配置 {self._size} 不符")
                self._container = av.open(self._output, mode="w", format="avi")
                self._stream = self._container.add_stream_from_template(stream, opaque=True)
                self._stream.time_base = Fraction(1, FPS)
        packet = av.Packet(jpeg)
        packet.stream = self._stream
        packet.time_base = Fraction(1, FPS)
        packet.pts = packet.dts = self.count
        packet.duration = 1
        packet.is_keyframe = True
        self._container.mux(packet)
        self.count += 1


class _ParquetRows:
    """用有界行缓冲写 Parquet row group。"""

    def __init__(self, path: Path, *, schema: pa.Schema | None = None) -> None:
        """批量追加行，未指定列类型时从首批数据推断。"""
        self.schema = schema
        self.path = path
        self.rows: list[dict] = []
        self.writer: pq.ParquetWriter | None = None

    def __enter__(self) -> Self:
        """返回表写入器。"""
        return self

    def __exit__(self, *exc: object) -> None:
        """正常结束时刷盘，失败时也尝试封口已写的行。"""
        try:
            if exc[0] is None:
                self.flush()
        finally:
            if self.writer is not None:
                self.writer.close()

    def append(self, row: dict) -> None:
        """缓存一行，累计 128 行时写盘。"""
        self.rows.append(row)
        if len(self.rows) >= 128:
            self.flush()

    def flush(self) -> None:
        """把当前批次写入一个 Parquet row group。"""
        if not self.rows:
            return
        table = pa.Table.from_pylist(self.rows, schema=self.writer.schema if self.writer else self.schema)
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="snappy")
        self.writer.write_table(table)
        self.rows.clear()


def write_json(path: Path, data: dict) -> None:
    """先写临时文件，再原子发布 JSON 清单。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
