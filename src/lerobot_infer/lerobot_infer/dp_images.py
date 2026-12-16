"""Bounded JPEG prefetch for the two-frame DP worker."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import cv2
import numpy as np

from .config import IMAGE_SHAPE


def decode_rgb(data):
    if not isinstance(data, bytes) or not data:
        raise ValueError("Expected nonempty JPEG bytes")
    direct = hasattr(cv2, "IMREAD_COLOR_RGB")
    flag = cv2.IMREAD_COLOR_RGB if direct else cv2.IMREAD_COLOR
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    if image is None or image.shape != (*IMAGE_SHAPE[1:], 3):
        raise ValueError("Expected a decodable 1920x1080 JPEG")
    return image if direct else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class FrameDecoder:
    """Share in-flight decodes by exact JPEG content, never by arrival order."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dp-jpeg")
        self.frames = OrderedDict()
        self.lock = Lock()

    def _get(self, data, *, speculative=False):
        with self.lock:
            if data in self.frames:
                return self.frames[data]
            # 预解码只占空闲槽位。当前请求即使未命中也必须处理指定的帧。
            if speculative and sum(not job.done() for job in self.frames.values()) >= 2:
                return None
            job = self.pool.submit(decode_rgb, data)
            self.frames[data] = job
            if len(self.frames) > 3:
                self.frames.popitem(last=False)
            return job

    def prefetch(self, data):
        self._get(data, speculative=True)

    def pair(self, frames):
        if not isinstance(frames, (list, tuple)) or len(frames) != 2:
            raise ValueError("Expected 2 JPEG frames")
        if not all(isinstance(data, bytes) and data for data in frames):
            raise ValueError("Expected nonempty JPEG bytes")
        jobs = [self._get(data) for data in frames]
        return [job.result() for job in jobs]
