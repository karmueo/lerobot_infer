"""Nonblocking transport to the HandUMI recording interpreter."""

from datetime import datetime
import os
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
from tempfile import mkdtemp
from threading import Event, Thread

from .protocol import send


def recorded_window(request, steps):
    """只截取该请求内的连续观测，旧录制缺历史时不能用上次重规划替代。"""
    frames = [*request.get("history", ()), request]
    if len(frames) < steps:
        raise ValueError(f"Request {request['request_id']} has {len(frames)} frame(s), need n_obs_steps={steps}")
    return frames[-steps:]


def read_history(folder, request, steps):
    return [dict(frame, jpeg=(folder / frame["jpeg"]).read_bytes())
            for frame in recorded_window(request, steps)[:-1]]


class Recorder:
    def __init__(self, directory):
        name = datetime.now().strftime("infer_record_%Y%m%d_%H%M%S")
        self.queue = Queue(maxsize=64)
        self.finished = Event()
        self.path = None
        self.error = None
        self.process = None
        self.thread = None
        parent = Path(directory).expanduser().absolute()
        try:
            parent.mkdir(parents=True, exist_ok=True)
            self.path = Path(mkdtemp(prefix=f"{name}_", dir=parent))
        except OSError as exc:
            self.error = str(exc)
            self.finished.set()
            return
        self.thread = Thread(target=self._write, name="observation-recorder", daemon=True)
        self.thread.start()

    def put(self, kind, jpeg=b"", **metadata):
        if self.finished.is_set():
            return
        try:
            self.queue.put_nowait((dict(metadata, kind=kind), jpeg))
        except Full:
            self.error = f"Recording queue full at {kind}, generation {metadata.get('generation')}"
            self.finished.set()

    def _write(self):
        root = Path(os.environ.get("HANDUMI_ROOT", "/home/scl/work/handumi-sw"))
        python = os.environ.get("HANDUMI_PYTHON") or root / ".venv/bin/python"
        paths = [Path(__file__).resolve().parent.parent, root / "ros2/src/umi_record/scripts"]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
        try:
            with subprocess.Popen(
                [python, "-m", "lerobot_infer.record_writer", self.path],
                env=env, stdin=subprocess.PIPE, start_new_session=True,
            ) as process:
                self.process = process
                try:
                    while True:
                        try:
                            meta, jpeg = self.queue.get(timeout=0.1)
                        except Empty:
                            if process.poll() is not None:
                                raise RuntimeError(f"Recording process exited ({process.returncode})")
                            if self.finished.is_set() and self.queue.empty():
                                break
                            continue
                        send(process.stdin, meta, jpeg)
                    send(process.stdin, {"kind": "close", "reason": self.error or "shutdown"})
                finally:
                    process.stdin.close()
                if process.wait():
                    raise RuntimeError(f"Recording process exited ({process.returncode})")
        except Exception as exc:
            self.error = str(exc)
            self.finished.set()

    def close(self):
        self.finished.set()
        if self.thread is None:
            return
        self.thread.join(timeout=15)
        if self.thread.is_alive() and self.process is not None:
            self.error = "Recording process timed out while finalizing"
            self.process.kill()
            self.thread.join(timeout=2)
