"""通过管道连接模型进程，将单个在途请求的响应交回调用方。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import os
from pathlib import Path
from queue import Full, Queue
import subprocess
from threading import Thread
from time import monotonic

from .protocol import receive, send


class Worker:
    """在独立 I/O 线程中转发请求，通知回调只负责唤醒接收方。"""

    def __init__(self, interpreter, settings, *, notify=None):
        """按模型配置启动指定解释器，消息入队后可调用无参通知函数。"""
        self.notify = notify
        self.inbox = Queue(maxsize=1)
        self.outbox = Queue()
        options = [f"--{name.replace('_', '-')}={value}" for name, value in asdict(settings).items()]
        # Keep the package importable in the worker without the inherited ROS
        # Python 3.10 search paths. The worker's regular stdout remains available for logs.
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent))
        child_read, parent_write = os.pipe()
        parent_read, child_write = os.pipe()
        self.image_writer = None
        self.image_send = None
        optimized = settings.policy_type == "diffusion" and settings.dp_optimize
        if optimized:
            image_read, image_write = os.pipe()
            options.append(f"--image-fd={image_read}")
        try:
            self.process = subprocess.Popen(
                [interpreter, "-m", "lerobot_infer.model_worker", str(child_read), str(child_write), *options],
                env=env,
                pass_fds=(child_read, child_write, image_read) if optimized else (child_read, child_write),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
        except BaseException:
            os.close(parent_read)
            os.close(parent_write)
            if optimized:
                os.close(image_write)
            raise
        finally:
            os.close(child_read)
            os.close(child_write)
            if optimized:
                os.close(image_read)
        if optimized:
            self.image_writer = os.fdopen(image_write, "wb", buffering=0)
            self.image_sender = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dp-prefetch")
        self.reader = os.fdopen(parent_read, "rb")
        self.writer = os.fdopen(parent_write, "wb")
        self.thread = Thread(target=self._run, name="policy-worker-io", daemon=True)
        self.thread.start()

    def _deliver(self, message):
        """先将响应放入队列，再唤醒执行器，离线工具仍可直接读取队列。"""
        self.outbox.put(message)
        if self.notify is not None:
            self.notify()

    def _run(self):
        """转发模型就绪消息、推理结果及管道错误。"""
        try:
            with self.reader, self.writer:
                message, _ = receive(self.reader)
                self._deliver(message)
                if message["kind"] != "ready":
                    return
                while request := self.inbox.get():
                    metadata, jpeg = request
                    send(self.writer, metadata, jpeg)
                    response, _ = receive(self.reader)
                    response["received"] = monotonic()
                    self._deliver(response)
        except (OSError, EOFError, ValueError) as exc:
            self._deliver({"kind": "fatal", "message": str(exc)})

    def prefetch(self, jpeg):
        # 仅作推测性预取。独立管道忙时跳过，完整请求始终携带原图。
        if self.image_writer is None:
            return
        if self.image_send is not None:
            if not self.image_send.done():
                return
            if self.image_send.exception() is not None:
                # 预取失败时仍由常规请求解码两帧，避免向损坏的管道继续写入。
                self.image_sender.shutdown()
                self.image_writer.close()
                self.image_writer = None
                return
        self.image_send = self.image_sender.submit(send, self.image_writer, {}, jpeg)

    def submit(self, metadata, jpeg):
        self.inbox.put_nowait((metadata, jpeg))

    def close(self):
        try:
            self.inbox.put_nowait(None)
        except Full:
            pass
        try:
            self.process.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=1)
        if self.image_writer is not None:
            self.image_sender.shutdown()
            self.image_writer.close()
