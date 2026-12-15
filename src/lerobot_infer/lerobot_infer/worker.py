"""Bridge Python runtimes with one in-flight request."""

from dataclasses import asdict
import os
from pathlib import Path
from queue import Full, Queue
import subprocess
from threading import Thread
from time import monotonic

from .protocol import receive, send


class Worker:
    def __init__(self, interpreter, settings):
        self.inbox = Queue(maxsize=1)
        self.outbox = Queue()
        options = [f"--{name.replace('_', '-')}={value}" for name, value in asdict(settings).items()]
        # Keep the package importable in the worker without the inherited ROS
        # Python 3.10 search paths. The worker's regular stdout remains available for logs.
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parent.parent))
        child_read, parent_write = os.pipe()
        parent_read, child_write = os.pipe()
        try:
            self.process = subprocess.Popen(
                [interpreter, "-m", "lerobot_infer.model_worker", str(child_read), str(child_write), *options],
                env=env,
                pass_fds=(child_read, child_write),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
            )
        except BaseException:
            os.close(parent_read)
            os.close(parent_write)
            raise
        finally:
            os.close(child_read)
            os.close(child_write)
        self.reader = os.fdopen(parent_read, "rb")
        self.writer = os.fdopen(parent_write, "wb")
        self.thread = Thread(target=self._run, name="act-worker-io", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with self.reader, self.writer:
                message, _ = receive(self.reader)
                self.outbox.put(message)
                if message["kind"] != "ready":
                    return
                while request := self.inbox.get():
                    metadata, jpeg = request
                    send(self.writer, metadata, jpeg)
                    response, _ = receive(self.reader)
                    response["received"] = monotonic()
                    self.outbox.put(response)
        except (OSError, EOFError, ValueError) as exc:
            self.outbox.put({"kind": "fatal", "message": str(exc)})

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
