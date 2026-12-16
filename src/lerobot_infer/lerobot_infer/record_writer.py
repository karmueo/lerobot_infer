"""Write HandUMI raw episodes and the exact model requests in a separate process."""

from contextlib import ExitStack
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2
from handumi.dataset.jpeg import decode_jpeg_bgr
from PIL import Image
from record_dataset import RecordDataset

from .protocol import receive


def jpeg_size(jpeg):
    # Validate in memory before the episode can append a Parquet row or video packet.
    if not jpeg.startswith(b"\xff\xd8") or b"\xff\xd9" not in jpeg:
        return None
    try:
        with Image.open(BytesIO(jpeg), formats=["JPEG"]) as image:
            width, height = image.size
        decode_jpeg_bgr(jpeg, (height, width, 3), "腕部相机")
        return width, height
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error):
        return None


def record(root, stream):
    diagnostics = root / "diagnostics"
    diagnostics.mkdir(parents=True)
    with ExitStack() as stack:
        log = stack.enter_context((diagnostics / "events.jsonl").open("x", encoding="utf-8"))
        run = stack.enter_context(ExitStack())
        dataset = episode = None
        count = last_stamp = 0
        generation = None
        raw_busy = False
        raw = root / "raw"

        def event(data):
            log.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
            log.flush()

        def finish_segment():
            nonlocal episode, count, last_stamp
            if episode is not None:
                if count >= 2:
                    index = dataset.saved_episodes
                    episode.finish()
                    event(dict(kind="episode", generation=generation, episode=index, frames=count))
                else:
                    episode.close()
                episode = None
            count = last_stamp = 0

        try:
            while True:
                meta, jpeg = receive(stream)
                kind = meta["kind"]
                if kind == "frame":
                    stamp = meta["stamp_ns"]
                    size = jpeg_size(jpeg)
                    if size is None:
                        finish_segment()
                        event(dict(kind="gap", generation=generation, stamp_ns=stamp, reason="invalid_jpeg"))
                        continue
                    if last_stamp and not 0 < stamp - last_stamp <= 50_000_000:
                        finish_segment()
                    if dataset is None:
                        try:
                            dataset = run.enter_context(RecordDataset(
                                raw, "local/inference", "pick and place", resume=raw.exists()
                            ))
                        except BlockingIOError:
                            if not raw_busy:
                                event(dict(kind="gap", generation=generation, stamp_ns=stamp, reason="raw_locked"))
                            raw_busy = True
                            continue
                        raw_busy = False
                    expected_size = episode.size if episode is not None else dataset.size
                    if expected_size is not None and size != expected_size:
                        finish_segment()
                        event(dict(kind="gap", generation=generation, stamp_ns=stamp, reason="jpeg_size_changed"))
                        continue
                    if episode is None:
                        episode = dataset.episode()
                    episode.add(stamp, meta["state"], meta["command"], jpeg,
                                actual_tcp=meta.get("actual_tcp"), target_tcp=meta.get("target_tcp"))
                    last_stamp = stamp
                    count += 1
                elif kind == "gap":
                    finish_segment()
                elif kind == "request":
                    filename = f"request_{meta['request_id']:08d}.jpg"
                    (diagnostics / filename).write_bytes(jpeg)
                    for index, frame in enumerate(meta.get("history", ())):
                        name = f"request_{meta['request_id']:08d}_history_{index:03d}.jpg"
                        (diagnostics / name).write_bytes(frame["jpeg"])
                        frame["jpeg"] = name
                    event(dict(meta, jpeg=filename))
                else:
                    if kind == "start":
                        generation = meta["generation"]
                    if kind in ("end", "close"):
                        finish_segment()
                        run.close()
                        dataset = None
                        raw_busy = False
                    event(meta)
                    if kind == "end":
                        print(f"Recording finalized for generation {generation}: {root}", flush=True)
                    if kind == "close":
                        return
        finally:
            if episode is not None:
                episode.close()


if __name__ == "__main__":
    record(Path(sys.argv[1]), sys.stdin.buffer)
