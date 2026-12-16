"""Verify recording preserves valid segments and diagnostics across recoverable input errors."""

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import time

import pytest

from lerobot_infer import recording


def test_same_second_recorders_reserve_distinct_directories(tmp_path, monkeypatch):
    class FixedClock:
        @staticmethod
        def now():
            return datetime(2026, 12, 11, 12, 30)

    monkeypatch.setattr(recording, "datetime", FixedClock)
    monkeypatch.setattr(recording.Recorder, "_write", lambda self: self.finished.wait())
    first = recording.Recorder(tmp_path)
    second = recording.Recorder(tmp_path)
    try:
        assert first.path != second.path
        assert all(path.is_dir() and path.name.startswith("infer_record_20261211_123000_")
                   for path in (first.path, second.path))
    finally:
        first.close()
        second.close()


@pytest.fixture
def recorder(tmp_path):
    handumi = Path(os.environ.get("HANDUMI_ROOT", "/home/scl/work/handumi-sw"))
    python = Path(os.environ.get("HANDUMI_PYTHON") or handumi / ".venv/bin/python")
    if not python.is_file():
        pytest.skip("HandUMI writer not installed")
    writer = recording.Recorder(tmp_path)
    try:
        yield writer
    finally:
        writer.close()


@pytest.fixture
def jpeg():
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    ok, encoded = cv2.imencode(".jpg", np.zeros((32, 48, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def frame(recorder, generation, index, jpeg):
    recorder.put("frame", jpeg, generation=generation, stamp_ns=1_000_000_000 + index * 33_000_000,
                 state=[0.0] * 8, command=[0.0] * 8)


def events(recorder):
    log = recorder.path / "diagnostics/events.jsonl"
    if not log.is_file():
        return []
    return [json.loads(line) for line in log.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def wait_for_event(recorder, kind, generation):
    deadline = time.monotonic() + 8.0
    while not any(e["kind"] == kind and e.get("generation") == generation for e in events(recorder)):
        assert recorder.error is None and time.monotonic() < deadline
        time.sleep(0.02)


def test_bad_jpeg_splits_raw_recording_and_preserves_diagnostics(recorder, jpeg):
    scan = jpeg.index(b"\xff\xda")
    scan_header_size = int.from_bytes(jpeg[scan + 2:scan + 4], "big")
    truncated_scan = jpeg[:scan + scan_header_size] + b"\xff\xd9"
    recorder.put("start", generation=1)
    for index, image in enumerate((jpeg, jpeg, truncated_scan, jpeg, jpeg)):
        frame(recorder, 1, index, image)
    recorder.put("request", jpeg, generation=1, request_id=0)
    recorder.put("end", generation=1)
    recorder.close()

    assert recorder.error is None
    recorded = events(recorder)
    assert [event["frames"] for event in recorded if event["kind"] == "episode"] == [2, 2]
    assert [event["reason"] for event in recorded if event["kind"] == "gap"] == ["invalid_jpeg"]
    assert (recorder.path / "diagnostics/request_00000000.jpg").read_bytes() == jpeg


def test_recorded_window_roundtrip(recorder, jpeg):
    history = [dict(stamp_ns=i, positions=[i] * 8, jpeg=bytes([i])) for i in (1, 2)]
    recorder.put("request", jpeg, generation=1, request_id=4, positions=[3] * 8, stamp_ns=3, history=history)
    recorder.close()
    assert not recorder.error
    event = next(e for e in events(recorder) if e["kind"] == "request")
    folder = recorder.path / "diagnostics"
    assert (folder / event["jpeg"]).read_bytes() == jpeg
    assert recording.read_history(folder, event, 3) == history
    assert recording.read_history(folder, event, 2) == history[-1:]
    assert recording.read_history(folder, event, 1) == []
    with pytest.raises(ValueError, match="need n_obs_steps=4"):
        recording.read_history(folder, event, 4)


def test_raw_writer_resumes_after_converter_lock(recorder, jpeg):
    recorder.put("start", generation=1)
    frame(recorder, 1, 0, jpeg)
    frame(recorder, 1, 1, jpeg)
    recorder.put("end", generation=1)
    wait_for_event(recorder, "end", 1)

    with (recorder.path / ".raw.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recorder.put("start", generation=2)
        frame(recorder, 2, 2, jpeg)
        recorder.put("request", jpeg, generation=2, request_id=0)
        wait_for_event(recorder, "request", 2)

    frame(recorder, 2, 3, jpeg)
    frame(recorder, 2, 4, jpeg)
    recorder.put("end", generation=2)
    recorder.close()

    assert recorder.error is None
    recorded = events(recorder)
    assert [event["generation"] for event in recorded if event["kind"] == "episode"] == [1, 2]
    assert [event["reason"] for event in recorded if event["kind"] == "gap"] == ["raw_locked"]
