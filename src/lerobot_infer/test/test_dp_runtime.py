"""Offline tests for speculative image loading and temporary Orin clock limits."""

from pathlib import Path
import runpy
from unittest.mock import Mock

import numpy as np
import pytest


hold_gpu_clock = runpy.run_path(str(Path(__file__).parents[1] / "scripts/jetson_gpu_clock.py"))["hold_gpu_clock"]


@pytest.mark.parametrize("external", [True, False])
def test_clock_restored_on_failure_without_overwriting_external_changes(tmp_path, external):
    floor = tmp_path / "min_freq"
    floor.write_text("306000000")
    (tmp_path / "max_freq").write_text("1300500000")
    (tmp_path / "available_frequencies").write_text("306000000 816000000 1300500000")
    with pytest.raises(RuntimeError, match="interrupted"):
        with hold_gpu_clock(tmp_path):
            assert int(floor.read_text()) == 1300500000
            with pytest.raises(BlockingIOError):
                with hold_gpu_clock(tmp_path):
                    pytest.fail("overlapping clock owners")
            if external:
                floor.write_text("816000000")
            raise RuntimeError("interrupted")
    assert int(floor.read_text()) == (816000000 if external else 306000000)


def test_prefetch_is_bounded_and_uses_exact_rgb_frames(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from lerobot_infer import dp_images

    monkeypatch.setattr(dp_images, "IMAGE_SHAPE", (3, 8, 12))
    data, reference = [], []
    for i in range(6):
        ok, jpeg = cv2.imencode(".jpg", np.full((8, 12, 3), [5, 90, 100 + i * 20], np.uint8))
        assert ok
        data.append(jpeg.tobytes())
        reference.append(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[:, :, ::-1])
    decode = Mock(wraps=dp_images.decode_rgb)
    monkeypatch.setattr(dp_images, "decode_rgb", decode)
    decoder = dp_images.FrameDecoder()
    with decoder.pool:
        decoder.prefetch(data[1])
        decoder.prefetch(data[0])
        np.testing.assert_array_equal(decoder.pair(data[:2]), reference[:2])
        assert decode.call_count == 2
        for i in range(2, 6):
            np.testing.assert_array_equal(decoder.pair([data[i]] * 2), [reference[i]] * 2)
        assert decode.call_count == 6
        assert len(decoder.frames) <= 3
        decoder.prefetch(b"broken")
        with pytest.raises(ValueError, match="decodable"):
            decoder.pair([data[0], b"broken"])
        np.testing.assert_array_equal(decoder.pair(data[:2]), reference[:2])
