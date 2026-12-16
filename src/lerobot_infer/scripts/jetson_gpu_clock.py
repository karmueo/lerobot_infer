#!/usr/bin/env python3
"""Hold the Orin GPU frequency floor temporarily in a separate terminal."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import signal
from threading import Event


GPU = Path("/sys/class/devfreq/17000000.gpu")


@contextmanager
def hold_gpu_clock(gpu):
    minimum = gpu / "min_freq"
    with minimum.open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = int(lock.read())
        target = int((gpu / "max_freq").read_text())
        available = [int(n) for n in (gpu / "available_frequencies").read_text().split()]
        if target not in available or not 0 < previous <= target:
            raise ValueError(f"Unexpected GPU bounds {previous}..{target} Hz")
        try:
            minimum.write_text(f"{target}\n")
            if int(minimum.read_text()) != target:
                raise RuntimeError("GPU did not accept the requested minimum")
            yield previous, target
        finally:
            # 若其他管理员已经更改频率下限，不覆盖新设置。
            if int(minimum.read_text()) == target:
                minimum.write_text(f"{previous}\n")
            print(f"GPU minimum now {int(minimum.read_text())} Hz", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 3600:
        parser.error("Choose 1 to 3600 seconds")
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stop.set())
    try:
        with hold_gpu_clock(GPU) as (previous, target):
            print(f"GPU minimum {previous} -> {target} Hz for {args.seconds}s. Ctrl+C to restore.", flush=True)
            stop.wait(args.seconds)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
