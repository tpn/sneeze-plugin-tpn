# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Read one frame with the worker's NVDEC path before loading the model."""

import os
import subprocess
import sys
from pathlib import Path


def probe_nvdec(source, env):
    # Run the native FFmpeg/OpenCV reader in its own process. GNU timeout
    # also stops the reader's decoder subprocess if the driver hangs.
    args = [
        "timeout",
        "--kill-after=2",
        "30",
        sys.executable,
        str(Path(__file__).resolve()),
        str(source),
    ]
    timed_out = "NVDEC did not return a frame within 30 seconds"
    # Retain the beginning of FFmpeg's diagnostics in a bounded pipe. A
    # wedged descendant can keep its end open after GNU timeout exits.
    # Neither the writer nor the host waits for that pipe to drain or close.
    read_fd, write_fd = os.pipe()
    with (
        os.fdopen(read_fd, "rb", buffering=0) as errors,
        os.fdopen(write_fd, "wb", buffering=0) as stderr,
    ):
        os.set_blocking(read_fd, False)
        os.set_blocking(write_fd, False)
        try:
            result = subprocess.run(
                args,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                timeout=35,
            )
        except subprocess.TimeoutExpired:
            return timed_out
        except OSError as exc:
            return str(exc)
        if result.returncode == 0:
            return None
        # A timeout that needs SIGKILL can report shell status 137 or be
        # killed with its own process group (subprocess return code -9).
        if result.returncode in (124, 137, -9):
            return timed_out
        log = errors.read(1024) or b""
    lines = log.decode(errors="replace").strip().splitlines()
    if not lines:
        return f"NVDEC probe exited {result.returncode}"
    first = lines[0]
    return first.split("] ", 1)[-1] if first.startswith("[") else first


def read_frame(source):
    from worker_io import open_reader

    # For full H.264 both models use decode_rtx.hardware_frames. For AV1
    # and trimmed H.264 this opens the CUVID reader at the same source PTS
    # the model will use, including its color and geometry conversion.
    with open_reader(source, "nvdec", 1) as reader:
        ok, frame = reader.read()
        if not ok:
            raise ValueError("NVDEC could not read the first selected frame")
        width = int(os.environ["JOB_WIDTH"])
        height = int(os.environ["JOB_HEIGHT"])
        if frame.shape != (height, width, 3):
            raise ValueError(
                f"NVDEC returned frame shape {frame.shape}, "
                f"expected {height}x{width} with three channels"
            )


if __name__ == "__main__":
    try:
        read_frame(sys.argv[1])
    except Exception as error:
        sys.exit(str(error))
