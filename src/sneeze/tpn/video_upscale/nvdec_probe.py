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
    try:
        result = subprocess.run(
            args,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
    except OSError as exc:
        return str(exc)
    if result.returncode == 0:
        return None
    if result.returncode in (124, 137):
        return "NVDEC did not return a frame within 30 seconds"
    # FFmpeg prints the underlying hardware error ahead of secondary pipe
    # or OpenCV errors. Keep the reason short enough for the job summary.
    lines = result.stderr.strip().splitlines()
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
