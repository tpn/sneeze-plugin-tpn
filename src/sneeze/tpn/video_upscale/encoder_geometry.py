# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0
"""Check the requested encoder at the final display dimensions."""

import os
import subprocess

if __package__:
    from .delivery import encoder_filter, encoder_options
else:
    from delivery import encoder_filter, encoder_options


def encoder_error(encoder, width, height, rate):
    codec = os.getenv("VSR_CODEC", "lossless")
    options = encoder_options(
        encoder,
        codec,
        int(os.getenv("VSR_QP", "20")),
        os.getenv("VSR_PRESET", "p6"),
        rate,
        live=os.getenv("VSR_LIVE") == "1",
        width=width,
        height=height,
    )
    env = os.environ.copy()
    if encoder == "nvenc":
        # The codec adapter selects its GPU independently of inference.
        from encode_rtx import RTX_UUID

        env["CUDA_VISIBLE_DEVICES"] = RTX_UUID
    name = options[options.index("-c:v") + 1]
    probe = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "verbose",
            "-f",
            "lavfi",
            "-i",
            f"nullsrc=size={width}x{height}:rate={rate}",
            "-frames:v",
            "1",
            "-filter_threads",
            "1",
            "-vf",
            encoder_filter(encoder, codec, width, height),
            "-pix_fmt",
            "yuv420p",
            *options,
            "-threads",
            "8",
            "-f",
            "null",
            "-",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if probe.returncode == 0:
        return None
    # NVENC prints detailed geometry errors before "No capable devices".
    for line in probe.stderr.splitlines():
        if line.startswith(f"[{name} @") and any(
            word in line.lower()
            for word in ("exceeds", "failed", "cannot", "no capable", "small")
        ):
            return line.split("] ", 1)[-1]
    return f"FFmpeg could not initialize {name} (exit {probe.returncode})"


def resolve_encoder(encoder, requested, width, height, rate):
    codec = os.getenv("VSR_CODEC", "lossless")
    backends = [encoder]
    if encoder == "nvenc" and requested == "auto":
        backends.append("cpu")
    for backend in backends:
        if backend == "cpu" and codec == "lossless":
            return backend
        try:
            error = encoder_error(backend, width, height, rate)
        except (ImportError, OSError) as exc:
            error = str(exc)
        if error is None:
            return backend
        reason = (
            f"{backend.upper()} could not open {codec} at "
            f"{width}x{height}, {rate} fps: {error.rstrip('.')}"
        )
        if backend == "nvenc" and requested == "auto":
            print(
                f"Input checked. {reason}. Using CPU encoding for {codec}.",
                flush=True,
            )
        else:
            if backend == "nvenc":
                reason += ". Try --encoder cpu without --preset"
            raise ValueError(reason)
