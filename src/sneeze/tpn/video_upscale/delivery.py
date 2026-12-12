# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""FFmpeg settings for encoder preflight and restored frames."""

from fractions import Fraction

# FFprobe codec name and MP4 sample-entry tag.
CODECS = {
    "hevc": ("hevc", "hvc1"),
    "av1": ("av1", "av01"),
    "lossless": ("h264", "avc1"),
}


def encoder_filter(backend, codec, width, height):
    filters = "scale=out_color_matrix=bt709:out_range=tv"
    if backend == "cpu" and codec == "hevc" and min(width, height) < 16:
        filters += f",pad={max(width, 16)}:{max(height, 16)}:0:0"
    return filters


def encoder_options(
    backend, codec, qp, preset, rate, *, live=False, width=None, height=None
):
    rate = Fraction(rate)
    name, tag = CODECS[codec]
    if backend == "nvenc":
        if codec == "av1":
            # libaom's quantizer_to_qindex table maps the portable AV1
            # 1..63 scale to the quantization index expected by NVENC.
            qp = int(qp)
            qp = {62: 249, 63: 255}.get(qp, 4 * qp)
        options = [
            "-c:v",
            f"{name}_nvenc",
            "-gpu",
            "0",
            "-preset",
            "p1" if codec == "lossless" else preset,
            "-tune",
            "lossless" if codec == "lossless" else "hq",
            "-rc",
            "constqp",
            "-qp",
            "0" if codec == "lossless" else str(qp),
        ]
        if codec == "lossless" or live:
            options += ["-bf", "0"]
        if live:
            options += [
                "-delay",
                "0",
                "-rc-lookahead",
                "0",
                "-zerolatency",
                "1",
            ]
    elif codec == "lossless":
        options = ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0"]
        if live:
            options += ["-tune", "zerolatency"]
    elif codec == "hevc":
        options = [
            "-c:v",
            "libx265",
            "-qp",
            str(qp),
            "-x265-params",
            "log-level=error:pools=8",
        ]
        if live:
            options += ["-tune", "zerolatency", "-bf", "0"]
        # x265 needs at least 16 pixels per axis. The writer pads these
        # rasters and the SPS conformance window restores their display size.
        crops = []
        for axis, size in (("right", width), ("bottom", height)):
            if size is not None and size < 16:
                crops.append(f"crop_{axis}={16 - size}")
        if crops:
            options += ["-bsf:v", f"hevc_metadata={':'.join(crops)}"]
    else:
        options = [
            "-c:v",
            "libaom-av1",
            "-cpu-used",
            "6",
            "-row-mt",
            "1",
            "-b:v",
            "0",
            "-crf",
            str(qp),
            "-qmin",
            str(qp),
            "-qmax",
            str(qp),
        ]
        if live:
            options += ["-usage", "realtime", "-lag-in-frames", "0"]
    if live:
        # Flush a complete, independently decodable group about every half
        # second of rendered footage, at most 16 frames.
        gop = max(1, min(16, round(rate / 2)))
        options += ["-g", str(gop)]
    # FFmpeg's default encoder clock approximates some large CFR rationals.
    # FFmpeg parses num:den as integers and num/den as a floating expression.
    time_base = f"{rate.denominator}:{rate.numerator}"
    return [*options, "-enc_time_base:v", time_base, "-tag:v", tag]
