# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Transfer the most recent Turbo anchor's detail onto each decoded frame."""

import ctypes
import os
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from .delivery import encoder_options
else:
    from delivery import encoder_options


FFMPEG = [
    "ffmpeg",
    "-hide_banner",
    "-v",
    "error",
    "-nostdin",
    "-xerror",
    "-threads",
    "6",
]
TAGS = [
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
]


def load_warp(scratch):
    source = Path(__file__).with_name("sparse_warp.cpp")
    library = source.with_suffix(".so")
    if not library.is_file():
        library = scratch / library.name
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fopenmp",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(library),
            ],
            check=True,
        )
    warp = ctypes.CDLL(os.fspath(library)).transfer
    pointer = ctypes.c_void_p
    integer = ctypes.c_int
    warp.argtypes = [
        pointer,
        pointer,
        pointer,
        integer,
        integer,
        pointer,
        integer,
        integer,
    ]
    warp.restype = None
    return warp


@contextmanager
def pipe(cmd, **kwargs):
    with subprocess.Popen(cmd, **kwargs) as proc:
        try:
            yield proc
        except BaseException:
            proc.kill()
            raise
        finally:
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
        if code := proc.wait():
            raise subprocess.CalledProcessError(code, cmd)


def decoder(path, size=None):
    scale = (
        [
            "-vf",
            f"scale={size[0]}:{size[1]}:flags=bicubic",
            "-filter_threads",
            "4",
        ]
        if size
        else []
    )
    return pipe(
        FFMPEG
        + [
            "-i",
            path,
            "-map",
            "0:v:0",
            "-an",
            *scale,
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-threads:v",
            "1",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )


def writer(destination, backend, target, rate):
    width, height = target
    codec = os.getenv("VSR_CODEC", "lossless")
    options = encoder_options(
        backend,
        codec,
        os.getenv("VSR_QP", "20"),
        os.getenv("VSR_PRESET", "p6"),
        rate,
        width=width,
        height=height,
    )
    ffmpeg = FFMPEG
    env = None
    if backend == "nvenc":
        from encode_rtx import RTX_UUID

        env = {**os.environ, "CUDA_VISIBLE_DEVICES": RTX_UUID}
        # The optional modern binary exposes split-frame encoding on volt's
        # two HEVC engines. Smaller pictures use the regular FFmpeg path.
        if (
            codec == "hevc"
            and height >= 2160
            and width >= 2048
            and os.access("/sparse-ffmpeg", os.X_OK)
        ):
            ffmpeg = ["/sparse-ffmpeg", *FFMPEG[1:]]
            options += ["-split_encode_mode", "2"]
    if backend == "cpu" and codec == "hevc" and min(target) < 16:
        # encoder_options adds the matching SPS conformance window.
        options += ["-vf", f"pad={max(16, width)}:{max(16, height)}:0:0"]
    command = ffmpeg + [
        "-f",
        "rawvideo",
        "-pixel_format",
        "yuv420p",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(rate),
        *TAGS,
        "-i",
        "pipe:0",
        *options,
        "-threads:v",
        "8",
        "-pix_fmt",
        "yuv420p",
        *TAGS,
        "-movflags",
        "+faststart",
        "-n",
        destination,
    ]
    return pipe(command, stdin=subprocess.PIPE, env=env)


def read_planes(stream, size):
    import numpy as np

    width, height = size
    pixels = width * height
    data = stream.read(3 * pixels // 2)
    if len(data) != 3 * pixels // 2:
        raise ValueError("Unexpected end of decoded sparse YUV stream")
    buf = np.frombuffer(data, np.uint8)
    return (
        buf[:pixels].reshape(height, width),
        buf[pixels : pixels * 5 // 4].reshape(height // 2, width // 2),
        buf[pixels * 5 // 4 :].reshape(height // 2, width // 2),
    )


def flow_dimensions(size):
    # DIS builds a matching pyramid from the long axis. A thin panorama's
    # short axis would disappear before its last pyramid level. Sampling
    # such rasters more coarsely along the long axis keeps every level valid.
    flow_width, flow_height = (max(16, axis // 4) for axis in size)
    return (
        min(flow_width, 16 * flow_height),
        min(flow_height, 16 * flow_width),
    )


def propagate(
    source,
    anchors,
    segments,
    destination,
    size,
    target,
    anchor_size,
    rate,
    count,
    backend,
    scratch,
):
    import cv2

    cv2.setNumThreads(4)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    small_size = flow_dimensions(size)
    chroma_size = tuple(axis // 2 for axis in target)
    plane_sizes = (target, chroma_size, chroma_size)
    warp = load_warp(scratch)
    anchor_ids = set(anchors)
    segments = iter(segments)
    segment_start, segment = next(segments)
    with ExitStack() as stack:
        src = stack.enter_context(decoder(source)).stdout
        out = stack.enter_context(
            writer(destination, backend, target, rate)
        ).stdin
        shot = stack.enter_context(ExitStack())
        key_stream = None
        for i in range(count):
            if i == segment_start:
                if key_stream is not None and key_stream.read(1):
                    raise ValueError("Extra decoded anchors before scene cut")
                shot.close()
                scale = target if anchor_size != target else None
                key_stream = shot.enter_context(
                    decoder(segment, scale)
                ).stdout
                segment_start, segment = next(segments, (count, None))
            current = read_planes(src, size)
            small = cv2.resize(
                current[0], small_size, interpolation=cv2.INTER_AREA
            )
            base = tuple(
                cv2.resize(p, dest, interpolation=cv2.INTER_CUBIC)
                for p, dest in zip(current, plane_sizes, strict=True)
            )
            if i in anchor_ids:
                previous = base
                last_small = small
                enhanced = read_planes(key_stream, target)
                output = enhanced
            else:
                flow = dis.calc(small, last_small, None)
                for plane, old, key in zip(
                    base, previous, enhanced, strict=True
                ):
                    height, width = plane.shape
                    warp(
                        plane.ctypes.data,
                        old.ctypes.data,
                        key.ctypes.data,
                        width,
                        height,
                        flow.ctypes.data,
                        flow.shape[1],
                        flow.shape[0],
                    )
                output = base
            for plane in output:
                out.write(memoryview(plane).cast("B"))
            if (i + 1) % 8 == 0 or i + 1 == count:
                print(f"VSR_PROGRESS {i + 1} {count}", flush=True)
        if src.read(1) or key_stream.read(1):
            raise ValueError("Extra decoded frames after sparse propagation")
