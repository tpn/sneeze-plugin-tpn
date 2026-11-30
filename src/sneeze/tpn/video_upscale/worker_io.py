# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Video reader and lossless encoder for the container media workers."""

import os
import subprocess
from contextlib import contextmanager
from fractions import Fraction

import cv2
import numpy as np

if __package__:
    from .time_seek import frame_seek
else:
    from time_seek import frame_seek


@contextmanager
def ffmpeg_capture(source, width, height, *, nvdec=False, frame_count=None):
    """Read square-pixel BGR frames in display order and orientation."""
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "4",
    ]
    filters = [f"scale={width}:{height}:flags=lanczos", "setsar=1"]
    env = None
    h264_nvdec = nvdec and os.getenv("JOB_INPUT_CODEC") == "h264"
    if nvdec:
        from decode_rtx import RTX_UUID

        # CUVID's only implementation is hardware-backed. Keep device zero
        # local to the codec subprocess; the model keeps its inference GPU.
        codec = os.environ["JOB_INPUT_CODEC"]
        if codec not in ("av1", "h264"):
            raise ValueError(f"Unsupported NVDEC input codec {codec}")
        command.extend(["-c:v", f"{codec}_cuvid", "-gpu", "0"])
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": RTX_UUID}
        # Unpack NV12/P010 to the same planar format as software decoding
        # before swscale performs the final color conversion and resize.
        pixel_format = os.environ["JOB_INPUT_PIX_FMT"]
        if pixel_format not in ("yuv420p", "yuv420p10le"):
            raise ValueError(f"Unsupported NVDEC format {pixel_format}")
        filters.insert(0, f"format={pixel_format}")
        if os.getenv("JOB_INPUT_COLOR_RANGE") == "pc":
            # CUVID can label full-range AV1 surfaces as limited range.
            filters.insert(1, "setparams=range=full")
        if h264_nvdec:
            # Retain the H.264 adapter's native planes and OpenCV conversion.
            # FFmpeg's BGR conversion rounds differently on some rasters.
            filters = ["format=yuv420p", "setpts=PTS-STARTPTS"]
    if frame_count is not None:
        options, trim = frame_seek(
            int(os.environ["JOB_FIRST_FRAME"]),
            int(os.environ["JOB_FIRST_PTS"]),
            os.environ["JOB_TIME_BASE"],
        )
        command.extend(options)
        filters = trim + filters
    command += ["-i", str(source)]
    if frame_count is not None:
        command += ["-frames:v", str(frame_count)]
    command += [
        "-map",
        "0:v:0",
        "-filter_threads",
        "2",
        "-vf",
        ",".join(filters),
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "yuv420p" if h264_nvdec else "bgr24",
        "-c:v",
        "rawvideo",
        "-threads:v",
        "1",
    ]
    if h264_nvdec:
        command += ["-f", "matroska", "-allow_raw_vfw", "1"]
    else:
        command += ["-f", "rawvideo"]
    command += ["pipe:1"]
    frame_bytes = width * height * 3
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, env=env
    ) as process:

        class Capture:
            def read(self):
                data = process.stdout.read(frame_bytes)
                if not data:
                    if process.wait():
                        raise RuntimeError(
                            f"FFmpeg decoder exited {process.returncode}"
                        )
                    return False, None
                if len(data) != frame_bytes:
                    raise RuntimeError("FFmpeg returned an incomplete frame")
                return True, np.frombuffer(data, np.uint8).reshape(
                    height, width, 3
                )

        capture = None
        try:
            if h264_nvdec:
                capture = cv2.VideoCapture(
                    f"/proc/self/fd/{process.stdout.fileno()}", cv2.CAP_FFMPEG
                )
                if not capture.isOpened():
                    raise RuntimeError("Could not open the NVDEC frame pipe")
                yield capture
            else:
                yield Capture()
        finally:
            # The consumer can stop before EOF (failed or cancelled render).
            if process.poll() is None:
                process.terminate()
            if capture is not None:
                capture.release()
            process.stdout.close()


def seek_opencv(reader, source, first_frame, rate):
    """Position the next read at first_frame on the validated CFR timeline."""
    if first_frame == 0:
        return
    if not reader.grab():
        raise RuntimeError("Could not read the first video frame")
    if first_frame == 1:
        return
    # Seek to the preceding frame and check the decoder's presentation
    # clock. File backends can accept a seek but land at a keyframe.
    origin = reader.get(cv2.CAP_PROP_POS_MSEC)
    previous = first_frame - 1
    if reader.set(cv2.CAP_PROP_POS_FRAMES, previous) and reader.grab():
        elapsed_ms = reader.get(cv2.CAP_PROP_POS_MSEC) - origin
        if abs(elapsed_ms * float(rate) / 1000 - previous) <= 0.5:
            return
    if not reader.open(str(source)):
        raise ValueError(f"Could not reopen {source}")
    for _ in range(first_frame):
        if not reader.grab():
            raise RuntimeError("Source ended before the selected start")


@contextmanager
def open_reader(source, decoder, frame_count):
    trimmed = "JOB_FIRST_FRAME" in os.environ
    av1_nvdec = decoder == "nvdec" and os.getenv("JOB_INPUT_CODEC") == "av1"
    if (
        (trimmed and decoder == "nvdec")
        or av1_nvdec
        or (decoder != "nvdec" and os.getenv("JOB_FFMPEG_INPUT") == "1")
    ):
        with ffmpeg_capture(
            source,
            int(os.environ["JOB_WIDTH"]),
            int(os.environ["JOB_HEIGHT"]),
            nvdec=decoder == "nvdec",
            frame_count=frame_count if trimmed else None,
        ) as reader:
            yield reader
        return
    if decoder == "nvdec":
        from decode_rtx import hardware_frames

        class Capture:
            # The upstream reader uses OpenCV's (success, BGR) interface.
            def __init__(self, frames):
                self.frames = frames

            def read(self):
                rgb = next(self.frames, None)
                if rgb is None:
                    return False, None
                return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        with hardware_frames(source, frame_count) as frames:
            yield Capture(frames)
        return

    reader = cv2.VideoCapture(str(source))
    try:
        if not reader.isOpened():
            raise ValueError(f"Could not open {source}")
        if not trimmed:
            yield reader
            return
        seek_opencv(
            reader,
            source,
            int(os.environ["JOB_FIRST_FRAME"]),
            Fraction(os.environ["JOB_RATE"]),
        )

        class Clip:
            remaining = frame_count

            def read(self):
                if self.remaining == 0:
                    return False, None
                self.remaining -= 1
                return reader.read()

        yield Clip()
    finally:
        reader.release()


class FFmpegEncoder:
    """Pipe RGB frames to a single lossless H.264 encoder."""

    def __init__(self, output, encoder, width, height, rate, *, live=False):
        env = None
        if encoder == "nvenc":
            from encode_rtx import RTX_UUID

            env = {**os.environ, "CUDA_VISIBLE_DEVICES": RTX_UUID}
            options = [
                "-c:v",
                "h264_nvenc",
                "-gpu",
                "0",
                "-preset",
                "p1",
                "-tune",
                "lossless",
                "-rc",
                "constqp",
                "-delay",
                "0",
            ]
        else:
            options = ["-c:v", "libx264", "-preset", "veryfast"]
            if live:
                options += ["-tune", "zerolatency"]
        mux = ["-movflags", "+faststart"]
        if live:
            # Emit independently playable fragments at most 16 frames apart.
            gop = max(1, min(16, round(Fraction(rate) / 2)))
            mux = [
                "-g",
                str(gop),
                "-bf",
                "0",
                "-movflags",
                "+empty_moov+default_base_moof+frag_keyframe",
                "-flush_packets",
                "1",
            ]
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y" if live else "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(rate),
            "-i",
            "pipe:0",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv",
            *options,
            "-threads",
            "8",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-color_range",
            "tv",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            *mux,
            str(output),
        ]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, env=env
        )

    def append_data(self, rgb):
        self.process.stdin.write(memoryview(rgb).cast("B"))

    def close(self):
        try:
            self.process.stdin.close()
        finally:
            status = self.process.wait()
        if status:
            raise RuntimeError(f"FFmpeg encoder exited with {status}")


@contextmanager
def open_encoder(output, encoder, width, height, rate):
    if encoder == "nvenc":
        from encode_rtx import RtxEncoder

        writer = RtxEncoder(output, rate)
    else:
        writer = FFmpegEncoder(output, encoder, width, height, rate)
    try:
        yield writer.append_data
    finally:
        writer.close()
