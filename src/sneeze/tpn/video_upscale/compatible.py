# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Convert local media to a verified, Afterglass-compatible H.264 MP4."""

import json
import os
import re
import sys
import time
from contextlib import nullcontext
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from .compatible_profile import plan_profile
from .media import aac_encoding_options, validate_source
from .segment_runtime import SegmentRuntime


def probe(runtime, path):
    return json.loads(
        runtime.run(
            "ffprobe",
            [
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                path,
            ],
        )
    )


def video_playback_end(video, container):
    """Express the end of the video track on FFmpeg's input-seek clock."""
    timestamps = (
        video.get("start_time"),
        container.get("start_time"),
        video.get("duration"),
    )
    if all(value not in (None, "", "N/A") for value in timestamps):
        first, origin, duration = map(Decimal, timestamps)
        if duration > 0:
            return first - origin + duration
    duration = container.get("duration")
    if duration not in (None, "", "N/A") and Decimal(duration) > 0:
        return Decimal(duration)
    return None


def clip_input(source, start):
    seek = ["-noaccurate_seek", "-ss", start] if Decimal(start) else []
    return ["-copyts", "-start_at_zero", *seek, "-i", source]


def clip_bounds(start, end):
    return f"start={start}" + (f":end={end}" if end is not None else "")


def first_video_time(runtime, start, end, video_index):
    # The first retained frame can start between output clock ticks or much
    # later than the audio. Measure that offset before CFR resampling.
    packets = runtime.run(
        "ffmpeg",
        [
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            *clip_input(runtime.source, start),
            "-map",
            f"0:{video_index}",
            "-vf",
            f"settb=AVTB,trim={clip_bounds(start, end)}",
            "-frames:v",
            "1",
            "-c:v",
            "wrapped_avframe",
            "-enc_time_base:v",
            "1:1000000",
            "-fps_mode:v",
            "passthrough",
            "-f",
            "framecrc",
            "-",
        ],
    )
    for line in packets.splitlines():
        if line.startswith("0,"):
            return Fraction(int(line.split(",")[2]), 1000000)
    raise ValueError("The selected interval contains no video frames")


def audio_in_clip(runtime, start, end):
    if not Decimal(start) and end is None:
        return True
    # A stream's duration need not cover the selected interval. Test for
    # one decoded audio frame on the same clock as the encode, before the
    # output resampler pads a staggered start. Works without track metadata.
    samples = runtime.run(
        "ffmpeg",
        [
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            *clip_input(runtime.source, start),
            "-map",
            "0:a:0",
            "-af",
            f"atrim={clip_bounds(start, end)}",
            "-frames:a",
            "1",
            "-c:a",
            "pcm_s16le",
            "-f",
            "framecrc",
            "-",
        ],
    )
    return any(line.startswith("0,") for line in samples.splitlines())


def choose_encoder(runtime, requested, profile, estream):
    cpu = ["-c:v", "libx264", "-preset", "medium", "-crf", "19"]
    if requested == "cpu":
        return cpu
    if requested not in ("nvenc", "auto"):
        raise ValueError("--encoder must be auto, cpu or nvenc")
    nvenc = [
        "-c:v",
        "h264_nvenc",
        "-preset",
        "p5",
        "-tune",
        "hq",
        "-rc",
        "vbr",
        "-cq",
        "19",
        "-b:v",
        "0",
    ]
    # Probe the real encoder at the requested resolution. Source, filter and
    # disk errors on the actual conversion must never trigger a second run.
    try:
        runtime.run(
            "ffmpeg",
            [
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=size={profile.width}x{profile.height}:rate={profile.fps}",
                "-frames:v",
                "1",
                *nvenc,
                "-bf",
                "0",
                "-f",
                "null",
                "-",
            ],
            nvenc=True,
        )
    except RuntimeError as exc:
        if requested == "nvenc":
            raise
        print(
            f"NVENC unavailable. Using libx264. {exc}",
            file=estream,
            flush=True,
        )
        return cpu
    return nvenc


def nvenc_failed(error):
    # FFmpeg also labels muxer/disk errors "vost#0:0/h264_nvenc". Only
    # accept diagnostics from the encoder itself or the NVIDIA driver hook.
    message = str(error)
    return "nvidia-container-cli: initialization error:" in message or bool(
        re.search(
            r"\[h264_nvenc @ [^\]]+\]\s*"
            r"(?:OpenEncodeSessionEx failed|InitializeEncoder failed|"
            r"(?:CreateInputBuffer|LockBitstream|EncodePicture) failed|"
            r"Cannot load (?:libcuda|libnvidia-encode|nvcuda|nvEncodeAPI)|"
            r"No capable devices found|Driver does not support the required "
            r"nvenc API version|[^\n]*CUDA_ERROR_[A-Z_]+)",
            message,
            re.IGNORECASE,
        )
    )


def encode(
    runtime, profile, start, end, encoder, video_index, audio, first, estream
):
    args = [
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-abort_on",
        "empty_output",
        "-nostats",
        "-progress",
        "pipe:1",
        "-threads",
        "8",
    ]
    args += [
        *clip_input(runtime.source, start),
        "-map",
        f"0:{video_index}",
    ]
    if audio:
        args += [
            "-map",
            "0:a:0",
            "-af",
            f"atrim={clip_bounds(start, end)},asetpts=PTS-{start}/TB,"
            "aresample=async=1:first_pts=0",
            "-c:a",
            "aac",
            *aac_encoding_options(0),
        ]
    # Keep an integral number of ticks per output frame while retaining
    # subframe A/V offsets to microsecond precision on ordinary inputs.
    ticks = profile.fps.numerator
    ticks *= max(1, round(1000000 / ticks))
    offset = round((first - Fraction(start)) * ticks)
    filters = (
        f"settb=AVTB,trim={clip_bounds(start, end)},setpts=PTS-STARTPTS,"
        f"{profile.filters},settb=1/{ticks},setpts=PTS+{offset}"
    )
    if end is not None:
        filters += f",trim=end={Decimal(end) - Decimal(start):f}"
    args += [
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-filter_threads",
        "8",
        "-vf",
        filters,
        "-fps_mode:v",
        "passthrough",
        "-enc_time_base:v",
        "filter",
        "-video_track_timescale",
        str(ticks),
        "-movie_timescale",
        str(ticks),
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-chroma_sample_location",
        "left",
        "-bf",
        "0",
        "-threads:v",
        "8",
        "-bsf:v",
        "h264_metadata=sample_aspect_ratio=1/1:video_full_range_flag=0:"
        "colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:"
        "chroma_sample_loc_type=0",
        *encoder,
        "-movflags",
        "+faststart",
        "-n",
        runtime.output,
    ]
    last_report = time.monotonic()

    def progress(line):
        nonlocal last_report
        if (
            line.startswith("out_time=")
            and time.monotonic() - last_report >= 3
        ):
            print(f"Encoded {line[9:]}", file=estream, flush=True)
            last_report = time.monotonic()

    runtime.run(
        "ffmpeg", args, on_line=progress, nvenc="h264_nvenc" in encoder
    )


def verify(runtime, profile, audio, expected_first):
    tracks = probe(runtime, runtime.output)["streams"]
    if not tracks or tracks[0]["codec_type"] != "video":
        raise ValueError("The selected interval contains no video frames")
    video = tracks[0]
    validate_source(video, "nvdec")
    if (
        video["codec_name"] != "h264"
        or (video["width"], video["height"])
        != (profile.width, profile.height)
        or video.get("field_order") != "progressive"
        or video.get("sample_aspect_ratio") != "1:1"
        or Fraction(video["avg_frame_rate"]) != profile.fps
    ):
        raise ValueError(
            "The converted video failed its geometry or frame-rate check"
        )
    if [t["codec_name"] for t in tracks[1:]] != (["aac"] if audio else []):
        raise ValueError("The converted MP4 failed its audio track check")

    # Both encoders disable B frames. Check presentation order directly while
    # streaming packet timestamps, including on inputs many hours long.
    frames = 0
    tick = Fraction(video["time_base"])
    ticks_per_frame = 1 / (profile.fps * tick)
    first_pts = int(video["start_pts"])
    if abs(first_pts * tick - expected_first) > tick:
        raise ValueError(
            "The converted video lost its offset on the clip clock"
        )

    def check_packet(line):
        nonlocal frames
        if not line:
            return
        pts = line.partition(",")[0]
        if not pts.isdigit() or int(pts) != first_pts + round(
            frames * ticks_per_frame
        ):
            raise ValueError(
                f"Unexpected presentation timestamp at output frame {frames}"
            )
        frames += 1

    runtime.run(
        "ffprobe",
        [
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_packets",
            "-show_entries",
            "packet=pts",
            "-of",
            "csv=p=0",
            runtime.output,
        ],
        on_line=check_packet,
    )
    if not frames or frames != int(video.get("nb_frames", 0)):
        raise ValueError(
            "The converted MP4 failed its video frame count check"
        )


def convert_compatible(
    source, destination, start, end, encoder, force, ostream, estream
):
    destination.parent.mkdir(parents=True, exist_ok=True)
    cleanup = nullcontext()
    if sys.platform.startswith("linux"):
        from .runner import cleanup_on_termination

        cleanup = cleanup_on_termination()
    with (
        cleanup,
        TemporaryDirectory(
            dir=destination.parent, prefix=".sne-convert-"
        ) as work,
    ):
        runtime = SegmentRuntime(source, work, filename="converted.mp4")
        info = probe(runtime, runtime.source)
        tracks = info["streams"]
        video = next(
            (
                t
                for t in tracks
                if t["codec_type"] == "video"
                and not t.get("disposition", {}).get("attached_pic")
            ),
            None,
        )
        if video is None:
            raise ValueError("Input contains no video stream")
        duration = video_playback_end(video, info["format"])
        if duration is not None:
            if Decimal(start) >= duration or (
                end and Decimal(end) > duration + Decimal("0.000001")
            ):
                raise ValueError(
                    f"The requested interval exceeds the {duration}s source"
                )
        profile = plan_profile(video)
        first = first_video_time(runtime, start, end, video["index"])
        audio = any(
            t["codec_type"] == "audio" for t in tracks
        ) and audio_in_clip(runtime, start, end)
        candidate = Path(work) / "converted.mp4"

        def run_encoder(codec):
            print(
                f"Converting {source.name}: "
                f"{profile.width}×{profile.height}, "
                f"{profile.fps} fps, BT.709 SDR ({codec[1]}).",
                file=estream,
                flush=True,
            )
            encode(
                runtime,
                profile,
                start,
                end,
                codec,
                video["index"],
                audio,
                first,
                estream,
            )

        codec = choose_encoder(runtime, encoder, profile, estream)
        try:
            run_encoder(codec)
        except RuntimeError as exc:
            if (
                encoder != "auto"
                or "h264_nvenc" not in codec
                or not nvenc_failed(exc)
            ):
                raise
            print(
                f"NVENC failed. Retrying with libx264. {exc}",
                file=estream,
                flush=True,
            )
            candidate.unlink(missing_ok=True)
            run_encoder(choose_encoder(runtime, "cpu", profile, estream))
        verify(runtime, profile, audio, first - Fraction(start))
        if force:
            os.replace(candidate, destination)
        else:
            os.link(candidate, destination)
    print(destination, file=ostream, flush=True)
