# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Extract a playback interval with FFmpeg and publish the completed MP4."""

import json
import os
import tempfile
import time
from decimal import Decimal
from pathlib import Path

from .segment_keyframe import preceding_keyframe
from .segment_runtime import SegmentRuntime


def probe_video(runtime, path):
    result = runtime.run(
        "ffprobe",
        [
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            "format=start_time,duration:stream=codec_name,width,height,pix_fmt,"
            "start_time,start_pts,time_base,duration,nb_frames",
            "-of",
            "json",
            path,
        ],
    )
    return json.loads(result)


def encode_args(runtime, source_info, start, end, codec):
    args = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-nostats",
        "-progress",
        "pipe:1",
        "-threads",
        "8",
    ]
    if codec != "copy":
        # Preserve the shared playback clock for the video and all audio
        # tracks. Seek to a keyframe, then trim decoded timestamps.
        args += ["-copyts", "-start_at_zero", "-noaccurate_seek"]
    if Decimal(start):
        args += ["-ss", start]
    args += ["-i", runtime.source, "-map", "0:V:0", "-map", "0:a?"]
    if codec == "copy":
        if end is not None:
            args += ["-t", format(Decimal(end) - Decimal(start), "f")]
        args += ["-c", "copy"]
    else:
        bounds = f"start={start}"
        if end is not None:
            bounds += f":end={end}"
        # A microsecond filter clock keeps boundary comparisons accurate
        # even for a source whose own time base is one tick per frame.
        video = f"settb=AVTB,trim={bounds},setpts=PTS-{start}/TB"
        # x264/x265 cannot encode an odd chroma-subsampled raster. Keep
        # every source pixel when the visible dimensions are odd.
        if source_info["width"] % 2 or source_info["height"] % 2:
            video += (
                ",format=yuv444p10le"
                if ("10" in source_info.get("pix_fmt", ""))
                else ",format=yuv444p"
            )
        args += [
            "-vf",
            video,
            "-af",
            f"atrim={bounds},asetpts=PTS-{start}/TB",
            "-fps_mode:v",
            "passthrough",
            "-enc_time_base:v",
            "-1",
            "-threads:v",
            "8",
            "-preset",
            "fast",
        ]
        if codec == "hevc":
            args += [
                "-c:v",
                "libx265",
                "-crf",
                "20",
                "-tag:v",
                "hvc1",
                "-x265-params",
                "pools=8:log-level=error",
            ]
        else:
            args += ["-c:v", "libx264", "-crf", "18"]
        args += ["-c:a", "aac", "-b:a", "192k"]
    return [
        *args,
        "-map_chapters",
        "-1",
        "-movflags",
        "+faststart",
        runtime.output,
    ]


def extract_segment(
    source, destination, start, end, codec, force, ostream, *, duration=None
):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".sne-segment-"
    ) as directory:
        runtime = SegmentRuntime(source, directory)
        info = probe_video(runtime, runtime.source)
        if not info["streams"]:
            raise ValueError("Input contains no video stream.")
        video = info["streams"][0]
        if codec == "copy" and Decimal(start):
            snapped = preceding_keyframe(
                runtime, start, video, info["format"]
            )
            if duration is not None:
                end = format(snapped + Decimal(duration), "f")
            actual = format(snapped, "f")
            if "." in actual:
                actual = actual.rstrip("0").rstrip(".")
            print(
                f"Selected keyframe at {actual}s (requested {start}s).",
                file=ostream,
                flush=True,
            )
            start = actual

        print(
            f"Extracting {start}s to {end + 's' if end else 'EOF'} "
            f"({codec}) from {source.name}…",
            file=ostream,
            flush=True,
        )
        last_report = time.monotonic()

        def progress(line):
            nonlocal last_report
            if (
                line.startswith("out_time=")
                and time.monotonic() - last_report >= 3
            ):
                print(
                    f"Written {line[9:]} of video", file=ostream, flush=True
                )
                last_report = time.monotonic()

        runtime.run(
            "ffmpeg",
            encode_args(runtime, video, start, end, codec),
            on_line=progress,
        )
        tracks = probe_video(runtime, runtime.output)["streams"]
        if not tracks or int(tracks[0].get("nb_frames", 0)) < 1:
            raise ValueError(
                "The requested interval contains no video frames."
            )
        if codec == "copy":
            # A stream-copied MP4 can contain only hidden keyframe preroll
            # after a seek past EOF. Packet counts alone would accept it.
            check = runtime.run(
                "ffmpeg",
                [
                    "-nostdin",
                    "-v",
                    "error",
                    "-threads",
                    "4",
                    "-i",
                    runtime.output,
                    "-map",
                    "0:V:0",
                    "-frames:v",
                    "1",
                    "-threads:v",
                    "1",
                    "-progress",
                    "pipe:1",
                    "-f",
                    "null",
                    "-",
                ],
            )
            if "frame=1" not in check.splitlines():
                raise ValueError(
                    "The requested interval contains no visible video frames."
                )
        candidate = Path(directory) / "segment.mp4"
        if force:
            os.replace(candidate, destination)
        else:
            os.link(candidate, destination)
    print(destination, file=ostream, flush=True)
