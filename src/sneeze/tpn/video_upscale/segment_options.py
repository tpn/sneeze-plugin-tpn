# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Resolve an extract-segment request against the source playback clock."""

import os
from decimal import Decimal, localcontext
from pathlib import Path

from .time_range import parse_time, time_settings


def relative_duration(end):
    if end is not None and end.strip().startswith("+"):
        return parse_time(end.strip()[1:], "--end offset")
    return None


def segment_times(start, end):
    if start is None and end is None:
        raise ValueError("Choose --start, --end or both.")
    offset = relative_duration(end)
    if offset is not None:
        start = parse_time(0 if start is None else start, "--start")
        # Keep the user's full decimal precision when adding the two clocks.
        with localcontext() as context:
            context.prec = len(start) + len(offset) + 1
            end = format(Decimal(start) + Decimal(offset), "f")
    times = time_settings(start, end)
    return times.get("start", "0"), times.get("end"), offset


def segment_options(args, options):
    if len(args) != 1:
        raise ValueError("Supply one input video.")
    start, end, duration = segment_times(
        options.get("start"), options.get("end")
    )
    codec = options.get("codec")
    if options.get("keyframe"):
        if codec is not None and codec != "copy":
            raise ValueError(f"--keyframe conflicts with --codec {codec}.")
        codec = "copy"
    codec = codec or "h264"
    if codec not in ("h264", "hevc", "copy"):
        raise ValueError("--codec must be h264, hevc or copy.")
    stop = f"{end}s" if end is not None else "end"
    if codec == "copy" and duration is not None:
        stop = f"plus{duration}s"
    suffix = "" if codec == "h264" else f"-{codec}"
    source, destination, force = video_paths(
        args[0], options, f"-segment-{start}s-{stop}{suffix}"
    )
    return source, destination, start, end, codec, force


def video_paths(input_path, options, suffix):
    """Resolve a readable source and a safe destination for an MP4 job."""
    source = Path(input_path).expanduser().resolve()
    if not source.is_file() or not os.access(source, os.R_OK):
        raise ValueError(f"Missing or unreadable input: {source}")

    if options.get("output"):
        destination = Path(options["output"]).expanduser()
    else:
        destination = source.with_name(f"{source.stem}{suffix}.mp4")
    destination = destination.parent.resolve() / destination.name
    if destination.suffix.lower() != ".mp4":
        raise ValueError(f"Output must have a .mp4 extension: {destination}")
    force = bool(options.get("force"))
    if destination.is_symlink():
        raise ValueError(f"Output must be a regular file: {destination}")
    if destination.exists():
        if destination.samefile(source):
            raise ValueError(
                f"Output would overwrite the input: {destination}"
            )
        if not destination.is_file():
            raise ValueError(f"Output must be a regular file: {destination}")
        if not force:
            raise ValueError(f"Output exists: {destination}. Use --force.")
    return source, destination, force
