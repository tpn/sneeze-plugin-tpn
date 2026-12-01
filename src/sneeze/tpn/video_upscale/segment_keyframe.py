# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Find a random-access video packet on the source playback clock."""

from decimal import Decimal
from fractions import Fraction


def _seconds(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def preceding_keyframe(runtime, requested_seconds, video_info, format_info):
    """Return the preceding visible keyframe on the playback clock."""
    origin = Fraction(format_info.get("start_time", "0"))
    first = Fraction(video_info.get("start_time", str(origin)))
    base = Fraction(video_info["time_base"])
    if "start_pts" in video_info:
        first = int(video_info["start_pts"]) * base
        # AVFormat exposes its global start only to microsecond precision.
        if abs(first - origin) <= Fraction(1, 2_000_000):
            origin = first
    target = origin + Fraction(requested_seconds)
    if target < first:
        raise ValueError("No visible keyframe at or before --start.")
    duration = video_info.get("duration")
    if duration and target >= first + Fraction(duration):
        raise ValueError("The requested interval contains no video frames.")

    # Compare packet ticks as fractions; ffprobe's *_time columns are
    # rounded to six decimal places, including at NTSC frame boundaries.
    seek = target
    backoff = 1
    limit = 128
    while True:
        best = None
        extent = None
        past_target = False
        at_target = False
        count = 0

        def packet(line):
            nonlocal best, extent, past_target, at_target, count
            fields = dict(
                field.split("=", 1)
                for field in line.split("|")
                if "=" in field
            )
            if "pts" not in fields:
                return
            count += 1
            if fields["pts"] == "N/A":
                return
            pts = int(fields["pts"]) * base
            flags = fields.get("flags", "")
            if "D" in flags:
                return
            at_target |= pts == target
            length = fields.get("duration", "N/A")
            end = pts + (int(length) * base if length != "N/A" else 0)
            extent = max(extent, end) if extent is not None else end
            if "K" in flags and origin <= pts <= target:
                best = pts if best is None else max(best, pts)
            # Keyframes and decode timestamps establish when all possible
            # preceding random-access packets have been examined.
            dts = fields.get("dts", "N/A")
            if (dts != "N/A" and int(dts) * base > target) or (
                "K" in flags and pts > target
            ):
                past_target = True

        # Omitting the initial position reads from the beginning and works
        # for files without a seek index. Normally one indexed seek suffices.
        position = "" if seek <= origin else format(_seconds(seek), "f")
        try:
            runtime.run(
                "ffprobe",
                [
                    "-v",
                    "error",
                    "-select_streams",
                    "V:0",
                    "-read_intervals",
                    f"{position}%+#{limit}",
                    "-show_entries",
                    "packet=pts,dts,duration,flags",
                    "-of",
                    "compact=p=0",
                    runtime.source,
                ],
                on_line=packet,
            )
        except RuntimeError as exc:
            if not position or "seek" not in str(exc).lower():
                raise
            seek = origin
            continue
        if best == target:
            return _seconds(best - origin)
        if count >= limit and not past_target:
            # A sparse index or long GOP may place us well before target.
            # Each retry streams a larger packet window at constant memory.
            limit *= 4
            continue
        if best is not None:
            if (
                count < limit
                and extent <= target
                and not at_target
                and not duration
            ):
                raise ValueError(
                    "The requested interval contains no video frames."
                )
            return _seconds(best - origin)
        if not position:
            raise ValueError("No visible keyframe at or before --start.")
        # Some seek indexes use DTS or a different default stream. Their
        # first video keyframe can be later than the requested presentation.
        seek = max(origin, target - backoff)
        backoff *= 4
        limit = 128
