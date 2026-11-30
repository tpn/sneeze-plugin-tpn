# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Seek a video input without losing the selected presentation timestamp."""

from fractions import Fraction


def frame_seek(first_frame, first_pts, time_base):
    if first_frame == 0:
        return [], []
    time_base = Fraction(time_base)
    # Seek back to a keyframe with some preroll for open GOPs. The filter
    # makes the actual cut against exact stream ticks, even on a coarse
    # container clock or when audio and video start at different times.
    options = ["-copyts"]
    preroll_us = int((first_pts * time_base - 1) * 1_000_000)
    if preroll_us > 0:
        options += [
            "-noaccurate_seek",
            "-seek_timestamp",
            "1",
            "-ss",
            f"{preroll_us}us",
        ]
    return options, [f"settb={time_base}", f"trim=start_pts={first_pts}"]
