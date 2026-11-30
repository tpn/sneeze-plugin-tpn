# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson
"""Parse clip times and select frames on the source's constant-rate clock."""

import re
from fractions import Fraction
from math import ceil


def parse_time(value, option):
    """Return a normalized decimal number of seconds, preserving precision."""
    value = str(value).strip()
    if not re.fullmatch(
        r"(?:[0-9]+:){0,2}(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", value
    ):
        raise ValueError(
            f"{option} expects nonnegative seconds, M:SS or H:MM:SS "
            "with optional fractional seconds"
        )
    clock, _, decimal = value.partition(".")
    fields = [int(field or 0) for field in clock.split(":")]
    if any(field >= 60 for field in fields[1:]):
        raise ValueError(f"{option} fields after a colon must be below 60")
    whole = 0
    for field in fields:
        whole = whole * 60 + field
    decimal = decimal.rstrip("0")
    return f"{whole}.{decimal}" if decimal else str(whole)


def time_settings(start, end):
    values = {}
    if start is not None:
        values["start"] = parse_time(start, "--start")
    if end is not None:
        values["end"] = parse_time(end, "--end")
        if Fraction(values["end"]) <= Fraction(values.get("start", "0")):
            raise ValueError("--end must be later than --start (default 0)")
    return values


def frame_bounds(count, rate, start=None, end=None):
    """Return [first, stop) for seconds relative to the first video frame."""
    rate = Fraction(rate)
    first = 0 if start is None else ceil(Fraction(start) * rate)
    stop = count if end is None else min(count, ceil(Fraction(end) * rate))
    if first < 0 or first >= stop:
        raise ValueError(
            f"The requested time range contains no frames in this "
            f"{count}-frame video at {rate} fps"
        )
    return first, stop
