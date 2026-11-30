# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Trent Nelson

from fractions import Fraction

import pytest

from sneeze.tpn.video_upscale import runner
from sneeze.tpn.video_upscale.time_range import (
    frame_bounds,
    parse_time,
    time_settings,
)


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("0", "0"),
        (".0750", "0.075"),
        ("3659.125", "3659.125"),
        ("60:59.12500", "3659.125"),
        ("01:00:59.125", "3659.125"),
        ("0:01:02.00000000000000000001", "62.00000000000000000001"),
    ],
)
def test_parse_time(value, seconds):
    assert parse_time(value, "--start") == seconds


@pytest.mark.parametrize(
    "value",
    ["-1", "nan", "1e5", "1.2:03", "0:60", "1:60:00", "1::02", "1:2:3:4"],
)
def test_malformed_boundaries(value):
    with pytest.raises(ValueError, match="--end"):
        time_settings(None, value)


def test_bounds_use_a_half_open_interval_on_exact_frame_grid():
    rate = Fraction(30000, 1001)
    assert frame_bounds(10, rate, None, "0.1001") == (0, 3)
    assert frame_bounds(10, rate, "0.1001", "0.1001000000000001") == (3, 4)
    assert frame_bounds(10, rate, "0.1001000000000001", "999") == (4, 10)
    assert frame_bounds(10, rate, "0.27") == (9, 10)
    with pytest.raises(ValueError, match="no frames"):
        frame_bounds(10, rate, "0.06", "0.065")
    with pytest.raises(ValueError, match="no frames"):
        frame_bounds(10, rate, "1")


@pytest.mark.parametrize(
    "start, end", [(None, "0"), ("90", "1:30"), ("5", "4")]
)
def test_end_must_follow_start(start, end):
    with pytest.raises(ValueError, match="--end must be later"):
        time_settings(start, end)


@pytest.mark.parametrize(
    ("times", "settings", "suffix"),
    [
        ({"start_time": "1:05"}, {"start": "65"}, "-from-65"),
        ({"end_time": ".50"}, {"end": "0.5"}, "-to-0.5"),
        (
            {"start_time": "0:00:59.50", "end_time": "1:05"},
            {"start": "59.5", "end": "65"},
            "-from-59.5-to-65",
        ),
    ],
)
def test_time_settings_reach_every_model(times, settings, suffix, tmp_path):
    source = tmp_path / "input.mp4"
    source.touch()
    jobs = runner.plan([source], {"model": "all", "compare": True, **times})
    for job in jobs:
        assert job.output.name == f"input-{job.model}-2x{suffix}.mp4"
        assert {
            k: v for k, v in job.settings.items() if k in {"start", "end"}
        } == settings
    assert jobs[-1].preview.name == f"input-all{suffix}-compare.mp4"
